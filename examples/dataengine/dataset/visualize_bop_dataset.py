"""
Visualize a BOP dataset in Rerun.

Loads a BOP dataset with ``BOPDataset`` and logs every image on a ``frame``
timeline:

    world/camera               camera frame (OpenCV: x right, y down, z forward)
    world/camera/image/rgb     color image, with the camera frustum
    world/camera/image/depth   depth image
    world/camera/image/masks   visible object masks, colored by object ID
    world/camera/points        colored 3D point cloud from the depth
    world/camera/objects/...   object models drawn at their ground-truth poses
    world/camera/poses/<k>     pose axes of instance k

Masks, models and poses appear only when the dataset has them. A capture from
``logger_realsense.py`` has no poses, so it shows images, depth and points.

Usage:
    python visualize_bop_dataset.py results/realsense_bop
    python visualize_bop_dataset.py path/to/lmo --split test --max-frames 50
"""

import argparse
from pathlib import Path

import numpy as np
import rerun as rr
import rerun.blueprint as rrb
import trimesh
from loguru import logger

from telekinesis.dataengine.datasets import BOPDataset

# Distinct colors for object IDs (repeats after 10).
PALETTE = [
    (230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200), (245, 130, 48),
    (145, 30, 180), (70, 240, 240), (240, 50, 230), (210, 245, 60), (250, 190, 212),
]  # fmt: skip


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("dataset", type=Path, help="BOP dataset folder (holds camera.json)")
    parser.add_argument("--split", help="Only this split, e.g. test or train")
    parser.add_argument("--max-frames", type=int, default=0, help="Log at most this many images")
    parser.add_argument("--point-stride", type=int, default=2, help="Use every n-th pixel for points")
    parser.add_argument("--no-points", action="store_true", help="Do not log the 3D point cloud")
    parser.add_argument("--no-models", action="store_true", help="Do not draw the object models")
    return parser.parse_args()


def color_of(obj_id: int) -> tuple[int, int, int]:
    return PALETTE[obj_id % len(PALETTE)]


def log_models(dataset: BOPDataset) -> list[int]:
    """Log each object model once (static), in metres. Returns the logged IDs."""
    logged = []
    for obj_id in dataset.obj_ids:
        path = dataset.root / "models" / f"obj_{obj_id:06d}.ply"
        if not path.is_file():
            continue
        mesh = trimesh.load(path, process=False)
        rr.log(
            f"world/camera/objects/obj_{obj_id:06d}",
            rr.Mesh3D(
                vertex_positions=np.asarray(mesh.vertices) / 1000.0,  # BOP models are in mm
                triangle_indices=np.asarray(mesh.faces),
                vertex_normals=np.asarray(mesh.vertex_normals),
                albedo_factor=(*color_of(obj_id), 255),
            ),
            static=True,
        )
        logged.append(obj_id)
    return logged


def depth_points(depth: np.ndarray, rgb: np.ndarray | None, K: np.ndarray, stride: int):
    """Back-project every stride-th valid depth pixel to camera-frame points."""
    d = depth[::stride, ::stride]
    v, u = np.mgrid[0 : depth.shape[0] : stride, 0 : depth.shape[1] : stride]
    valid = d > 0
    z = d[valid]
    x = (u[valid] - K[0, 2]) / K[0, 0] * z
    y = (v[valid] - K[1, 2]) / K[1, 1] * z
    colors = rgb[::stride, ::stride][valid] if rgb is not None else None
    return np.stack([x, y, z], -1), colors


def main() -> None:
    args = parse_args()
    dataset = BOPDataset(args.dataset)
    logger.info(f"Loaded {dataset}")
    indices = dataset.get_split_indices(args.split) if args.split else list(range(len(dataset)))
    if args.max_frames:
        indices = indices[: args.max_frames]

    rr.init("bop_dataset_viewer", spawn=True)
    rr.send_blueprint(
        rrb.Horizontal(
            rrb.Spatial3DView(name="3D", origin="world"),
            rrb.Vertical(
                rrb.Spatial2DView(
                    name="Color + masks",
                    origin="world/camera/image",
                    contents=["$origin/rgb", "$origin/masks"],
                ),
                rrb.Spatial2DView(
                    name="Depth", origin="world/camera/image", contents=["$origin/depth"]
                ),
            ),
            column_shares=[3, 2],
        )
    )
    rr.log(
        "world",
        rr.AnnotationContext(
            [(oid, f"obj_{oid:06d}", color_of(oid)) for oid in dataset.obj_ids]
        ),
        static=True,
    )
    model_ids = [] if args.no_models else log_models(dataset)
    if model_ids:
        logger.info(f"Logged {len(model_ids)} object models")

    for frame, idx in enumerate(indices):
        item = dataset[idx]
        rr.set_time("frame", sequence=frame)
        K = np.asarray(item["cam_K"], dtype=np.float64)
        rgb, depth = item["image"], item["depth"]
        height, width = (rgb if rgb is not None else depth).shape[:2]

        # Camera pose in the world when the dataset stores it, otherwise at the origin.
        if item["world_to_camera"] is not None:
            cam_to_world = np.linalg.inv(item["world_to_camera"])
            rr.log("world/camera", rr.Transform3D(translation=cam_to_world[:3, 3], mat3x3=cam_to_world[:3, :3]))
        rr.log("world/camera/image", rr.Pinhole(image_from_camera=K, resolution=[width, height]))
        if rgb is not None:
            rr.log("world/camera/image/rgb", rr.Image(rgb))
        if depth is not None:
            rr.log("world/camera/image/depth", rr.DepthImage(depth, meter=1.0, colormap="turbo"))
            if not args.no_points:
                points, colors = depth_points(depth, rgb, K, args.point_stride)
                rr.log("world/camera/points", rr.Points3D(points, colors=colors, radii=0.0008))

        annotations = item["annotations"]
        obj_ids = [int(o) for o in annotations.obj_ids]
        poses = annotations.poses.data if len(annotations) else np.zeros((0, 4, 4))

        # Visible masks as one segmentation image: pixel value = object ID.
        if annotations.visible_masks is not None and len(annotations):
            seg = np.zeros((height, width), dtype=np.uint16)
            for k in range(len(annotations)):
                seg[annotations.visible_masks[k]] = obj_ids[k]
            rr.log("world/camera/image/masks", rr.SegmentationImage(seg))
        else:
            rr.log("world/camera/image/masks", rr.Clear(recursive=False))

        # Pose axes per instance; clear last frame's first.
        rr.log("world/camera/poses", rr.Clear(recursive=True))
        for k, (obj_id, pose) in enumerate(zip(obj_ids, poses)):
            rr.log(
                f"world/camera/poses/{k}",
                rr.Transform3D(translation=pose[:3, 3], mat3x3=pose[:3, :3]),
                rr.TransformAxes3D(axis_length=0.05),
            )

        # Every model is drawn once per instance of it in this image.
        for obj_id in model_ids:
            mine = [pose for oid, pose in zip(obj_ids, poses) if oid == obj_id]
            if mine:
                rr.log(
                    f"world/camera/objects/obj_{obj_id:06d}",
                    rr.InstancePoses3D(
                        translations=[p[:3, 3] for p in mine], mat3x3=[p[:3, :3] for p in mine]
                    ),
                )
            else:  # not in this image: hide it
                rr.log(
                    f"world/camera/objects/obj_{obj_id:06d}",
                    rr.InstancePoses3D(translations=[[0, 0, 0]], scales=[[0, 0, 0]]),
                )

        rr.log(
            "world/camera/info",
            rr.TextDocument(
                f"{item['split']} / scene {item['scene_id']} / image {item['im_id']} - "
                f"{len(annotations)} objects"
            ),
        )
        if frame % 50 == 0:
            logger.info(f"Logged {frame + 1}/{len(indices)} images")
    logger.success(f"Logged {len(indices)} images. Scrub the 'frame' timeline in Rerun.")


if __name__ == "__main__":
    main()
