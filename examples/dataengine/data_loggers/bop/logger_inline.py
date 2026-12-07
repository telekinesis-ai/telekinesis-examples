"""
Minimal BOP dataset logger example.

Renders synthetic RGB-D frames of two box-shaped objects with known 6D poses
and writes them to a BOP dataset with ``BOPDatasetLogger``: object models,
per-image camera intrinsics, model-to-camera poses, visible masks and depth.
Every 10 frames form a scene; scenes are routed 80/20 across train/val. The
dataset is then exported to COCO for 2D detection.

The output is in the BOP-scenewise format, so bop_toolkit
(https://github.com/thodan/bop_toolkit) can read it directly.

No server or external data is required.

Usage:
    python logger_inline.py
"""

from pathlib import Path

import numpy as np
from loguru import logger
from PIL import Image, ImageDraw
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from telekinesis import datatypes
from telekinesis.dataengine import data_loggers

OUTPUT_PATH = Path("results/inline_bop_dataset")
COCO_OUTPUT_PATH = Path("results/inline_bop_dataset_coco")
MODE = "overwrite"
NUM_FRAMES = 40
IMAGES_PER_SCENE = 10

IMAGE_HEIGHT = 480
IMAGE_WIDTH = 640
INTRINSIC_MATRIX = [[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]]

# Object id -> box size in metres. BOP models are stored in millimetres.
OBJECTS = {1: (0.08, 0.05, 0.03), 2: (0.04, 0.04, 0.10)}


def box_mesh(size: tuple[float, float, float]) -> datatypes.Mesh3D:
    """Create a box mesh centred on its origin.

    Args:
        size: Box extents along x, y and z, in metres.

    Returns:
        The box as a triangle mesh, in metres.
    """
    corners = (np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1], indexing="ij")).reshape(3, -1).T
               * np.asarray(size) / 2)  # fmt: skip
    faces = [[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
             [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]]  # fmt: skip
    return datatypes.Mesh3D(corners, triangle_indices=faces)


def render_frame(
    frame_index: int, models: dict[int, datatypes.Mesh3D]
) -> tuple[np.ndarray, np.ndarray, datatypes.BOPObjectPoseAnnotations]:
    """Render one synthetic RGB-D frame with posed objects.

    Each object's silhouette is the convex hull of its projected vertices
    (exact for convex models). Nearer objects occlude farther ones.

    Args:
        frame_index: Index used to seed the random number generator.
        models: Object id -> model mesh, in metres.

    Returns:
        The RGB image, the depth image in metres, and the annotations.
    """
    random = np.random.default_rng(frame_index)
    image = np.full((IMAGE_HEIGHT, IMAGE_WIDTH, 3), 40, dtype=np.uint8)
    depth = np.full((IMAGE_HEIGHT, IMAGE_WIDTH), 1.0, dtype=np.float32)  # table at 1 m
    intrinsics = np.asarray(INTRINSIC_MATRIX)

    obj_ids, poses, silhouettes = [], [], []
    for obj_id, mesh in models.items():
        pose = np.eye(4)
        pose[:3, :3] = Rotation.random(random_state=frame_index * 10 + obj_id).as_matrix()
        pose[:3, 3] = [random.uniform(-0.12, 0.12), random.uniform(-0.08, 0.08),
                       random.uniform(0.5, 0.8)]  # fmt: skip

        points = (pose[:3, :3] @ mesh.vertex_positions.T + pose[:3, 3:4]).T
        pixels = (intrinsics @ points.T).T
        pixels = pixels[:, :2] / pixels[:, 2:3]
        outline = pixels[ConvexHull(pixels).vertices]
        canvas = Image.new("L", (IMAGE_WIDTH, IMAGE_HEIGHT), 0)
        ImageDraw.Draw(canvas).polygon([tuple(p) for p in outline], fill=255)

        obj_ids.append(obj_id)
        poses.append(pose)
        silhouettes.append(np.asarray(canvas) > 0)

    # Paint far-to-near so nearer objects occlude farther ones.
    visible = np.zeros((len(obj_ids), IMAGE_HEIGHT, IMAGE_WIDTH), dtype=bool)
    for k in sorted(range(len(obj_ids)), key=lambda k: -poses[k][2, 3]):
        visible[:, silhouettes[k]] = False
        visible[k] = silhouettes[k]
        image[silhouettes[k]] = random.integers(80, 255, 3, dtype=np.uint8)
        depth[silhouettes[k]] = poses[k][2, 3]

    annotations = datatypes.BOPObjectPoseAnnotations(
        obj_ids=obj_ids,
        poses=poses,
        visible_masks=visible,
        masks=np.stack(silhouettes),
    )
    return image, depth, annotations


def logger_inline_example() -> None:
    """Log synthetic posed frames into a BOP dataset and export it to COCO."""

    models = {obj_id: box_mesh(size) for obj_id, size in OBJECTS.items()}
    camera = datatypes.CameraCalibration.from_intrinsic_matrix(
        INTRINSIC_MATRIX, width=IMAGE_WIDTH, height=IMAGE_HEIGHT
    )

    # 1. Open the logger with the object models (in metres here, written in mm)
    #    and a default camera. mode="resume" would append new scenes instead.
    dataset_logger = data_loggers.BOPDatasetLogger(
        OUTPUT_PATH,
        mode=MODE,
        models=models,
        model_unit="m",
        camera=camera,
        split_ratios={"train": 0.8, "val": 0.2},
        images_per_scene=IMAGES_PER_SCENE,
    )

    # 2. Log frames. Poses are model-to-camera in metres (OpenCV camera frame);
    #    depth is in metres. A new scene starts every IMAGES_PER_SCENE frames,
    #    or whenever dataset_logger.new_scene() is called.
    for frame_index in range(NUM_FRAMES):
        image, depth, annotations = render_frame(frame_index, models)
        dataset_logger.log(image, annotations, depth=depth)

    # 3. Close the logger to write scene_gt.json, scene_camera.json,
    #    scene_gt_info.json, models_info.json and camera.json.
    dataset_logger.close()
    logger.success(
        f"BOP dataset written to {OUTPUT_PATH}: images {dataset_logger.split_counts}, "
        f"scenes {dataset_logger.scene_counts}"
    )

    # 4. The logged dataset is a BOPDataset; export its 2D annotations to COCO.
    dataset_logger.dataset.to_coco(COCO_OUTPUT_PATH, overwrite=True)
    logger.success(f"COCO dataset written to {COCO_OUTPUT_PATH}")


if __name__ == "__main__":
    logger_inline_example()
