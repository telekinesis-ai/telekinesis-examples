"""
Demonstrates planar picking from your own segmentation model + Hu moments.

Application: bin or tray picking with a segmentation model trained on
your parts, when generic segmenters are not reliable. Here: pick the slotted
bracket whose outline best matches the part's CAD outline from a bin of
brackets.

1. Client side: a custom Iris model segments every part (instance labels).
   Its saved output is loaded here, so the example runs anywhere.
2. Server side, one request: each part's outline (Retina) is compared with
   the bracket's outline rendered from its CAD using Hu moments, and the
   best match's position and yaw come from Pupil.
"""

import json
from pathlib import Path

import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from loguru import logger

from telekinesis import datatypes, vitreous


# TEMPORARY: local copies of the files, until they are uploaded to the assets server.
DATA = (
    Path(__file__).resolve().parents[3]
    / "data"
    / "pose_estimation_and_grasp_generation"
)


def estimate_planar_pose_using_mask_and_hu_moments_example():
    """Finds the best-matching slotted bracket in a bin by its outline."""
    # ===================== Load Data ==========================================
    # RealSense RGB-D frame of a bin of slotted brackets. The depth image
    # is stored in units of 0.1 mm; depth_scale converts it to metres.
    rgb_image = datatypes.Image.from_path(DATA / "images/bracket_bin.png")
    depth_image = datatypes.DepthImage.from_path(
        DATA / "depth_images/bracket_bin.png",
        depth_scale=0.0001,
    )

    # Top-down outline of the bracket, rendered from its CAD model.
    template_mask = datatypes.SegmentationImage.from_path(
        DATA / "images/slotted_bracket_template_mask.png"
    )

    # ===================== Camera Calibration =================================
    # RealSense colour-camera intrinsics, [[fx, 0, cx], [0, fy, cy], [0, 0, 1]].
    intrinsic_matrix = np.array(
        [
            [429.88900143880596, 0.0, 420.9985841812585],
            [0.0, 429.47734451593567, 244.810290190968],
            [0.0, 0.0, 1.0],
        ]
    )
    camera_calibration = datatypes.CameraCalibration.from_intrinsic_matrix(
        intrinsic_matrix=intrinsic_matrix,
        width=rgb_image.width,
        height=rgb_image.height,
    )

    # ===================== Segment Parts ======================================
    # The saved output of a custom Iris segmentation model trained on these
    # parts: 0 = background, 1..N = parts, best score first.
    instance_labels = datatypes.SegmentationImage.from_path(
        DATA / "images/bracket_bin_instance_labels.png"
    )
    instances = json.loads((DATA / "data/bracket_bin_instances.json").read_text())[
        "instances"
    ]
    logger.info(f"Custom model: {len(instances)} brackets in the bin")

    # ===================== Run Skill ==========================================
    hu_max_distance = 0.2  # reject the pick if no part's outline resembles the bracket
    contour_min_area = 300  # px; drops small fragments

    pose, transform, mask, score, num_instances = (
        vitreous.estimate_planar_pose_using_mask_and_hu_moments(
            mask=instance_labels,
            depth_image=depth_image,
            camera_calibration=camera_calibration,
            template_mask=template_mask,
            hu_max_distance=hu_max_distance,
            contour_min_area=contour_min_area,
        )
    )

    # ===================== Log ================================================
    chosen = np.bincount(instance_labels.data[mask.data > 0]).argmax()
    class_name = next(i["class_name"] for i in instances if i["label"] == chosen)
    logger.info(f"best match: instance {chosen} ({class_name})")
    logger.info(f"pose [x, y, z, roll, pitch, yaw] (m, deg): {np.round(pose.data, 4)}")
    logger.info(f"transform (camera_T_object):\n{np.round(transform.data, 4)}")
    logger.info(f"mask: {np.count_nonzero(mask.data)} object pixels")
    logger.info(f"best Hu distance: {score.data}")
    logger.info(f"num_instances: {num_instances.data}")

    # ===================== Visualization ======================================
    rr.init("estimate_planar_pose_using_mask_and_hu_moments_example", spawn=True)
    rr.send_blueprint(
        rrb.Horizontal(
            rrb.Vertical(
                rrb.Spatial2DView(origin="/detection", name="Detection"),
                rrb.Spatial2DView(
                    origin="/image", name="Image with Detection and Pose"
                ),
            ),
            rrb.Spatial3DView(origin="/scene", name="3D Scene"),
            column_shares=[1, 2],
        )
    )

    # Detection: the mask of the part whose outline best matches the template.
    datatypes.visualize(mask, entity_path="/detection")

    # Image with detection and pose: the mask in green over the image and the
    # pose's 3 cm axes projected into the image (X red, Y green, Z blue).
    datatypes.visualize(rgb_image, entity_path="/image")
    rr.log(
        "/image/detection",
        rr.AnnotationContext(
            [(0, "background", (0, 0, 0, 0)), (1, "detection", (0, 220, 120))]
        ),
        rr.SegmentationImage((mask.data > 0).astype(np.uint8), opacity=0.4),
    )
    object_pose = transform.data
    points = object_pose[:3, 3] + np.vstack([np.zeros(3), 0.03 * object_pose[:3, :3].T])
    pixels = (points @ intrinsic_matrix.T)[:, :2] / points[:, 2:]
    rr.log(
        "/image/pose",
        rr.Arrows2D(
            origins=[pixels[0]] * 3,
            vectors=pixels[1:] - pixels[0],
            colors=[[255, 0, 0], [0, 255, 0], [0, 0, 255]],
            radii=2,
        ),
    )

    # 3D scene: the coloured point cloud in the camera frame and the pose's
    # 3 cm axes on the part. The skill keeps the valid pixels within 1 m in
    # pixel order, so the same pixels give the colours.
    point_cloud = vitreous.convert_depth_image_to_point_cloud(
        depth_image=depth_image,
        intrinsic_matrix=intrinsic_matrix,
        depth_max=1.0,
    )
    kept = (depth_image.depth > 0) & (depth_image.depth <= 1.0)
    datatypes.visualize(
        datatypes.PointCloud(
            positions=point_cloud.positions, colors=rgb_image.data[kept]
        ),
        entity_path="/scene/point_cloud",
    )
    rr.log(
        "/scene/pose",
        rr.Transform3D(translation=object_pose[:3, 3], mat3x3=object_pose[:3, :3]),
        rr.TransformAxes3D(axis_length=0.03),
    )


if __name__ == "__main__":
    estimate_planar_pose_using_mask_and_hu_moments_example()
