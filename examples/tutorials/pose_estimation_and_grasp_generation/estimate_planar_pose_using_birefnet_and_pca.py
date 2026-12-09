"""
Demonstrates planar picking: BiRefNet + contours + PCA in one request.

Application: picking flat parts lying on a tray, table or conveyor seen
from above, when no prompt or model is needed: the part is whatever
stands out from the background (cast housings, sheet-metal blanks,
gaskets).

The server runs the whole pipeline: BiRefNet (Cornea) segments the
foreground, `detect_contours` (Retina) splits it into parts, the largest
fully visible part is chosen, and its principal axis and position come
from `calculate_mask_pca` and `estimate_planar_pose` (Pupil).
"""

import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from loguru import logger

from telekinesis import datatypes, vitreous


def estimate_planar_pose_using_birefnet_and_pca_example():
    """Finds the pick pose of the largest eye bolt on a conveyor."""
    # ===================== Load Data ==========================================
    # Top-down image of eye bolts and gears lying flat on a conveyor belt.
    rgb_image = datatypes.Image.from_url(
        "https://assets.telekinesis.ai/examples/v1/images/parts-on-conveyor.png"
    )

    # ===================== Camera Calibration =================================
    # Pinhole intrinsics for this 848 x 480 image, without lens distortion:
    # [[fx, 0, cx], [0, fy, cy], [0, 0, 1]] in pixels.
    intrinsic_matrix = np.array(
        [
            [603.0, 0.0, 424.0],
            [0.0, 603.0, 240.0],
            [0.0, 0.0, 1.0],
        ]
    )
    camera_calibration = datatypes.CameraCalibration.from_intrinsic_matrix(
        intrinsic_matrix=intrinsic_matrix,
        width=rgb_image.width,
        height=rgb_image.height,
    )

    # ===================== Depth Image ========================================
    # This camera has no depth sensor. The parts lie flat on the belt at the
    # cell's known working distance (0.6 m), so every pixel gets that depth.
    depth_image = datatypes.DepthImage(
        np.full((rgb_image.height, rgb_image.width), 0.6, dtype=np.float32)
    )

    # ===================== Run Skill ==========================================
    contour_min_area = 5000  # px; drops the gears and the small eye bolts
    selection_policy = "largest_area"  # the largest mask is a fully visible part

    pose, transform, mask, score, num_instances = (
        vitreous.estimate_planar_pose_using_birefnet_and_pca(
            rgb_image=rgb_image,
            depth_image=depth_image,
            camera_calibration=camera_calibration,
            contour_min_area=contour_min_area,
            selection_policy=selection_policy,
        )
    )

    # ===================== Log ================================================
    logger.info(f"pose [x, y, z, roll, pitch, yaw] (m, deg): {np.round(pose.data, 4)}")
    logger.info(f"transform (camera_T_object):\n{np.round(transform.data, 4)}")
    logger.info(f"mask: {np.count_nonzero(mask.data)} object pixels")
    logger.info(f"score: {score.data}")
    logger.info(f"num_instances: {num_instances.data}")

    # ===================== Visualization ======================================
    rr.init("estimate_planar_pose_using_birefnet_and_pca_example", spawn=True)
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

    # Detection: the chosen part's mask.
    datatypes.visualize(mask, entity_path="/detection")

    # Image with detection and pose: the mask in green over the image and the
    # pose's 5 cm axes projected into the image (X red, Y green, Z blue).
    datatypes.visualize(rgb_image, entity_path="/image")
    rr.log(
        "/image/detection",
        rr.AnnotationContext(
            [(0, "background", (0, 0, 0, 0)), (1, "detection", (0, 220, 120))]
        ),
    )
    rr.log(
        "/image/detection",
        rr.SegmentationImage((mask.data > 0).astype(np.uint8), opacity=0.4),
    )
    object_pose = transform.data
    points = object_pose[:3, 3] + np.vstack([np.zeros(3), 0.05 * object_pose[:3, :3].T])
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
    # 5 cm axes on the part. The constant depth gives one point per pixel, in
    # pixel order, so the image gives the colours.
    point_cloud = vitreous.convert_depth_image_to_point_cloud(
        depth_image=depth_image,
        intrinsic_matrix=intrinsic_matrix,
    )
    datatypes.visualize(
        datatypes.PointCloud(
            positions=point_cloud.positions, colors=rgb_image.data.reshape(-1, 3)
        ),
        entity_path="/scene/point_cloud",
    )
    rr.log(
        "/scene/pose",
        rr.Transform3D(translation=object_pose[:3, 3], mat3x3=object_pose[:3, :3]),
        rr.Arrows3D(
            origins=np.zeros((3, 3)),
            vectors=0.05 * np.eye(3),
            colors=[[255, 0, 0], [0, 255, 0], [0, 0, 255]],
            radii=0.0025,
        ),
    )


if __name__ == "__main__":
    estimate_planar_pose_using_birefnet_and_pca_example()
