"""
Demonstrates planar picking by name: SAM3 + PCA in one request.

Application: picking a named part type from a tray, bin or conveyor that
also holds other objects (cables, tools, packaging), e.g. "metal bar".

The server runs the whole pipeline: SAM3 (Cornea) segments the parts named
by the prompt and one is chosen by `selection_policy`. Its position is the
mask centroid at the median depth inside the mask, and its yaw is the
mask's principal axis, in the camera frame (`camera_T_object`).
"""

import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from loguru import logger

from telekinesis import datatypes, vitreous


def estimate_planar_pose_using_sam3_and_pca_example():
    """Finds the pick pose of a flat metal bar in a bin by its name."""
    # ===================== Load Data ==========================================
    # Top-down grayscale image of flat metal bars in a bin (XYZ-IBD dataset).
    rgb_image = datatypes.Image.from_url(
        "https://assets.telekinesis.ai/examples/v1/images/xyzibd_flat_bars_bin_gray.png"
    )

    # ===================== Camera Calibration =================================
    # Pinhole intrinsics for this 1280 x 920 image, without lens distortion:
    # [[fx, 0, cx], [0, fy, cy], [0, 0, 1]] in pixels.
    intrinsic_matrix = np.array(
        [
            [1100.0, 0.0, 640.0],
            [0.0, 1100.0, 460.0],
            [0.0, 0.0, 1.0],
        ]
    )
    camera_calibration = datatypes.CameraCalibration.from_intrinsic_matrix(
        intrinsic_matrix=intrinsic_matrix,
        width=rgb_image.width,
        height=rgb_image.height,
    )

    # ===================== Depth Image ========================================
    # Only the 2D image is used here. The bars lie flat in the bin at the
    # cell's known working distance (0.4 m), so every pixel gets that depth.
    depth_image = datatypes.DepthImage(
        np.full((rgb_image.height, rgb_image.width), 0.4, dtype=np.float32)
    )

    # ===================== Run Skill ==========================================
    objects = "metal bar"  # SAM3 text prompt
    selection_policy = "largest_area"  # the largest mask is a fully visible bar

    pose, transform, mask, score, num_instances = (
        vitreous.estimate_planar_pose_using_sam3_and_pca(
            rgb_image=rgb_image,
            depth_image=depth_image,
            camera_calibration=camera_calibration,
            objects=objects,
            selection_policy=selection_policy,
        )
    )

    # ===================== Log ================================================
    logger.info(f"pose [x, y, z, roll, pitch, yaw] (m, deg): {np.round(pose.data, 4)}")
    logger.info(f"transform (camera_T_object):\n{np.round(transform.data, 4)}")
    logger.info(f"mask: {np.count_nonzero(mask.data)} object pixels")
    logger.info(f"score: {score.data:.3f}")
    logger.info(f"num_instances: {num_instances.data}")

    # ===================== Visualization ======================================
    rr.init("estimate_planar_pose_using_sam3_and_pca_example", spawn=True)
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

    # Detection: the SAM3 mask of the chosen part.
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
    estimate_planar_pose_using_sam3_and_pca_example()
