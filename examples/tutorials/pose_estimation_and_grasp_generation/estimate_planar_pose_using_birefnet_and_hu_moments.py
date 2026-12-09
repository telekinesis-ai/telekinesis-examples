"""
Demonstrates shape-based planar picking: BiRefNet + Hu moments in one request.

Application: conveyor picking and part feeding where only parts with a
known outline must be picked; anything else on the belt is ignored. The
outline is taught once from a reference photo of the part.

The server runs the whole pipeline: BiRefNet (Cornea) segments the
foreground, `detect_contours` (Retina) splits it into parts,
`match_contours_using_hu_moments` (Retina) picks the part whose outline
best matches the template (independent of position, rotation and scale),
and `calculate_mask_pca` / `estimate_planar_pose` (Pupil) give its pose.
"""

import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from loguru import logger

from telekinesis import datatypes, vitreous


def estimate_planar_pose_using_birefnet_and_hu_moments_example():
    """Finds an eye bolt on the conveyor by its outline."""
    # ===================== Load Data ==========================================
    # Top-down image of eye bolts and gears lying flat on a conveyor belt.
    rgb_image = datatypes.Image.from_url(
        "https://assets.telekinesis.ai/examples/v1/images/parts-on-conveyor.png"
    )

    # Outline of an eye bolt, taught once from a separate reference photo.
    template_mask = datatypes.SegmentationImage.from_url(
        "https://assets.telekinesis.ai/examples/v1/images/eye_bolt_template_mask.png"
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
    hu_max_distance = 0.1  # reject the pick if nothing resembles the eye bolt
    contour_min_area = 2000  # px; drops the gears

    pose, transform, mask, score, num_instances = (
        vitreous.estimate_planar_pose_using_birefnet_and_hu_moments(
            rgb_image=rgb_image,
            depth_image=depth_image,
            camera_calibration=camera_calibration,
            template_mask=template_mask,
            hu_max_distance=hu_max_distance,
            contour_min_area=contour_min_area,
        )
    )

    # ===================== Log ================================================
    logger.info(f"pose [x, y, z, roll, pitch, yaw] (m, deg): {np.round(pose.data, 4)}")
    logger.info(f"transform (camera_T_object):\n{np.round(transform.data, 4)}")
    logger.info(f"mask: {np.count_nonzero(mask.data)} object pixels")
    logger.info(f"best Hu distance: {score.data}")
    logger.info(f"num_instances: {num_instances.data}")

    # ===================== Visualization ======================================
    rr.init("estimate_planar_pose_using_birefnet_and_hu_moments_example", spawn=True)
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
    estimate_planar_pose_using_birefnet_and_hu_moments_example()
