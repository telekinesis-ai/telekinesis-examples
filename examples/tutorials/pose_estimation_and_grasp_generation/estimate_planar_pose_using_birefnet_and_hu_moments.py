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

The carrier ring has nine-fold symmetry, so its yaw is only meaningful
modulo 40 deg; any of those orientations is a valid grasp.
"""

import argparse
from pathlib import Path

import numpy as np
import rerun as rr
from loguru import logger

from telekinesis import datatypes, vitreous


def estimate_planar_pose_using_birefnet_and_hu_moments_example(visualize=True):
    """Finds the carrier ring on the conveyor by its outline.

    Args:
        visualize: Whether to show the result in the rerun viewer.
    """
    # ===================== Load Data ==========================================
    data_dir = (
        Path(__file__).resolve().parents[3] / "data" / "pose_estimation_and_grasp_generation"
    )

    # Top-down IDS camera image of a machined carrier ring on a conveyor.
    rgb_image = datatypes.Image.from_path(str(data_dir / "carrier_ring_conveyor.png"))

    # Outline of the part, taught once from a separate reference photo.
    template_mask = datatypes.SegmentationImage.from_path(
        str(data_dir / "carrier_ring_template_mask.png")
    )

    # ===================== Camera Calibration =================================
    # The image is undistorted, so the intrinsic matrix is all that is needed:
    # [[fx, 0, cx], [0, fy, cy], [0, 0, 1]] in pixels.
    camera_calibration = datatypes.CameraCalibration.from_intrinsic_matrix(
        intrinsic_matrix=[
            [891.671, 0.0, 503.574],
            [0.0, 891.934, 387.669],
            [0.0, 0.0, 1.0],
        ],
        width=rgb_image.width,
        height=rgb_image.height,
    )

    # ===================== Depth Image ========================================
    # This camera has no depth sensor. The part lies on the conveyor at the
    # cell's known working distance (0.25 m), so every pixel gets that depth.
    depth_image = datatypes.DepthImage(
        np.full((rgb_image.height, rgb_image.width), 0.25, dtype=np.float32)
    )

    # ===================== Run Skill ==========================================
    pose, transform, mask, score, num_instances = (
        vitreous.estimate_planar_pose_using_birefnet_and_hu_moments(
            rgb_image=rgb_image,
            depth_image=depth_image,
            camera_calibration=camera_calibration,
            template_mask=template_mask,
            # Reject the pick if nothing on the belt resembles the part.
            hu_max_distance=0.1,
            contour_min_area=2000,
        )
    )

    # ===================== Log ================================================
    x, y, z, _, _, yaw = np.asarray(pose.data, float)
    logger.success(
        f"{num_instances.data} part(s) found; best Hu distance {score.data:.4f}; "
        f"pick pose: x={x * 1000:.1f} mm, y={y * 1000:.1f} mm, "
        f"z={z * 1000:.1f} mm, yaw={yaw:.1f} deg"
    )
    logger.info(f"Pose (camera frame): {pose}")

    # ===================== Visualization (Optional) ===========================
    if visualize:
        rr.init("estimate_planar_pose_using_birefnet_and_hu_moments_example", spawn=True)
        datatypes.visualize(template_mask, entity_path="/template")
        datatypes.visualize(rgb_image, entity_path="/image")
        datatypes.visualize(mask, entity_path="/image/mask")
        datatypes.visualize(pose, entity_path="/pose", label="pick pose")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-visualize", action="store_true")
    args = parser.parse_args()
    estimate_planar_pose_using_birefnet_and_hu_moments_example(not args.no_visualize)
