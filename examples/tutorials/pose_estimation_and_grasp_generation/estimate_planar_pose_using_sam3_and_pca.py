"""
Demonstrates planar picking by name: SAM3 + PCA in one request.

Application: picking a named part type from a tray, bin or conveyor that
also holds other objects (cables, tools, packaging), e.g. "metal part".

The server runs the whole pipeline: SAM3 (Cornea) segments the parts named
by the prompt, one is chosen by `selection_policy`, and its principal axis
and position come from `calculate_mask_pca` and `estimate_planar_pose`
(Pupil).
"""

import argparse
from pathlib import Path

import numpy as np
import rerun as rr
from loguru import logger

from telekinesis import datatypes, vitreous


def estimate_planar_pose_using_sam3_and_pca_example(visualize=True):
    """Finds the pick pose of a cast housing by its name.

    Args:
        visualize: Whether to show the result in the rerun viewer.
    """
    # ===================== Load Data ==========================================
    data_dir = (
        Path(__file__).resolve().parents[3] / "data" / "pose_estimation_and_grasp_generation"
    )

    # Top-down IDS camera image of cast aluminium housings in a bin.
    rgb_image = datatypes.Image.from_path(str(data_dir / "cast_housings_bin.png"))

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
    # This camera has no depth sensor. The parts lie on a surface at the
    # cell's known working distance (0.25 m), so every pixel gets that depth.
    depth_image = datatypes.DepthImage(
        np.full((rgb_image.height, rgb_image.width), 0.25, dtype=np.float32)
    )

    # ===================== Run Skill ==========================================
    pose, transform, mask, score, num_instances = (
        vitreous.estimate_planar_pose_using_sam3_and_pca(
            rgb_image=rgb_image,
            depth_image=depth_image,
            camera_calibration=camera_calibration,
            objects="metal part",
            # The housing at the top edge is cut off; the largest mask is
            # the fully visible one.
            selection_policy="largest_area",
        )
    )

    # ===================== Log ================================================
    x, y, z, _, _, yaw = np.asarray(pose.data, float)
    logger.success(
        f"{num_instances.data} part(s) found, SAM3 score {score.data:.2f}; "
        f"pick pose: x={x * 1000:.1f} mm, y={y * 1000:.1f} mm, "
        f"z={z * 1000:.1f} mm, yaw={yaw:.1f} deg"
    )
    logger.info(f"Pose (camera frame): {pose}")

    # ===================== Visualization (Optional) ===========================
    if visualize:
        rr.init("estimate_planar_pose_using_sam3_and_pca_example", spawn=True)
        datatypes.visualize(rgb_image, entity_path="/image")
        datatypes.visualize(mask, entity_path="/image/mask")
        datatypes.visualize(pose, entity_path="/pose", label="pick pose")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-visualize", action="store_true")
    args = parser.parse_args()
    estimate_planar_pose_using_sam3_and_pca_example(not args.no_visualize)
