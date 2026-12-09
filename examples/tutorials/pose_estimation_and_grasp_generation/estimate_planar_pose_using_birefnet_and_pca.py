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

import argparse
from pathlib import Path

import numpy as np
import rerun as rr
from loguru import logger

from telekinesis import datatypes, vitreous


def estimate_planar_pose_using_birefnet_and_pca_example(visualize=True):
    """Finds the pick pose of a cast housing in a bin.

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
        vitreous.estimate_planar_pose_using_birefnet_and_pca(
            rgb_image=rgb_image,
            depth_image=depth_image,
            camera_calibration=camera_calibration,
            contour_min_area=2000,
            selection_policy="largest_area",
        )
    )

    # ===================== Log ================================================
    x, y, z, _, _, yaw = np.asarray(pose.data, float)
    logger.success(
        f"{num_instances.data} part(s) found; pick pose: x={x * 1000:.1f} mm, "
        f"y={y * 1000:.1f} mm, z={z * 1000:.1f} mm, yaw={yaw:.1f} deg"
    )
    logger.info(f"Pose (camera frame): {pose}")

    # ===================== Visualization (Optional) ===========================
    if visualize:
        rr.init("estimate_planar_pose_using_birefnet_and_pca_example", spawn=True)
        datatypes.visualize(rgb_image, entity_path="/image")
        datatypes.visualize(mask, entity_path="/image/mask")
        datatypes.visualize(pose, entity_path="/pose", label="pick pose")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-visualize", action="store_true")
    args = parser.parse_args()
    estimate_planar_pose_using_birefnet_and_pca_example(not args.no_visualize)
