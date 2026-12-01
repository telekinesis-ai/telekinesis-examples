"""
Read per-link world transforms for a manipulator.

Supports Universal Robots (UR), Epson, and virtual.

Usage:
    python get_link_transforms.py
    python get_link_transforms.py --save-rrd get_link_transforms.rrd
"""

import argparse

import rerun as rr
from loguru import logger

from telekinesis.synapse.robots.manipulators import universal_robots
from telekinesis.tf import tfutils


def init_rerun(app_id: str, save_rrd: str | None) -> "rr.RecordingStream":
    """Start a Rerun recording, live in the viewer or saved to an .rrd file."""
    rr.init(app_id, spawn=save_rrd is None)
    recording = rr.get_global_data_recording()
    if save_rrd:
        recording.save(save_rrd)
    return recording


def main(save_rrd: str | None) -> None:
    """Read every link's world transform at the current joint configuration."""

    #===================== Start Rerun ==========================================
    recording = init_rerun("telekinesis_synapse_get_link_transforms", save_rrd)

    #===================== Create Robot ==========================================
    robot = universal_robots.UniversalRobotsUR10E(name='UR10e')

    # ==================== Run Skill ============================================
    transforms = robot.get_link_transforms()
    logger.info(f"Number of frames: {len(transforms)}")

    # Convert each 4x4 transformation matrix to a pose [x, y, z, rx, ry, rz] (m, deg)
    for name, T in transforms.items():
        pose = tfutils.transformation_matrix_to_pose(T, rot_type="deg")
        logger.success(f"{name}: pose [m, deg] = {pose}")

    # ==================== Visualization (Optional) =============================
    # The robot is drawn once, and every link frame is drawn as a set of axes at the
    # transform that get_link_transforms() returned.
    robot.visualize_rerun(recording_stream=recording, live=False)
    for name, T in transforms.items():
        rr.log(f"/link_transforms/{name}", rr.Transform3D(translation=T[:3, 3], mat3x3=T[:3, :3]))
        rr.log(f"/link_transforms/{name}", rr.TransformAxes3D(0.2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Link transforms Synapse example")
    parser.add_argument("--save-rrd", type=str, default=None,
                         help="Save the Rerun recording to this .rrd file instead of opening the viewer")
    args = parser.parse_args()

    main(save_rrd=args.save_rrd)
