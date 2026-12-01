"""
Read per-link visual mesh world transforms for a manipulator.

Supports Universal Robots (UR), Epson, and virtual.

Usage:
    python get_visual_mesh_transforms.py
    python get_visual_mesh_transforms.py --save-rrd get_visual_mesh_transforms.rrd
"""

import argparse

import numpy as np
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
    """Read every link's visual-mesh world transform at the current joint configuration."""

    #===================== Start Rerun ==========================================
    recording = init_rerun("telekinesis_synapse_get_visual_mesh_transforms", save_rrd)

    #===================== Create Robot ==========================================
    robot = universal_robots.UniversalRobotsUR10E(name='UR10e')

    # ==================== Run Skill ============================================
    transforms = robot.get_visual_mesh_transforms()
    logger.info(f"Number of links with visual meshes: {len(transforms)}")

    # Convert each 4x4 transformation matrix to a pose [x, y, z, rx, ry, rz] (m, deg)
    for name, T in transforms.items():
        pose = tfutils.transformation_matrix_to_pose(T, rot_type="deg")
        logger.success(f"{name}: pose [m, deg] = {pose}")

    # ==================== Visualization (Optional) =============================
    # The robot is drawn once, with an RGB axis triad at every link's visual-mesh transform.
    robot.visualize_rerun(recording_stream=recording, live=False)
    origins = np.array([T[:3, 3] for T in transforms.values()])
    axes = np.array([T[:3, :3].T * 0.12 for T in transforms.values()])  # rows are the x, y, z axes
    for axis, color in zip(range(3), ([255, 0, 0], [0, 200, 0], [0, 80, 255])):
        rr.log(f"/mesh_frames/axis_{'xyz'[axis]}", rr.Arrows3D(
            origins=origins, vectors=axes[:, axis], colors=[color] * len(origins), radii=0.003))
    # The link names sit in a column beside the robot, joined to their frames by lines.
    names = sorted(transforms, key=lambda name: -transforms[name][2, 3])
    label_positions = [[1.0, 0.2, 1.2 - 0.12 * k] for k in range(len(names))]
    rr.log("/mesh_frames/names", rr.Points3D(label_positions, radii=0.01, labels=names, show_labels=True))
    rr.log("/mesh_frames/leaders", rr.LineStrips3D(
        [[transforms[name][:3, 3], position] for name, position in zip(names, label_positions)], radii=0.002))

    robot.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visual mesh transforms Synapse example")
    parser.add_argument("--save-rrd", type=str, default=None,
                        help="Save the Rerun recording to this .rrd file instead of opening the viewer")
    args = parser.parse_args()

    main(save_rrd=args.save_rrd)
