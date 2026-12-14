"""
Plan a straight-line TCP motion as far as the robot can follow it, get the fraction of the line
that is planned, and visualize the requested line and the planned part in Rerun.

Supports Universal Robots (UR), Epson, and virtual.

Usage:
    python plan_cartesian_trajectory_with_planned_path_fraction.py
    python plan_cartesian_trajectory_with_planned_path_fraction.py --save-rrd plan_cartesian_trajectory_with_planned_path_fraction.rrd
"""

import argparse

import numpy as np
import rerun as rr
from loguru import logger

from telekinesis.synapse.robots.manipulators import universal_robots

def main(save_rrd: str | None) -> None:
    """Plan a line that ends out of reach, and show how much of it is planned."""

    #===================== Start Rerun ==========================================
    # Live in the viewer, or saved to an .rrd file with --save-rrd
    rr.init("telekinesis_synapse_plan_cartesian_trajectory_with_planned_path_fraction", spawn=save_rrd is None)
    recording = rr.get_global_data_recording()
    if save_rrd:
        recording.save(save_rrd)

    #===================== Create Robot ==========================================
    robot = universal_robots.UniversalRobotsUR10E(name='UR10e')
    robot.visualize_rerun(recording_stream=recording, live=True)

    try:
        #===================== Prepare Target ==========================================
        robot.set_joint_positions(joint_positions=[-90, -90, 90, -90, -90, 0])  # degrees
        q_start = robot.get_joint_positions()

        # [x, y, z, rx, ry, rz] (m, deg): 1.5 m further along x, past the UR10e's 1.3 m reach
        start_cartesian_pose = list(robot.get_cartesian_pose())
        target_cartesian_pose = start_cartesian_pose.copy()
        target_cartesian_pose[0] += 1.5

        # ==================== Run Skill ============================================
        # Without return_planned_path_fraction this target raises RuntimeError. With it,
        # the trajectory stops at the first setpoint IK cannot solve, or before a jump.
        trajectory, planned_path_fraction = robot.plan_cartesian_trajectory(
            cartesian_pose=target_cartesian_pose,
            q_start=q_start,
            return_planned_path_fraction=True,
        )
        logger.info(f"Planned {planned_path_fraction:.0%} of the line, {len(trajectory)} waypoints.")
        if planned_path_fraction < 1.0:
            logger.warning("The whole line cannot be followed: choose a closer target.")

        # ==================== Visualization (Optional) =============================
        # Grey: the requested line. Blue: the planned part. The robot is drawn at the last
        # planned waypoint, as far as it gets along the line.
        tcp_path = np.array([robot.forward_kinematics(joint_positions)[:3]
                             for joint_positions, _ in trajectory])
        rr.log("/plan/requested_line",
               rr.LineStrips3D([[start_cartesian_pose[:3], target_cartesian_pose[:3]]],
                               colors=[[160, 160, 160]], radii=0.002))
        rr.log("/plan/planned_path", rr.LineStrips3D([tcp_path], colors=[[31, 119, 180]], radii=0.006))
        rr.log("/plan/endpoints",
               rr.Points3D([target_cartesian_pose[:3], tcp_path[-1]],
                           colors=[[214, 39, 40], [31, 119, 180]],
                           labels=["target (out of reach)", f"planned {planned_path_fraction:.0%}"],
                           radii=0.015))

        robot.set_joint_positions(joint_positions=trajectory[-1][0])
    except (RuntimeError, TypeError, ValueError) as e:
        logger.error(f"Planning failed: {type(e).__name__}: {e}")
    finally:
        robot.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plan Cartesian trajectory with planned path fraction Synapse example")
    parser.add_argument("--save-rrd", type=str, default=None,
                         help="Save the Rerun recording to this .rrd file instead of opening the viewer")
    args = parser.parse_args()

    main(save_rrd=args.save_rrd)
