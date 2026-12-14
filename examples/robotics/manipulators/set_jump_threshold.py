"""
Set when a trajectory counts as having a joint jump, and is refused before the robot moves,
then move along a straight line that passes the check.

Supports virtual and Isaac Sim. On real hardware the robot controller applies its own limits.

Usage:
    python set_jump_threshold.py [--prim_path <PRIM_PATH>]
    python set_jump_threshold.py --save-rrd set_jump_threshold.rrd
"""

import argparse

import numpy as np
import rerun as rr
from loguru import logger

from telekinesis.synapse.robots.manipulators import universal_robots

def main(prim_path: str | None, save_rrd: str | None) -> None:
    """Change the jump threshold in each mode, then move along a straight line with it."""

    #===================== Start Rerun ==========================================
    # Live in the viewer, or saved to an .rrd file with --save-rrd
    rr.init("telekinesis_synapse_set_jump_threshold", spawn=save_rrd is None)
    recording = rr.get_global_data_recording()
    if save_rrd:
        recording.save(save_rrd)

    #===================== Create Robot ==========================================
    robot = universal_robots.UniversalRobotsUR10E(name='UR10e')

    # ==================== Visualization (Optional) =============================
    # Live: subscribes to the robot's state topic and redraws as it moves.
    robot.visualize_rerun(recording_stream=recording, live=True)

    try:
        #===================== Connect Robot ==========================================
        if prim_path:
            robot.connect(simulation_prim_path=prim_path)
        robot.set_joint_positions(joint_positions=[-90, -90, 90, -90, -90, 0])  # degrees

        #===================== Prepare Target ==========================================
        # 10 cm above where the TCP is now [x, y, z, rx, ry, rz] (m, deg)
        target_cartesian_pose = list(robot.get_cartesian_pose())
        target_cartesian_pose[2] += 0.1

        # ==================== Run Skill ============================================
        # Absolute: no joint may step more than 5 degrees between two waypoints.
        # Below 10 degrees, straight-line planning also solves IK in smaller steps.
        robot.set_jump_threshold(max_step_deg=5.0)
        logger.info(f"Absolute: {robot.get_jump_threshold()}")

        # Relative: no step may be more than 10 times the trajectory's average step
        robot.set_jump_threshold(relative_factor=10.0)
        logger.info(f"Relative: {robot.get_jump_threshold()}")

        # No arguments: jump detection is off
        robot.set_jump_threshold()
        logger.info(f"Off: {robot.get_jump_threshold()}")

        # Back to the initial setting, then plan and make the move. An ordinary straight
        # line has no jump, so it passes the check and the robot moves.
        robot.set_jump_threshold(max_step_deg=30.0)
        logger.info(f"Initial: {robot.get_jump_threshold()}")
        trajectory = robot.plan_cartesian_trajectory(
            cartesian_pose=target_cartesian_pose, q_start=robot.get_joint_positions()
        )
        joint_steps_deg = np.abs(np.diff([joint_positions for joint_positions, _ in trajectory], axis=0))
        logger.info(f"Largest joint step: {joint_steps_deg.max():.2f} deg, under the 30 deg threshold")

        # ==================== Visualization (Optional) =============================
        # The planned TCP path, drawn before the robot moves along it.
        tcp_path = [robot.forward_kinematics(joint_positions)[:3] for joint_positions, _ in trajectory]
        rr.log("/jump_threshold/tcp_path", rr.LineStrips3D([tcp_path], colors=[[31, 119, 180]], radii=0.004))
        rr.log("/jump_threshold/label",
               rr.Points3D([tcp_path[-1]], labels=[f"largest joint step {joint_steps_deg.max():.2f} deg"],
                           radii=0.01))

        robot.set_cartesian_pose(cartesian_pose=target_cartesian_pose)
        logger.success("Moved 10 cm up without a jump.")
    except (ConnectionError, OSError, TypeError, ValueError) as e:
        logger.error(f"Error occurred: {type(e).__name__}: {e}")
    finally:
        robot.disconnect()
        robot.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Set jump threshold Synapse example")
    parser.add_argument("--prim_path", type=str, default=None,
                         help='Isaac Sim articulation prim path, e.g. "/World/ur10e"')
    parser.add_argument("--save-rrd", type=str, default=None,
                         help="Save the Rerun recording to this .rrd file instead of opening the viewer")
    args = parser.parse_args()

    main(prim_path=args.prim_path, save_rrd=args.save_rrd)
