"""
Keep inverse kinematics solutions a margin away from the joint limits, then solve IK with it.

Supports Universal Robots (UR), Epson, and virtual.

Usage:
    python set_ik_joint_limit_margin.py
    python set_ik_joint_limit_margin.py --save-rrd set_ik_joint_limit_margin.rrd
"""

import argparse

import numpy as np
import rerun as rr
from loguru import logger

from telekinesis.synapse.robots.manipulators import universal_robots


def main(save_rrd: str | None) -> None:
    """Set the IK joint limit margin in each form, then solve IK inside the narrowed limits."""

    #===================== Start Rerun ==========================================
    # Live in the viewer, or saved to an .rrd file with --save-rrd
    rr.init("telekinesis_synapse_set_ik_joint_limit_margin", spawn=save_rrd is None)
    recording = rr.get_global_data_recording()
    if save_rrd:
        recording.save(save_rrd)

    #===================== Create Robot ==========================================
    robot = universal_robots.UniversalRobotsUR10E(name='UR10e')
    logger.info(f"Joint limits [deg]: {robot.joint_limits.tolist()}")
    logger.info(f"Margin before [deg]: {robot.ik_joint_limit_margin}")  # all zeros by default

    try:
        # ==================== Run Skill ============================================
        # One value: every joint keeps 5 degrees away from both of its limits
        robot.set_ik_joint_limit_margin(5.0)
        logger.info(f"Same margin for every joint [deg]: {robot.ik_joint_limit_margin}")

        # One value per joint, in robot.joint_names order: only the base joint keeps 10 degrees away
        robot.set_ik_joint_limit_margin([10.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        margin_deg = robot.ik_joint_limit_margin
        logger.info(f"Margin per joint [deg]: {dict(zip(robot.joint_names, margin_deg.tolist()))}")

        # A negative margin is refused
        try:
            robot.set_ik_joint_limit_margin(-1.0)
        except ValueError as e:
            logger.info(f"Refused: {e}")

        # Later IK calls only return solutions within [lower + margin, upper - margin].
        # A pose reachable only inside the margin returns None.
        target_pose = [0.5, 0.2, 0.3, 180.0, 0.0, 0.0]  # [x, y, z, rx, ry, rz] (m, deg)
        q = robot.inverse_kinematics(target_poses=[target_pose])[0]
        if q is None:
            logger.error(f"No IK solution for {target_pose} within the narrowed limits")
            return
        lower_deg = robot.joint_limits[:, 0] + margin_deg
        upper_deg = robot.joint_limits[:, 1] - margin_deg
        within_narrowed_limits = bool(np.all((lower_deg <= q) & (q <= upper_deg)))
        logger.success(f"IK solution [deg]: {q}, within the narrowed limits: {within_narrowed_limits}")

        # ================ Visualization (Optional) ==============================
        robot.set_joint_positions(joint_positions=q)
        robot.visualize_rerun(recording_stream=recording, live=False)

        # A margin of 0 uses the physical limits again
        robot.set_ik_joint_limit_margin(0.0)
        logger.info(f"Margin after reset [deg]: {robot.ik_joint_limit_margin}")
    except (RuntimeError, TypeError, ValueError) as e:
        logger.error(f"Error occurred: {type(e).__name__}: {e}")
    finally:
        robot.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Set IK joint limit margin Synapse example")
    parser.add_argument("--save-rrd", type=str, default=None,
                        help="Save the Rerun recording to this .rrd file instead of opening the viewer")
    args = parser.parse_args()

    main(save_rrd=args.save_rrd)
