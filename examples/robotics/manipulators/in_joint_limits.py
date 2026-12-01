"""
Checks whether joint configurations lie within the limits derived from the robot's URDF.

Supports Universal Robots (UR), Epson, virtual, and Isaac Sim.

Usage:
    python in_joint_limits.py [--ip <ROBOT_IP>] [--prim_path <PRIM_PATH>]
"""

import argparse

from loguru import logger

from telekinesis.synapse.robots.manipulators import universal_robots


def main(ip: str | None, prim_path: str | None) -> None:
    """Check the robot's current joint configuration and an out-of-range one."""

    # ===================== Create Robot ==========================================
    robot = universal_robots.UniversalRobotsUR10E(name='UR10e')

    try:
        #===================== Connect Robot ==========================================
        if ip:
            robot.connect(ip=ip)
        elif prim_path:
            robot.connect(simulation_prim_path=prim_path)

        # ==================== Run Skill ============================================
        current_joint_positions = robot.get_joint_positions()
        logger.success(
            f"Current joint positions within limits: "
            f"{robot.in_joint_limits(q=current_joint_positions, verbose=True)}"
        )

        out_of_range = robot.joint_limits[:, 1] + 10.0  # 10 deg past every upper limit
        logger.info(
            f"Configuration past the upper limits within limits: "
            f"{robot.in_joint_limits(q=out_of_range, verbose=True)}"
        )
    except (ConnectionError, OSError, RuntimeError, TypeError, ValueError) as e:
        logger.error(f"Error occurred: {e}")
    finally:
        robot.disconnect()
        robot.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check whether joint configurations lie within limits")
    parser.add_argument("--ip", type=str, default=None,
                         help="UR robot IP address for real hardware, e.g. 192.168.1.100")
    parser.add_argument("--prim_path", type=str, default=None,
                         help='Isaac Sim articulation prim path, e.g. "/World/ur10e"')
    args = parser.parse_args()

    main(ip=args.ip, prim_path=args.prim_path)
