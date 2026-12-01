"""
Turns on robot motors after the controller reports a permitted safety state.

Supports Universal Robots (UR), Epson, and Dobot.

Usage:
    python motor_on.py --ip <ROBOT_IP>
"""

import argparse

from loguru import logger

from telekinesis.synapse.robots.manipulators import universal_robots


def main(ip: str) -> None:
    """Turn on physical robot motors."""

    #===================== Create Robot ==========================================
    robot = universal_robots.UniversalRobotsUR10E(name='UR10e')

    try:
        #===================== Connect Robot ==========================================
        robot.connect(ip=ip)

        # ==================== Run Skill ============================================
        robot.motor_on()
        logger.success("Robot motors turned on.")
    except RuntimeError as e:
        logger.error(f"Error occurred: {e}")
    finally:
        robot.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Turn on robot motors Synapse example")
    parser.add_argument("--ip", type=str, required=True,
                         help="UR robot IP address for real hardware, e.g. 192.168.1.100")
    args = parser.parse_args()

    main(ip=args.ip)
