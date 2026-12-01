"""
Resets a UR10e controller whose motors are off, after the physical cause is cleared.

Supports Universal Robots (UR), Epson, and Dobot.

Usage:
    python reset_controller.py [--ip <ROBOT_IP>]
"""

import argparse

from loguru import logger

from telekinesis.synapse.robots.manipulators import universal_robots


def main(ip: str | None) -> None:
    """Reset the controller if its motors are off."""

    #===================== Create Robot ==========================================
    robot = universal_robots.UniversalRobotsUR10E(name='UR10e')

    try:
        #===================== Connect Robot ==========================================
        if ip:
            robot.connect(ip=ip)

        # ==================== Run Skill ============================================
        status = robot.get_status()
        if status.controller is None:
            logger.info("No controller status: pass --ip to reset a real controller.")
        elif not status.controller.motors_on:
            logger.warning(
                "Motors are off. Release any physical E-stop or safeguard before "
                "continuing with controller reset."
            )
            robot.reset_controller()
            logger.success("Controller reset. Turn motors on with motor_on() when permitted.")
        else:
            logger.success("Motors are already on; no reset required.")
    except RuntimeError as e:
        logger.error(f"Error occurred: {e}")
    finally:
        robot.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Reset a robot controller Synapse example")
    parser.add_argument("--ip", type=str, default=None,
                         help="UR robot IP address for real hardware, e.g. 192.168.1.100")
    args = parser.parse_args()

    main(ip=args.ip)
