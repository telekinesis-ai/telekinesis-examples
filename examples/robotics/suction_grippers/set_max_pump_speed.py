"""
Demonstrates setting the maximum vacuum-pump speed of a suction gripper.

Supports Piab grippers on the URCAP protocol, and offline. Not supported in Isaac Sim
or for the simulation-only isaacsim.SuctionGripper - the simulation models no pump -
nor on MODBUS_RTU, whose protocol has no parameter for it.

Usage:
    python set_max_pump_speed.py [--ip <ROBOT_IP>]

Note:
    With no arguments the gripper runs offline and the speed is stored on a mock gripper
    in memory. Unlike the vacuum level, it is not pushed to the device on connect().
"""

import argparse
from loguru import logger

from telekinesis.synapse.tools.suction_grippers import piab


def main(ip: str | None) -> None:
    """Sets the maximum pump speed of a Piab gripper to 80%."""

    #===================== Create Gripper ======================================
    gripper = piab.PiabPiCobotElectric()

    try:
        #===================== Connect Gripper =================================
        if ip:
            gripper.connect(ip=ip, protocol="URCAP")

        # ==================== Run Skill ========================================
        gripper.set_max_pump_speed(max_speed=80)
        logger.success("Maximum pump speed set to 80%.")
    except (ConnectionError, OSError) as e:
        logger.error(f"Error occurred: {e}")
    finally:
        gripper.disconnect()
        gripper.shutdown()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Piab gripper set max pump speed")
    p.add_argument("--ip", default=None, help="IP for Robot Controller")
    args = p.parse_args()

    main(ip=args.ip)
