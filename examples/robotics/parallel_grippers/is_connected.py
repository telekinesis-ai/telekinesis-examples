"""
Logs whether a parallel gripper is connected, before and after connecting.

Supports OnRobot and Robotiq grippers, offline, and Isaac Sim. Real hardware and Isaac
Sim report True once connected. Offline reports False, even though commands still work:
they move a mock gripper in memory, not a device.

Usage:
    python is_connected.py [--ip <GRIPPER_IP>] [--prim_path <PRIM_PATH>]

Note:
    Unlike the robot's is_connected(), a gripper's is_connected is a property, and it
    counts Isaac Sim as connected.

    Experimental gripper support for Isaac Sim: OnRobot RG2, RG6; Robotiq 2F140, HandE,
    2F85 (USD-based simulation only); Schunk EGU50, EGU60, PZV64. Schunk EGP and PZN+ are not
    currently working.
"""

import argparse

from loguru import logger

from telekinesis.synapse.tools.parallel_grippers import onrobot


def main(ip: str | None, prim_path: str | None) -> None:
    """Log is_connected before and after connecting."""

    #===================== Create Gripper ======================================
    gripper = onrobot.OnRobotRG6()
    logger.info(f"is_connected before connect(): {gripper.is_connected}")

    try:
        #===================== Connect Gripper =================================
        if ip:
            gripper.connect(ip=ip, protocol="MODBUS_TCP")
        elif prim_path:
            gripper.connect(simulation_prim_path=prim_path)

        # ==================== Run Skill ============================================
        logger.success(f"is_connected after connect(): {gripper.is_connected}")
    except (ConnectionError, OSError, RuntimeError) as e:
        logger.error(f"Connection failed: {e}")
    finally:
        gripper.shutdown()
    logger.info(f"is_connected after shutdown(): {gripper.is_connected}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check gripper connection status Synapse example")
    parser.add_argument("--ip", type=str, default=None, help="IP for OnRobot Gripper")
    parser.add_argument("--prim_path", type=str, default=None,
                        help='Isaac Sim gripper prim path, e.g. "/World/onrobot_rg6"')
    args = parser.parse_args()

    main(ip=args.ip, prim_path=args.prim_path)
