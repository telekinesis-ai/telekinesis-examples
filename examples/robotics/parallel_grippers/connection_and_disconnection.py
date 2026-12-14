"""
Demonstrates connecting and disconnecting a parallel gripper.

Supports OnRobot and Robotiq grippers, and Isaac Sim.

Usage:
    python connection_and_disconnection.py (--ip <GRIPPER_IP> | --prim_path <PRIM_PATH>)

Note:
    There is nothing to connect offline, so this example needs --ip or --prim_path.

    Experimental gripper support for Isaac Sim: OnRobot RG2, RG6; Robotiq 2F140, HandE,
    2F85 (USD-based simulation only); Schunk EGU50, EGU60, PZV64. Schunk EGP and PZN+ are not
    currently working.
"""

import argparse
from loguru import logger

from telekinesis.synapse.tools.parallel_grippers import onrobot


def main(ip: str | None,
         protocol: str,
         prim_path: str | None) -> None:
    """Connects to an OnRobot gripper over real hardware or Isaac Sim, then disconnects."""

    #===================== Create Gripper ======================================
    gripper = onrobot.OnRobotRG6()

    try:
        # ==================== Run Skill ============================================
        if ip:
            gripper.connect(ip=ip, protocol=protocol)
            logger.success(f"Connected to the gripper at {ip}.")
        elif prim_path:
            gripper.connect(simulation_prim_path=prim_path)
            logger.success(f"Connected to the gripper at {prim_path}.")
    except (ConnectionError, OSError, RuntimeError) as e:
        logger.error(f"Connection failed: {e}")
    finally:
        gripper.disconnect()
        gripper.shutdown()
        logger.success("Disconnected.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="OnRobot gripper connect/disconnect")
    p.add_argument("--protocol",
                   choices=["MODBUS_TCP"],
                   default="MODBUS_TCP")
    connection_group = p.add_mutually_exclusive_group(required=True)
    connection_group.add_argument("--ip", default=None, help="IP for OnRobot Gripper")
    connection_group.add_argument("--prim_path", type=str, default=None,
                                  help='Isaac Sim gripper prim path, e.g. "/World/onrobot_rg6"')
    args = p.parse_args()

    main(ip=args.ip,
         protocol=args.protocol,
         prim_path=args.prim_path)
