"""
Release a parallel gripper with a single shutdown() call.

Supports OnRobot and Robotiq grippers, offline, and Isaac Sim.

Usage:
    python shutdown.py [--ip <GRIPPER_IP>] [--prim_path <PRIM_PATH>]

Note:
    shutdown() disconnects whichever backend is connected and does nothing otherwise,
    so it raises no error offline, after a connection that failed, or when called twice.

    Experimental gripper support for Isaac Sim: OnRobot RG2, RG6; Robotiq 2F140, HandE,
    2F85 (USD-based simulation only); Schunk EGU50, EGU60, PZV64. Schunk EGP and PZN+ are not
    currently working.
"""

import argparse

from loguru import logger

from telekinesis.synapse.tools.parallel_grippers import onrobot


def main(ip: str | None, prim_path: str | None) -> None:
    """Connect the gripper, then release it with a single shutdown() call."""

    #===================== Create Gripper ======================================
    gripper = onrobot.OnRobotRG6()

    #===================== Connect Gripper =====================================
    if ip:
        gripper.connect(ip=ip, protocol="MODBUS_TCP")
    elif prim_path:
        gripper.connect(simulation_prim_path=prim_path)
    logger.info(f"Connected: {gripper.is_connected}")

    # ==================== Run Skill ============================================
    # Disconnects from whichever backend is active, so no disconnect() call is needed
    gripper.shutdown()
    logger.success(f"Gripper shut down. Connected: {gripper.is_connected}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Release the gripper with shutdown()")
    parser.add_argument("--ip", type=str, default=None, help="IP for OnRobot Gripper")
    parser.add_argument("--prim_path", type=str, default=None,
                        help='Isaac Sim gripper prim path, e.g. "/World/onrobot_rg6"')
    args = parser.parse_args()

    main(ip=args.ip, prim_path=args.prim_path)
