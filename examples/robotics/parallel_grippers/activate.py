"""
Demonstrates activating a parallel gripper.

Supports only Robotiq grippers, offline, and Isaac Sim.

Usage:
    python activate.py [--ip <GRIPPER_IP>] [--prim_path <PRIM_PATH>]
    python activate.py --protocol MODBUS_RTU --serial-port COM4

Note:
    A simulated gripper and the offline mock gripper have no activation cycle, so
    activate() does nothing in Isaac Sim or without --ip, --serial-port or --prim_path.

    Experimental gripper support for Isaac Sim: OnRobot RG2, RG6; Robotiq 2F140, HandE,
    2F85 (USD-based simulation only); Schunk EGU50, EGU60, PZV64. Schunk EGP and PZN+ are not
    currently working.
"""

import argparse
from loguru import logger

from telekinesis.synapse.tools.parallel_grippers import robotiq


def main(ip: str | None,
         serial_port: str | None,
         protocol: str,
         prim_path: str | None) -> None:
    """Activates a Robotiq gripper."""

    #===================== Create Gripper ======================================
    gripper = robotiq.Robotiq2F85()

    try:
        #===================== Connect Gripper =================================
        if ip or serial_port:
            gripper.connect(ip=ip, serial_port=serial_port or "", protocol=protocol)
        elif prim_path:
            gripper.connect(simulation_prim_path=prim_path)

        # ==================== Run Skill ====================================
        gripper.activate()
        logger.success("Gripper activated.")
    except (ConnectionError, OSError) as e:
        logger.error(f"Error occurred: {e}")
    finally:
        gripper.disconnect()
        gripper.shutdown()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Robotiq gripper activate")
    p.add_argument("--protocol",
                   choices=["URCAP", "MODBUS_RTU"],
                   default="URCAP")
    p.add_argument("--ip", default=None, help="IP for Robotiq Gripper (URCAP)")
    p.add_argument("--serial-port", dest="serial_port", default=None,
                   help="Serial port for MODBUS_RTU, e.g. COM4")
    p.add_argument("--prim_path", type=str, default=None,
                   help='Isaac Sim gripper prim path, e.g. "/World/robotiq_2f85"')
    args = p.parse_args()

    main(ip=args.ip,
         serial_port=args.serial_port,
         protocol=args.protocol,
         prim_path=args.prim_path)
