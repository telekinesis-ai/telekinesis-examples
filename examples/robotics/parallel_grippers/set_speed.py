"""
Demonstrates setting the default speed of a parallel gripper.

Supports only Robotiq grippers, offline, and Isaac Sim.

Usage:
    python set_speed.py [--ip <GRIPPER_IP>] [--prim_path <PRIM_PATH>]
    python set_speed.py --protocol MODBUS_RTU --serial-port COM4

Note:
    The speed belongs to the gripper, not to one connection: a speed set before
    connect() is the one the device uses after it, and it is kept across a disconnect
    and reconnect.

    In Isaac Sim the speed scales the asset's driver speed limit.

    Without --ip, --serial-port or --prim_path the gripper runs offline: a mock gripper
    in memory moves the fingers at the model's datasheet speed, scaled by this setting.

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
    """Sets the default speed of a Robotiq gripper to 50%."""

    #===================== Create Gripper ======================================
    gripper = robotiq.Robotiq2F85()

    try:
        #===================== Connect Gripper =================================
        if ip or serial_port:
            gripper.connect(ip=ip, serial_port=serial_port or "", protocol=protocol)
        elif prim_path:
            gripper.connect(simulation_prim_path=prim_path)

        # ==================== Run Skill ====================================
        actual = gripper.set_speed(speed=50.0)
        logger.success(f"Default speed set; effective: {actual}")
    except (ConnectionError, OSError) as e:
        logger.error(f"Error occurred: {e}")
    finally:
        gripper.disconnect()
        gripper.shutdown()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Robotiq gripper set speed")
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
