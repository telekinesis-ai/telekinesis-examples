"""
Demonstrates setting the vacuum level of a suction gripper.

Supports Piab grippers, offline, and Isaac Sim. Also supported for the simulation-only
isaacsim.SuctionGripper, which takes the same vacuum_level/unit arguments but only
stores the value for later readback - the simulation does not model vacuum level, so
the grip is unaffected.

Usage:
    python set_vacuum_level.py [--ip <ROBOT_IP>] [--prim_path <PRIM_PATH>]
    python set_vacuum_level.py --protocol MODBUS_RTU --serial-port COM3

Note:
    The vacuum level belongs to the gripper, not to one backend: a level set before
    connect(), or offline on the mock gripper, is pushed to the backend on connect().
"""

import argparse
from loguru import logger

from telekinesis.synapse.tools.suction_grippers import piab


def main(ip: str | None,
         serial_port: str | None,
         protocol: str,
         prim_path: str | None) -> None:
    """Sets the vacuum level of a Piab gripper to 60%."""

    #===================== Create Gripper ======================================
    gripper = piab.PiabPiCobotElectric()

    try:
        #===================== Connect Gripper =================================
        if ip or serial_port:
            gripper.connect(ip=ip, serial_port=serial_port or "", protocol=protocol)
        elif prim_path:
            gripper.connect(simulation_prim_path=prim_path)

        # ==================== Run Skill ========================================
        gripper.set_vacuum_level(vacuum_level=60, unit="percentage")
        logger.success(f"Vacuum level set; effective: "
                       f"{gripper.get_vacuum_level(unit='percentage')}%")
    except (ConnectionError, OSError) as e:
        logger.error(f"Error occurred: {e}")
    finally:
        gripper.disconnect()
        gripper.shutdown()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Piab gripper set vacuum level")
    p.add_argument("--protocol",
                   choices=["URCAP", "MODBUS_RTU"],
                   default="URCAP")
    p.add_argument("--ip", default=None, help="IP for Robot Controller")
    p.add_argument("--serial-port", dest="serial_port", default=None,
                   help="Serial port for MODBUS_RTU, e.g. COM3")
    p.add_argument("--prim_path", type=str, default=None,
                   help='Isaac Sim gripper prim path, e.g. "/World/piab_picobot"')
    args = p.parse_args()

    main(ip=args.ip,
         serial_port=args.serial_port,
         protocol=args.protocol,
         prim_path=args.prim_path)
