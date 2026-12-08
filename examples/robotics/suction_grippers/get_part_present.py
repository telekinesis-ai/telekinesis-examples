"""
Demonstrates reading whether a suction gripper currently holds an object.

Supports Piab grippers on every protocol (URCAP, MODBUS_RTU), offline, and Isaac Sim.
Also supported for the simulation-only isaacsim.SuctionGripper.

Usage:
    python get_part_present.py [--ip <ROBOT_IP>] [--prim_path <PRIM_PATH>]
    python get_part_present.py --protocol MODBUS_RTU --serial-port COM3

Note:
    With no arguments the gripper runs offline, and get_part_present() reports whether
    the vacuum of a mock gripper in memory is on: False until grasp() is called.
"""

import argparse
from loguru import logger

from telekinesis.synapse.tools.suction_grippers import piab


def main(ip: str | None,
         serial_port: str | None,
         protocol: str,
         prim_path: str | None) -> None:
    """Reads whether a Piab gripper currently holds an object."""

    #===================== Create Gripper ======================================
    gripper = piab.PiabPiCobotElectric()

    try:
        #===================== Connect Gripper =================================
        if ip or serial_port:
            gripper.connect(ip=ip, serial_port=serial_port or "", protocol=protocol)
        elif prim_path:
            gripper.connect(simulation_prim_path=prim_path)

        # ==================== Run Skill ========================================
        logger.success(f"Part present: {gripper.get_part_present()}")
    except (ConnectionError, OSError) as e:
        logger.error(f"Error occurred: {e}")
    finally:
        gripper.disconnect()
        gripper.shutdown()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Piab gripper get part present")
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
