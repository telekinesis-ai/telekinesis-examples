"""
Logs whether a suction gripper is connected, before and after connecting.

Supports Piab grippers, offline, and Isaac Sim. Real hardware and Isaac Sim report True
once connected. Offline reports False, even though commands still work: they act on a
mock gripper in memory, not a device.

Usage:
    python is_connected.py [--ip <ROBOT_IP>] [--prim_path <PRIM_PATH>]
    python is_connected.py --protocol MODBUS_RTU --serial-port COM3

Note:
    Unlike the robot's is_connected(), a gripper's is_connected is a property, and it
    counts Isaac Sim as connected.
"""

import argparse

from loguru import logger

from telekinesis.synapse.tools.suction_grippers import piab


def main(ip: str | None,
         serial_port: str | None,
         protocol: str,
         prim_path: str | None) -> None:
    """Log is_connected before and after connecting."""

    #===================== Create Gripper ======================================
    gripper = piab.PiabPiCobotElectric()
    logger.info(f"is_connected before connect(): {gripper.is_connected}")

    try:
        #===================== Connect Gripper =================================
        if ip or serial_port:
            gripper.connect(ip=ip, serial_port=serial_port or "", protocol=protocol)
        elif prim_path:
            gripper.connect(simulation_prim_path=prim_path)

        # ==================== Run Skill ========================================
        logger.success(f"is_connected after connect(): {gripper.is_connected}")
    except (ConnectionError, OSError, RuntimeError) as e:
        logger.error(f"Connection failed: {e}")
    finally:
        gripper.shutdown()
    logger.info(f"is_connected after shutdown(): {gripper.is_connected}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Check suction gripper connection status")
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
