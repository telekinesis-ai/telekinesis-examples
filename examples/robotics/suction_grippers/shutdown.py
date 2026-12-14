"""
Release a suction gripper with a single shutdown() call.

Supports Piab grippers, offline, and Isaac Sim.

Usage:
    python shutdown.py [--ip <ROBOT_IP>] [--prim_path <PRIM_PATH>]
    python shutdown.py --protocol MODBUS_RTU --serial-port COM3

Note:
    shutdown() disconnects whichever backend is connected and does nothing otherwise,
    so it raises no error offline, after a connection that failed, or when called twice.
"""

import argparse

from loguru import logger

from telekinesis.synapse.tools.suction_grippers import piab


def main(ip: str | None,
         serial_port: str | None,
         protocol: str,
         prim_path: str | None) -> None:
    """Connect the gripper, then release it with a single shutdown() call."""

    #===================== Create Gripper ======================================
    gripper = piab.PiabPiCobotElectric()

    #===================== Connect Gripper =====================================
    if ip or serial_port:
        gripper.connect(ip=ip, serial_port=serial_port or "", protocol=protocol)
    elif prim_path:
        gripper.connect(simulation_prim_path=prim_path)
    logger.info(f"Connected: {gripper.is_connected}")

    # ==================== Run Skill ============================================
    # Disconnects from whichever backend is active, so no disconnect() call is needed
    gripper.shutdown()
    logger.success(f"Gripper shut down. Connected: {gripper.is_connected}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Release the suction gripper with shutdown()")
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
