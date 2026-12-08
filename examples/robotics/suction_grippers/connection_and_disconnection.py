"""
Demonstrates connecting and disconnecting a suction gripper.

Supports Piab grippers, and Isaac Sim via `simulation_prim_path`. Also supported for
the simulation-only isaacsim.SuctionGripper, which only accepts `simulation_prim_path` -
it has no hardware transport.

Usage:
    python connection_and_disconnection.py (--ip <ROBOT_IP> | --serial-port COM3 | --prim_path <PRIM_PATH>)
    python connection_and_disconnection.py --protocol MODBUS_RTU --serial-port COM3

Note:
    There is nothing to connect offline, so this example needs --ip, --serial-port or
    --prim_path.
"""

import argparse
from loguru import logger

from telekinesis.synapse.tools.suction_grippers import piab


def main(ip: str | None,
         serial_port: str | None,
         protocol: str,
         prim_path: str | None) -> None:
    """Connects a Piab gripper over real hardware or Isaac Sim, then disconnects."""

    #===================== Create Gripper ======================================
    gripper = piab.PiabPiCobotElectric()

    try:
        # ==================== Run Skill ========================================
        if ip or serial_port:
            gripper.connect(ip=ip, serial_port=serial_port or "", protocol=protocol)
            logger.success(f"Connected to the gripper at {ip or serial_port}.")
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
    p = argparse.ArgumentParser(description="Piab gripper connect/disconnect")
    p.add_argument("--protocol",
                   choices=["URCAP", "MODBUS_RTU"],
                   default="URCAP")
    connection_group = p.add_mutually_exclusive_group(required=True)
    connection_group.add_argument("--ip", default=None, help="IP for Robot Controller")
    connection_group.add_argument("--serial-port", dest="serial_port", default=None,
                                  help="Serial port for MODBUS_RTU, e.g. COM3")
    connection_group.add_argument("--prim_path", type=str, default=None,
                                  help='Isaac Sim gripper prim path, e.g. "/World/piab_picobot"')
    args = p.parse_args()

    main(ip=args.ip,
         serial_port=args.serial_port,
         protocol=args.protocol,
         prim_path=args.prim_path)
