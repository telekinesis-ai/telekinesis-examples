"""
Demonstrates reading the decoded process data of a suction gripper pump.

Supports Piab grippers on the MODBUS_RTU protocol only. Not supported offline, on
URCAP, in Isaac Sim, or for the simulation-only isaacsim.SuctionGripper: the URCap
reports a status string instead of the pump's process data, and the simulation and
the mock gripper model no pump.

Usage:
    python get_process_data.py [--serial-port COM3]

Note:
    Without --serial-port there is no pump to read, so the example says so and exits.
"""

import argparse
from loguru import logger

from telekinesis.synapse.tools.suction_grippers import piab


def main(serial_port: str | None) -> None:
    """Reads the decoded process data of a Piab gripper pump."""

    if not serial_port:
        logger.warning("get_process_data() reads the pump over MODBUS_RTU: "
                       "pass --serial-port to run this example.")
        return

    #===================== Create Gripper ======================================
    gripper = piab.PiabPiCobotElectric()

    try:
        #===================== Connect Gripper =================================
        gripper.connect(serial_port=serial_port, protocol="MODBUS_RTU")

        # ==================== Run Skill ========================================
        data = gripper.get_process_data()
        logger.success(f"Vacuum pressure: {data.vacuum_pressure_kpa} kPa")
        logger.success(f"Part present: {data.part_present}, "
                       f"part secured: {data.part_secured}")
        logger.success(f"Energy saving: {data.energy_saving}, "
                       f"atmospheric pressure: {data.atmospheric_pressure}, "
                       f"automated function complete: {data.automated_function_complete}")
        logger.success(f"Motor stall: {data.motor_stall}, "
                       f"membrane service warning: {data.membrane_service_warning}, "
                       f"hours to membrane service: {data.hours_to_membrane_service}")
        logger.success(f"PCB temperature: {data.pcb_temperature_c} °C")
    except (ConnectionError, OSError) as e:
        logger.error(f"Error occurred: {e}")
    finally:
        gripper.disconnect()
        gripper.shutdown()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Piab gripper get process data")
    p.add_argument("--serial-port", dest="serial_port", default=None,
                   help="Serial port for MODBUS_RTU, e.g. COM3")
    args = p.parse_args()

    main(serial_port=args.serial_port)
