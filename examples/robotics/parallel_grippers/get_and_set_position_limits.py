"""
Reads a Schunk gripper's software position limits and mechanical range, and optionally
widens the limits to the whole mechanical travel.

Supports Schunk grippers on real hardware (MODBUS_RTU) only. Not supported
offline or in Isaac Sim: the limits are settings stored in the gripper itself.

Usage:
    python get_and_set_position_limits.py [--serial-port COM4]
    python get_and_set_position_limits.py --serial-port COM4 --widen

Note:
    The software limits are where the gripper lets the fingers go: min_pos closed,
    max_pos fully open. They can be narrower than the mechanical range, so close() and
    open() may stop short of it. --widen writes the mechanical range as the new limits.

Warning:
    --widen changes settings stored in the gripper, and wider limits let the fingers
    travel further: make sure nothing in their reach can collide.
"""

import argparse

from loguru import logger

from telekinesis.synapse.tools.parallel_grippers import schunk


def main(serial_port: str | None, widen: bool) -> None:
    """Read the position limits and mechanical range, and widen the limits if asked."""

    if not serial_port:
        logger.warning("The position limits are stored in the gripper and read over "
                       "MODBUS_RTU: pass --serial-port to run this example.")
        return

    #===================== Create Gripper ======================================
    gripper = schunk.SchunkEGU50()

    try:
        #===================== Connect Gripper =================================
        gripper.connect(serial_port=serial_port, protocol="MODBUS_RTU")

        # ==================== Run Skill ========================================
        min_pos, max_pos = gripper.get_position_limits_mm()
        lowest, highest = gripper.get_physical_range_mm()
        logger.success(f"Software position limits: {min_pos:.2f} to {max_pos:.2f} mm")
        logger.success(f"Mechanical range: {lowest:.2f} to {highest:.2f} mm")

        if widen:
            gripper.set_position_limits_mm(lowest, highest)
            min_pos, max_pos = gripper.get_position_limits_mm()
            logger.success(f"Position limits widened to {min_pos:.2f} to {max_pos:.2f} mm")
    except (ConnectionError, OSError) as e:
        logger.error(f"Error occurred: {e}")
    finally:
        gripper.disconnect()
        gripper.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Schunk gripper position limits")
    parser.add_argument("--serial-port", dest="serial_port", default=None,
                        help="Serial port of the USB-to-RS-485 converter, e.g. COM4")
    parser.add_argument("--widen", action="store_true",
                        help="Write the mechanical range as the new software limits")
    args = parser.parse_args()

    main(serial_port=args.serial_port, widen=args.widen)
