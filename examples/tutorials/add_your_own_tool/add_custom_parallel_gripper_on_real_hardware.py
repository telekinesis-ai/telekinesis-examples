"""
Telekinesis: add your own parallel gripper and drive it on real hardware.

Three pieces connect Synapse to your gripper:

1. MyGripperDriver: talks to your gripper. Fill in its methods with your gripper's commands.
2. MyGripperCommunicationInterface: translates Synapse's calls into your driver's calls.
3. MyParallelGripper: your gripper's datasheet values, and how to connect and disconnect.

The script stops at connect() until you fill in MyGripperDriver.

Run:
    python add_custom_parallel_gripper_on_real_hardware.py
"""

from telekinesis.synapse.tools.parallel_grippers import abstract_gripper
from telekinesis.synapse.tools.parallel_grippers.communication_interfaces import (
    abstract_communication_interface,
)

# Replace with your gripper's address.
GRIPPER_IP = "192.168.1.20"
GRIPPER_PORT = 502

# Full scale of each speed and force unit Synapse may send.
_UNIT_FULL_SCALE = {"percent": 100.0, "normalized": 1.0, "device": 255.0}


class MyGripperDriver:
    """Talks to your gripper. Replace each method body with your gripper's command."""

    def __init__(self, ip: str, port: int) -> None:
        """Open the connection to your gripper."""
        raise NotImplementedError("Open the connection to your gripper here.")

    def move_to(self, width_mm: float, speed_fraction: float, force_fraction: float) -> None:
        """Start moving the fingers to width_mm. Speed and force are 0.0 to 1.0 of full scale."""
        raise NotImplementedError("Send your gripper's move command here.")

    def is_moving(self) -> bool:
        """Return whether the fingers are still moving."""
        raise NotImplementedError("Read whether your gripper is moving here.")

    def is_holding_part(self) -> bool:
        """Return whether the fingers stopped on a part."""
        raise NotImplementedError("Read your gripper's part detection here.")

    def read_width_mm(self) -> float:
        """Return the current jaw width in millimetres."""
        raise NotImplementedError("Read your gripper's jaw width here.")

    def is_connected(self) -> bool:
        """Return whether the gripper answers."""
        raise NotImplementedError("Check your gripper's connection here.")

    def close_connection(self) -> None:
        """Close the connection to your gripper."""
        raise NotImplementedError("Close the connection to your gripper here.")


class MyGripperCommunicationInterface(
    abstract_communication_interface.AbstractParallelGripperCommunicationInterface
):
    """Translates Synapse's gripper calls into MyGripperDriver calls.

    Positions are in millimetres. Speed and force arrive in the unit chosen with
    set_unit() and are stored as a fraction of full scale; -1.0 means "use the preset".
    """

    def __init__(self, driver: MyGripperDriver, max_opening_width_mm: float) -> None:
        self._driver = driver
        self._max_opening_width_mm = max_opening_width_mm
        self._units = {"speed": "percent", "force": "percent"}
        self._speed_fraction = 1.0
        self._force_fraction = 1.0

    def move(self, position, speed=-1.0, force=-1.0, move_mode=1) -> int:
        speed_fraction = self._speed_fraction if speed == -1.0 else self._to_fraction("speed", speed)
        force_fraction = self._force_fraction if force == -1.0 else self._to_fraction("force", force)
        self._driver.move_to(position, speed_fraction, force_fraction)

        if move_mode == abstract_communication_interface.MoveMode.START_MOVE:
            return abstract_communication_interface.ObjectStatus.MOVING
        while self._driver.is_moving():
            pass
        return self.read_object_status()

    def read_object_status(self) -> int:
        if self._driver.is_moving():
            return abstract_communication_interface.ObjectStatus.MOVING
        if self._driver.is_holding_part():
            return abstract_communication_interface.ObjectStatus.STOPPED_OUTER_OBJECT
        return abstract_communication_interface.ObjectStatus.AT_DEST

    def open(self, speed=-1.0, force=-1.0, move_mode=1) -> int:
        return self.move(self._max_opening_width_mm, speed, force, move_mode)

    def close(self, speed=-1.0, force=-1.0, move_mode=1) -> int:
        return self.move(0.0, speed, force, move_mode)

    def get_current_position(self) -> float:
        return self._driver.read_width_mm()

    def set_unit(self, parameter: str, unit: str) -> None:
        if parameter == "position" and unit == "mm":
            return
        if parameter in self._units and unit in _UNIT_FULL_SCALE:
            self._units[parameter] = unit
            return
        raise ValueError(f"This gripper does not support the {parameter} unit {unit!r}.")

    def set_position_range_mm(self, position_range_mm: float) -> None:
        self._max_opening_width_mm = position_range_mm

    def set_speed(self, speed: float) -> float:
        if speed != -1.0:
            self._speed_fraction = self._to_fraction("speed", speed)
        return self._speed_fraction * _UNIT_FULL_SCALE[self._units["speed"]]

    def set_force(self, force: float) -> float:
        if force != -1.0:
            self._force_fraction = self._to_fraction("force", force)
        return self._force_fraction * _UNIT_FULL_SCALE[self._units["force"]]

    def is_connected(self) -> bool:
        return self._driver.is_connected()

    def disconnect(self) -> None:
        self._driver.close_connection()

    def _to_fraction(self, parameter: str, amount: float) -> float:
        """Convert a speed or force in its current unit to a fraction of full scale."""
        return amount / _UNIT_FULL_SCALE[self._units[parameter]]


class MyParallelGripper(abstract_gripper.AbstractParallelGripper):
    """Your gripper: its datasheet values, and how to connect to it."""

    # Replace the three values with your gripper's.
    _physical_max_opening_width_mm = 60.0  # The stroke: the jaw width fully open.
    _max_speed_mm_s = 100.0  # The opening speed at 100 %.
    _max_force_n = 40.0  # The grip force at 100 %.

    def _connect_real(self, ip: str, port: int) -> None:  # pyright: ignore[reportIncompatibleMethodOverride]
        """Open the driver and hand it to Synapse. connect(ip=..., port=...) calls this."""
        driver = MyGripperDriver(ip, port)
        self._gripper_interface = MyGripperCommunicationInterface(
            driver, self._physical_max_opening_width_mm
        )
        self.ip = ip
        self.port = port
        self.protocol = "MY_PROTOCOL"
        # Apply units and speed/force set before connect(), then read the jaw width.
        self._apply_gripper_settings(self._gripper_interface)
        self._update_model_configuration()

    def _disconnect_real(self) -> None:
        """Close the driver. disconnect() calls this."""
        self._gripper_interface.disconnect()
        self.ip = None
        self.port = None


def main():
    """Connect to your gripper, close and open it."""

    gripper = MyParallelGripper()

    try:
        # =========================== Connect Gripper ================================
        gripper.connect(ip=GRIPPER_IP, port=GRIPPER_PORT)

        # =========================== Move Gripper ===================================
        gripper.set_unit("speed", "percent")
        gripper.set_speed(50)
        gripper.close()
        print(f"Part held: {gripper.get_part_present()}")
        gripper.open()
    finally:
        gripper.disconnect()
        gripper.shutdown()


if __name__ == "__main__":
    main()
