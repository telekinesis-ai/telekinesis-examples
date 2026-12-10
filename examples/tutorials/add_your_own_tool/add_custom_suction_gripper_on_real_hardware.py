"""
Telekinesis: add your own suction gripper and drive it on real hardware.

Three pieces connect Synapse to your gripper:

1. MySuctionGripperDriver: talks to your gripper. Fill in its methods with your gripper's commands.
2. MySuctionGripperCommunicationInterface: translates Synapse's calls into your driver's calls.
3. MySuctionGripper: how to connect to your gripper and disconnect from it.

The script stops at connect() until you fill in MySuctionGripperDriver.

Run:
    python add_custom_suction_gripper_on_real_hardware.py
"""

from telekinesis.synapse.tools.suction_grippers import abstract_gripper
from telekinesis.synapse.tools.suction_grippers.communication_interfaces import (
    abstract_communication_interface,
)

# Replace with your gripper's address.
GRIPPER_IP = "192.168.1.30"
GRIPPER_PORT = 502


class MySuctionGripperDriver:
    """Talks to your gripper. Replace each method body with your gripper's command."""

    def __init__(self, ip: str, port: int) -> None:
        """Open the connection to your gripper."""
        raise NotImplementedError("Open the connection to your gripper here.")

    def vacuum_on(self) -> None:
        """Switch the vacuum on, to grip a part."""
        raise NotImplementedError("Send your gripper's vacuum-on command here.")

    def vacuum_off(self) -> None:
        """Switch the vacuum off, to let go of the part."""
        raise NotImplementedError("Send your gripper's vacuum-off command here.")

    def is_holding_part(self) -> bool:
        """Return whether the gripper holds a part, e.g. from its vacuum switch."""
        raise NotImplementedError("Read your gripper's part detection here.")

    def set_vacuum_setpoint_kpa(self, vacuum_level_kpa: int) -> None:
        """Set the vacuum level the gripper regulates to, in kPa."""
        raise NotImplementedError("Send your gripper's vacuum setpoint here.")

    def is_connected(self) -> bool:
        """Return whether the gripper answers."""
        raise NotImplementedError("Check your gripper's connection here.")

    def close_connection(self) -> None:
        """Close the connection to your gripper."""
        raise NotImplementedError("Close the connection to your gripper here.")


class MySuctionGripperCommunicationInterface(
    abstract_communication_interface.AbstractSuctionGripperCommunicationInterface
):
    """Translates Synapse's suction gripper calls into MySuctionGripperDriver calls.

    Vacuum levels arrive in kPa, already checked: 0 to 100.
    """

    def __init__(self, driver: MySuctionGripperDriver) -> None:
        self._driver = driver

    def grasp(self) -> None:
        self._driver.vacuum_on()

    def release(self) -> None:
        self._driver.vacuum_off()

    def get_part_present(self) -> bool:
        return self._driver.is_holding_part()

    def set_vacuum_level_kpa(self, vacuum_level_kpa: int) -> None:
        self._driver.set_vacuum_setpoint_kpa(vacuum_level_kpa)

    def is_connected(self) -> bool:
        return self._driver.is_connected()

    def disconnect(self) -> None:
        self._driver.close_connection()


class MySuctionGripper(abstract_gripper.AbstractSuctionGripper):
    """Your gripper: how to connect to it. Every command comes from the base class."""

    def _connect_real(self, ip: str, port: int) -> None:  # pyright: ignore[reportIncompatibleMethodOverride]
        """Open the driver and hand it to Synapse. connect(ip=..., port=...) calls this."""
        driver = MySuctionGripperDriver(ip, port)
        self._gripper_interface = MySuctionGripperCommunicationInterface(driver)
        self.ip = ip
        self.port = port
        self.protocol = "MY_PROTOCOL"
        # Send the vacuum level set before connect().
        self._apply_gripper_settings(self._gripper_interface)

    def _disconnect_real(self) -> None:
        """Close the driver. disconnect() calls this."""
        self._gripper_interface.disconnect()
        self.ip = None
        self.port = None


def main():
    """Connect to your gripper, grip and release."""

    gripper = MySuctionGripper()

    try:
        # =========================== Connect Gripper ================================
        gripper.connect(ip=GRIPPER_IP, port=GRIPPER_PORT)

        # =========================== Grip ===========================================
        # 0 to 100, in "percentage" (the default) or "kPa": the two scales are the same.
        gripper.set_vacuum_level(60)
        gripper.grasp()
        print(f"Part held: {gripper.get_part_present()}")
        gripper.release()
    finally:
        gripper.disconnect()
        gripper.shutdown()


if __name__ == "__main__":
    main()
