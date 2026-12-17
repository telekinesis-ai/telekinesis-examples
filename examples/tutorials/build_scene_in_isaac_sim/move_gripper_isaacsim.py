"""
Checks in Isaac Sim that Synapse can connect to the gripper you added and move it: an
OnRobot RG2 closes and opens.

Isaac Sim must be running with the Telekinesis Isaac Sim extension and your scene open.

Run:
    python move_gripper_isaacsim.py
"""

from loguru import logger

from telekinesis.synapse.tools.parallel_grippers import onrobot


def main():
    """Close and open the gripper in Isaac Sim."""

    gripper = onrobot.OnRobotRG2()

    try:
        # =========================== Connect Gripper ================================
        # Replace with your gripper's prim path in the Stage tree.
        gripper.connect(simulation_prim_path="/World/vention_table/robot_mount/UR10e_assembly/RG2")

        # =========================== Move Gripper ===================================
        gripper.close()
        logger.success(f"Opening width after closing: {gripper.get_current_position():.1f} mm")
        gripper.open()
        logger.success(f"Opening width after opening: {gripper.get_current_position():.1f} mm")
    finally:
        gripper.disconnect()
        gripper.shutdown()


if __name__ == "__main__":
    main()
