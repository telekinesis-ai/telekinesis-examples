"""
Telekinesis: drive your own parallel gripper on a UR10e in Isaac Sim.

The gripper is a class of your own with its datasheet values. Its model is your own URDF or USD,
which Add Tool already loaded into the scene and mounted on the robot's flange. The script connects to
the robot and the gripper and drives them.

Run:
    python add_custom_parallel_gripper_in_isaacsim.py
"""

from pathlib import Path

from telekinesis.synapse.robots.manipulators import universal_robots
from telekinesis.synapse.tools.parallel_grippers import abstract_gripper


class MyParallelGripper(abstract_gripper.AbstractParallelGripper):
    """Your gripper: its datasheet values. Every command comes from the base class."""

    # Replace the three values with your gripper's.
    _physical_max_opening_width_mm = 60.0  # The stroke: the jaw width fully open.
    _max_speed_mm_s = 100.0  # The opening speed at 100 %.
    _max_force_n = 40.0  # The grip force at 100 %.
    # Replace with True if the finger joint is fully open at its upper limit. The sample's is
    # fully open at its lower limit.
    _driver_joint_opens_at_upper_limit = False


def main():
    """Connect to a robot and your parallel gripper in Isaac Sim and move them."""

    # =========================== Create Gripper =================================
    gripper = MyParallelGripper()
    # Replace with the path of your gripper's URDF from step 2. With a USD, delete this line.
    gripper.set_urdf(Path("my_gripper/my_gripper.urdf"))

    robot = universal_robots.UniversalRobotsUR10E(name="ur10e")

    try:
        # =========================== Connect ========================================
        # Replace with the prim paths of the robot and of your gripper in the Stage tree.
        robot.connect(simulation_prim_path="/World/vention_table/robot_mount/UR10e_assembly/UR10e")
        gripper.connect(
            simulation_prim_path="/World/vention_table/robot_mount/UR10e_assembly/my_gripper"
        )

        # =========================== Move Robot =====================================
        robot.set_joint_positions(joint_positions=[0, -90, -90, -90, 90, 0])  # home

        # =========================== Move Gripper ===================================
        gripper.set_unit("speed", "percent")
        gripper.set_speed(80)
        gripper.close()
        gripper.open()
    finally:
        robot.disconnect()
        gripper.disconnect()
        gripper.shutdown()
        robot.shutdown()


if __name__ == "__main__":
    main()
