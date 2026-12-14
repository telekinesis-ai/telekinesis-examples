"""
Telekinesis: add your own parallel gripper and attach it to a UR10e.

The gripper is a class of your own with its datasheet values. Its model is your own URDF. While
it is not connected, every command drives a mock gripper in memory, so this script runs with no
hardware and Rerun shows the fingers move.

All poses are [x, y, z, rx, ry, rz] in meters and Euler XYZ degrees; joint angles are in
degrees.

Run:
    python add_custom_parallel_gripper.py
"""

from pathlib import Path

import rerun as rr

from telekinesis.synapse.robots.manipulators import universal_robots
from telekinesis.synapse.tools.parallel_grippers import abstract_gripper


class MyParallelGripper(abstract_gripper.AbstractParallelGripper):
    """Your gripper: its datasheet values. Every command comes from the base class."""

    # Replace the three values with your gripper's.
    _physical_max_opening_width_mm = 60.0  # The stroke: the jaw width fully open.
    _max_speed_mm_s = 100.0  # The opening speed at 100 %.
    _max_force_n = 40.0  # The grip force at 100 %.


def main():
    """Add a parallel gripper, attach it to a robot and move it."""

    # One Rerun recording for the robot and the gripper, so they share one view.
    rr.init(application_id="add_your_parallel_gripper", spawn=True)
    recording = rr.get_global_data_recording()

    # =========================== Create Gripper =================================
    gripper = MyParallelGripper()
    # Replace with the path of your gripper's URDF from step 1, and pass True if its finger joint
    # is fully open at its upper limit. The sample URDF is fully open at its lower limit.
    gripper.set_urdf(Path("my_gripper/my_gripper.urdf"), opens_at_upper_limit=False)

    robot = universal_robots.UniversalRobotsUR10E(name="ur10e")

    try:
        # =========================== Connect Robot ==================================
        # No connect: the robot stays virtual.
        robot.set_joint_positions(joint_positions=[0, -90, -90, -90, 90, 0])  # home

        # =========================== Attach Gripper =================================
        # Draws the gripper on the robot and adds the "tool_base" TCP at its mounting face.
        robot.attach_tool(tool=gripper)

        # =========================== Add TCP ========================================
        # The point between the fingers where a part sits, from the mounting face: here 0.05 m
        # palm + half the 0.04 m finger. Replace with the distance from the mounting face to the
        # point between the fingers of your URDF.
        robot.add_tcp(name="gripper_tcp", transform=[0, 0, 0.07, 0, 0, 0], set_active=True)

        # =========================== Visualize ======================================
        robot.visualize_rerun(recording_stream=recording)

        # =========================== Move Gripper ===================================
        gripper.set_unit("speed", "percent")
        gripper.set_speed(80)
        gripper.close()
        gripper.open()

    finally:
        gripper.shutdown()
        robot.shutdown()


if __name__ == "__main__":
    main()
