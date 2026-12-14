"""
Telekinesis: add your own parallel gripper from its dimensions and attach it to a UR10e.

The gripper is a class of your own with its datasheet values. It has no URDF, so Synapse writes
one from the sizes of its palm and fingers: three boxes. While it is not connected, every command
drives a mock gripper in memory, so this script runs with no hardware and Rerun shows the fingers
move.

All poses are [x, y, z, rx, ry, rz] in meters and Euler XYZ degrees; joint angles are in
degrees.

Run:
    python add_custom_parallel_gripper_from_dimensions.py
"""

from pathlib import Path

import rerun as rr
from loguru import logger

from telekinesis.synapse.robots.manipulators import universal_robots
from telekinesis.synapse.tools.parallel_grippers import abstract_gripper


class MyParallelGripper(abstract_gripper.AbstractParallelGripper):
    """Your gripper: its datasheet values. Every command comes from the base class."""

    # Replace the three values with your gripper's.
    _physical_max_opening_width_mm = 60.0  # The stroke: the jaw width fully open.
    _max_speed_mm_s = 100.0  # The opening speed at 100 %.
    _max_force_n = 40.0  # The grip force at 100 %.


def main():
    """Build a gripper URDF from dimensions, attach the gripper to a robot and move it."""

    # One Rerun recording for the robot and the gripper, so they share one view.
    rr.init(application_id="add_your_parallel_gripper_from_dimensions", spawn=True)
    recording = rr.get_global_data_recording()

    # =========================== Create Gripper =================================
    gripper = MyParallelGripper()

    # =========================== Build URDF =====================================
    # Replace the sizes with your gripper's, in meters, along the tool base x, y and z axes.
    # Z points out of the flange. The palm sits on the flange; the fingers stand on the palm.
    # The fingers open along opening_axis, up to _physical_max_opening_width_mm.
    urdf_path, urdf_text = gripper.build_urdf_from_dimensions(
        palm_size_m=(0.08, 0.04, 0.05),
        finger_size_m=(0.01, 0.02, 0.04),
        opening_axis="x",
        directory=Path("my_box_gripper"),
    )
    logger.info(f"Wrote {urdf_path}:\n{urdf_text}")

    # The finger joint of the written URDF is fully open at its upper limit.
    gripper.set_urdf(urdf_path, opens_at_upper_limit=True)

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
        # palm + half the 0.04 m finger. Replace with your palm height + half your finger height.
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
