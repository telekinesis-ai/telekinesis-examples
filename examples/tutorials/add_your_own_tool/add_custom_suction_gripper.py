"""
Telekinesis: add your own suction gripper and attach it to a UR10e.

The gripper is a class of your own. Its model is one rigid mesh. While it is not connected, every
command drives a mock gripper in memory, so this script runs with no hardware and Rerun shows the
gripper on the robot.

All poses are [x, y, z, rx, ry, rz] in meters and Euler XYZ degrees; joint angles are in
degrees.

Run:
    python add_custom_suction_gripper.py
"""

from pathlib import Path

import rerun as rr

from telekinesis.synapse.robots.manipulators import universal_robots
from telekinesis.synapse.tools.suction_grippers import abstract_gripper


class MySuctionGripper(abstract_gripper.AbstractSuctionGripper):
    """Your gripper. Every command comes from the base class."""


def main():
    """Add a suction gripper, attach it to a robot and grip."""

    # One Rerun recording for the robot and the gripper, so they share one view.
    rr.init(application_id="add_your_suction_gripper", spawn=True)
    recording = rr.get_global_data_recording()

    # =========================== Create Gripper =================================
    gripper = MySuctionGripper()
    # Replace with the path of your gripper's mesh from step 1: .stl, .obj, .glb or .gltf.
    # One rigid mesh is enough: a suction gripper has no moving parts.
    # The mesh's origin must be at the mounting face, with Z pointing out of the flange.
    gripper.set_mesh(Path("my_suction_gripper/my_suction_gripper.glb"))

    robot = universal_robots.UniversalRobotsUR10E(name="ur10e")

    try:
        # =========================== Connect Robot ==================================
        # No connect: the robot stays virtual.
        robot.set_joint_positions(joint_positions=[0, -90, -90, -90, 90, 0])  # home

        # =========================== Attach Gripper =================================
        # Draws the gripper on the robot and adds the "tool_base" TCP at its mounting face.
        robot.attach_tool(tool=gripper)

        # =========================== Add TCP ========================================
        # The tip of the suction cup, where a part is picked, from the mounting face. Replace
        # 0.12 with your cup tip's distance from the mounting face, in meters.
        robot.add_tcp(name="suction_cup", transform=[0, 0, 0.12, 0, 0, 0], set_active=True)

        # =========================== Visualize ======================================
        robot.visualize_rerun(recording_stream=recording)

        # =========================== Grip ===========================================
        # 0 to 100, in "percentage" (the default) or "kPa": the two scales are the same.
        gripper.set_vacuum_level(60)
        gripper.grasp()
        print("After grasp(), part present:", gripper.get_part_present())
        gripper.release()
        print("After release(), part present:", gripper.get_part_present())

    finally:
        gripper.shutdown()
        robot.shutdown()


if __name__ == "__main__":
    main()
