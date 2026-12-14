"""
Telekinesis pick-and-place on a real robot: a UR10e with an OnRobot RG2 picks three workpieces
and places them in a row.

A TF TransformTree holds a frame for each pick and place pose, in the robot base frame. The
robot reads every target from the tree, and the tree is drawn in Rerun so you can check the
targets before the robot moves.

All poses are [x, y, z, rx, ry, rz] in meters and Euler XYZ degrees; joint angles are in
degrees. The poses must be taught with the same TCP as the one added below.

Run:
    python pick_and_place_real.py
"""

import rerun as rr

from telekinesis.synapse.robots.manipulators import universal_robots
from telekinesis.synapse.tools.parallel_grippers import onrobot
from telekinesis.tf import tftree


def main():
    """Pick each workpiece at its pick pose and place it at the matching place pose."""

    # One Rerun recording for the TF frames and the robot, so they share one view.
    rr.init(application_id="pick_and_place", spawn=True)
    recording = rr.get_global_data_recording()

    # ===================== Initialize and Visualize TF Tree =====================
    # The robot base is at the world origin:
    #   world -> robot_base -> pick_i / place_i
    tree = tftree.TransformTree(root_name="world")
    tree.add(source_name="world", target_name="robot_base", transform=[0, 0, 0, 0, 0, 0], rot_type="deg")

    # Pick and place poses of the gripper TCP, in the robot base frame.
    # Taught in Isaac Sim and validated on the robot. Replace with your poses if they differ.
    tree.add(source_name="robot_base", target_name="pick_1", transform=[0.76, -0.270, 0, -180, 0, -90], rot_type="deg")
    tree.add(source_name="robot_base", target_name="pick_2", transform=[0.76, -0.18, 0, -180, 0, -90], rot_type="deg")
    tree.add(source_name="robot_base", target_name="pick_3", transform=[0.76, -0.090, 0, -180, 0, -90], rot_type="deg")
    tree.add(source_name="robot_base", target_name="place_1", transform=[0.25, 0.4, 0, 180, 0, 0], rot_type="deg")
    tree.add(source_name="robot_base", target_name="place_2", transform=[0.34, 0.4, 0, 180, 0, 0], rot_type="deg")
    tree.add(source_name="robot_base", target_name="place_3", transform=[0.42, 0.4, 0, 180, 0, 0], rot_type="deg")

    # Draw every frame as small axes in Rerun, to check the targets before the robot moves.
    tree.visualize_rerun(axis_len=0.05, recording_stream=recording)

    robot = universal_robots.UniversalRobotsUR10E(name="ur10e")
    gripper = onrobot.OnRobotRG2()

    try:
        # =========================== Connect Robot ==================================
        robot.connect(ip="192.168.1.100")  # Replace with your UR controller IP.
        robot.visualize_rerun(
            recording_stream=recording,
            transform_in_world=tree.lookup_transform(source_name="world", target_name="robot_base", rot_type="deg"),
        )

        # =========================== Connect Gripper ================================
        gripper.connect(ip="192.168.1.1")  # Replace with your OnRobot Compute Box IP.
        # The gripper sits 17.5 mm out from the robot flange.
        robot.attach_tool(tool=gripper, transform=[0.0, 0.0, 0.0175, 0, 0, 0])

        # =========================== Add TCP ========================================
        # The point between the fingertips, 0.225 m from the flange. From here on, Cartesian poses
        # place this point, not the flange.
        # Must match the TCP set on the teach pendant.
        robot.add_tcp(name="gripper_tcp", transform=[0, 0, 0.225, 0, 0, 0], set_active=True)

        # =========================== Set Speed ======================================
        # Joint in deg/s and deg/s^2, Cartesian in m/s and m/s^2.
        robot.set_joint_speed(speed=20.0)
        robot.set_joint_acceleration(acceleration=20.0)
        robot.set_cartesian_speed(speed=0.2)
        robot.set_cartesian_acceleration(acceleration=0.2)

        # =========================== Run Pick and Place =============================
        # Each target is read from the TF tree, in the robot base frame the robot expects.
        robot.set_joint_positions(joint_positions=[0, -90, -90, -90, 90, 0])  # home: replace with your home joint angles

        for i in (1, 2, 3):
            pick = tree.lookup_transform(source_name="robot_base", target_name=f"pick_{i}", rot_type="deg")
            place = tree.lookup_transform(source_name="robot_base", target_name=f"place_{i}", rot_type="deg")

            # Pick: go to 0.1 m above the part, move down, close the gripper, lift.
            robot.pick(pick_pose=pick, approach_offset_z=0.1)

            # Place: go to 0.1 m above the place pose, move down, open the gripper, lift.
            robot.place(place_pose=place, approach_offset_z=0.1)

        robot.set_joint_positions(joint_positions=[0, -90, -90, -90, 90, 0])  # home: replace with your home joint angles
    finally:
        robot.disconnect()
        gripper.disconnect()
        gripper.shutdown()
        robot.shutdown()


if __name__ == "__main__":
    main()
