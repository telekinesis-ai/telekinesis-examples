"""
Telekinesis pick-and-place in Isaac Sim: a UR10e with an OnRobot RG2 picks three workpieces
and places them in a row, at the poses taught in Isaac Sim.

A TF TransformTree holds a frame for each pick and place pose, in the robot base frame. The
robot reads every target from the tree, and the tree and the robot are drawn in Rerun so you
can check the targets before the robot moves.

All poses are [x, y, z, rx, ry, rz] in meters and Euler XYZ degrees; joint angles are in
degrees. The poses must be taught with the same TCP as the one added below.

Isaac Sim must be running with the Telekinesis Isaac Sim extension and the scene of this
tutorial open.

Run:
    python pick_and_place_isaacsim.py
"""

import rerun as rr

from telekinesis.synapse.robots.manipulators import universal_robots
from telekinesis.synapse.tools.parallel_grippers import onrobot
from telekinesis.tf import tftree


def main():
    """Pick each workpiece at its pick pose in Isaac Sim and place it at the matching place pose."""

    # One Rerun recording for the TF frames and the robot, so they share one view.
    rr.init(application_id="pick_and_place", spawn=True)
    recording = rr.get_global_data_recording()

    # ===================== Initialize and Visualize TF Tree =====================
    # The robot base is at the world origin:
    #   world -> robot_base -> pick_i / place_i
    tree = tftree.TransformTree(root_name="world")
    tree.add(source_name="world", target_name="robot_base", transform=[0, 0, 0, 0, 0, 0], rot_type="deg")

    # Pick and place poses of the gripper TCP, taught in Isaac Sim.
    # Replace with your poses if you taught your own.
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
        # Replace with your robot's prim path in the Stage tree.
        robot.connect(simulation_prim_path="/World/telekinesis_office_vention_table_1/vention_table/UR_mounting_plate/robot_mount/UR10e_assembly/UR10e")
        robot.visualize_rerun(
            recording_stream=recording,
            transform_in_world=tree.lookup_transform(source_name="world", target_name="robot_base", rot_type="deg"),
        )

        # =========================== Connect Gripper ================================
        # Replace with your gripper's prim path in the Stage tree.
        gripper.connect(simulation_prim_path="/World/telekinesis_office_vention_table_1/vention_table/UR_mounting_plate/robot_mount/UR10e_assembly/RG2")
        # The gripper sits 17.5 mm out from the robot flange.
        robot.attach_tool(tool=gripper, transform=[0.0, 0.0, 0.0175, 0, 0, 0])

        # =========================== Add TCP ========================================
        # The point between the fingertips, 0.21 m from the flange. From here on, Cartesian poses
        # place this point, not the flange.
        # Must match the TCP the poses were taught with in Isaac Sim.
        robot.add_tcp(name="gripper_tcp", transform=[0, 0, 0.21, 0, 0, 0], set_active=True)

        # =========================== Set Speed ======================================
        # Joint in deg/s and deg/s^2, Cartesian in m/s and m/s^2.
        robot.set_joint_speed(speed=20.0)
        robot.set_joint_acceleration(acceleration=20.0)
        robot.set_cartesian_speed(speed=0.2)
        robot.set_cartesian_acceleration(acceleration=0.2)

        # =========================== Run Pick and Place =============================
        # Each target is read from the TF tree, in the robot base frame the robot expects.
        robot.set_joint_positions(joint_positions=[0, -90, -90, -90, 90, 0])  # home

        for i in (1, 2, 3):
            pick = tree.lookup_transform(source_name="robot_base", target_name=f"pick_{i}", rot_type="deg")
            place = tree.lookup_transform(source_name="robot_base", target_name=f"place_{i}", rot_type="deg")

            # Pick: go to 0.1 m above the part, move down, close the gripper, lift.
            robot.pick(pick_pose=pick, approach_offset_z=0.1)

            # Place: go to 0.1 m above the place pose, move down, open the gripper, lift.
            robot.place(place_pose=place, approach_offset_z=0.1)

        robot.set_joint_positions(joint_positions=[0, -90, -90, -90, 90, 0])  # home
    finally:
        robot.disconnect()
        gripper.disconnect()
        gripper.shutdown()
        robot.shutdown()


if __name__ == "__main__":
    main()
