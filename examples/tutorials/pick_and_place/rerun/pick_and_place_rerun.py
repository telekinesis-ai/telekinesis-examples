"""
Telekinesis pick-and-place in Rerun: a UR10e with an OnRobot RG2 on a Vention table moves
through three pick-and-place cycles. No hardware needed: everything runs in software and is
shown live in Rerun.

A TF TransformTree holds the frames of the cell: the robot base at the world origin, the
table placed around it, a frame for each pick and place target of the TCP, and a frame for
each part before the pick and after the place. The robot reads every target from the tree,
and the tree is drawn in Rerun next to the robot.

All poses are [x, y, z, rx, ry, rz] in meters and Euler XYZ degrees; joint angles are in
degrees.

A babyros subscriber to the robot state moves each part with the gripper in Rerun, from
the moment the TCP reaches its pick pose until it reaches its place pose.

Run:
    python pick_and_place_rerun.py
"""

import numpy as np
import rerun as rr
from babyros import node

from telekinesis import datatypes
from telekinesis.synapse.robots.manipulators import universal_robots
from telekinesis.synapse.tools.parallel_grippers import onrobot
from telekinesis.tf import tftree, tfutils

# Visualization only and optional: the robot's pick and place do not depend on it.
def launch_part_visualization_subscriber(robot, recording, tree, part_indices):
    """Move each part with the gripper in Rerun, from its pick to its place, on every robot state update.

    Visualization only and optional: the robot's pick and place do not depend on it.

    Part `i` is drawn under the Rerun entity `part_i`. It is taken when the TCP reaches its pick
    frame `pick_i`, moves with the TCP at the offset of its frame `part_i` to `pick_i`, and is put
    down at its frame `placed_part_i` when the TCP reaches its release frame `place_i`.

    Args:
        robot: The robot whose gripper moves the parts.
        recording: Rerun recording the parts are drawn in.
        tree: TF tree with the world, robot base and part frames.
        part_indices: Indices `i` of the parts to move.

    Returns:
        The babyros subscriber on the robot's state topic; call its `delete()` after the last place.
    """
    reach_tolerance_m = 0.001
    world_T_robot_base = tree.lookup_transform(source_name="world", target_name="robot_base", rot_type="mat")
    base_T_pick = {i: tree.lookup_transform(source_name="robot_base", target_name=f"pick_{i}", rot_type="mat") for i in part_indices}
    base_T_place = {i: tree.lookup_transform(source_name="robot_base", target_name=f"place_{i}", rot_type="mat") for i in part_indices}
    tcp_T_part = {i: tree.lookup_transform(source_name=f"pick_{i}", target_name=f"part_{i}", rot_type="mat") for i in part_indices}
    parts_on_table = set(part_indices)
    held_part = None

    def move_parts_with_gripper(state):
        nonlocal held_part
        base_T_tcp = tfutils.pose_to_transformation_matrix(state["tcp_pose"], rot_type="deg")

        def tcp_reached(base_T_target):
            return np.linalg.norm(base_T_tcp[:3, 3] - base_T_target[:3, 3]) < reach_tolerance_m

        if held_part is None:
            held_part = next((i for i in parts_on_table if tcp_reached(base_T_pick[i])), None)
            if held_part is None:
                return
            parts_on_table.remove(held_part)

        if tcp_reached(base_T_place[held_part]):
            world_T_part = tree.lookup_transform(source_name="world", target_name=f"placed_part_{held_part}", rot_type="mat")
            rr.log(f"part_{held_part}", rr.Transform3D(translation=world_T_part[:3, 3], mat3x3=world_T_part[:3, :3]), recording=recording)
            held_part = None
            return

        world_T_part = world_T_robot_base @ base_T_tcp @ tcp_T_part[held_part]
        rr.log(f"part_{held_part}", rr.Transform3D(translation=world_T_part[:3, 3], mat3x3=world_T_part[:3, :3]), recording=recording)

    return node.Subscriber(topic=robot.state_publisher_topic, callback=move_parts_with_gripper)


def main():
    """Pick each workpiece at its pick pose in Rerun and place it at the matching place pose."""

    # One Rerun recording for the TF frames, the table and the robot, so they share one view.
    rr.init(application_id="pick_and_place", spawn=True)
    recording = rr.get_global_data_recording()

    # ===================== Initialize and Visualize TF Tree =====================
    # The robot base is at the world origin, and the table is placed around it:
    #   world -> robot_base -> pick_i / place_i / part_i / placed_part_i
    #   world -> table
    tree = tftree.TransformTree(root_name="world")
    tree.add(source_name="world", target_name="robot_base", transform=[0, 0, 0, 0, 0, 0], rot_type="deg")

    # The table frame in the world, placed so the robot base stands on the table's robot mount.
    tree.add(source_name="world", target_name="table", transform=[-0.085, 0.02, -0.375, 0, 0, 180], rot_type="deg")

    # Pick and place poses of the gripper TCP, in the robot base frame.
    tree.add(source_name="robot_base", target_name="pick_1", transform=[0.76, -0.270, 0, -180, 0, -90], rot_type="deg")
    tree.add(source_name="robot_base", target_name="pick_2", transform=[0.76, -0.18, 0, -180, 0, -90], rot_type="deg")
    tree.add(source_name="robot_base", target_name="pick_3", transform=[0.76, -0.090, 0, -180, 0, -90], rot_type="deg")
    tree.add(source_name="robot_base", target_name="place_1", transform=[0.25, 0.4, 0, 180, 0, 0], rot_type="deg")
    tree.add(source_name="robot_base", target_name="place_2", transform=[0.34, 0.4, 0, 180, 0, 0], rot_type="deg")
    tree.add(source_name="robot_base", target_name="place_3", transform=[0.42, 0.4, 0, 180, 0, 0], rot_type="deg")

    # Rerun only: where each part lies before the pick and after the place, to draw the part
    # meshes. The robot never moves to these poses.
    tree.add(source_name="robot_base", target_name="part_1", transform=[0.76, -0.270, -0.01, 0, 0, 90], rot_type="deg")
    tree.add(source_name="robot_base", target_name="part_2", transform=[0.76, -0.18, -0.01, 0, 0, 90], rot_type="deg")
    tree.add(source_name="robot_base", target_name="part_3", transform=[0.76, -0.090, -0.01, 0, 0, 90], rot_type="deg")
    tree.add(source_name="robot_base", target_name="placed_part_1", transform=[0.25, 0.4, -0.01, 0, 0, 180], rot_type="deg")
    tree.add(source_name="robot_base", target_name="placed_part_2", transform=[0.34, 0.4, -0.01, 0, 0, 180], rot_type="deg")
    tree.add(source_name="robot_base", target_name="placed_part_3", transform=[0.42, 0.4, -0.01, 0, 0, 180], rot_type="deg")

    # Draw every frame as small axes in Rerun, to check the targets before the robot moves.
    tree.visualize_rerun(axis_len=0.05, recording_stream=recording)

    robot = universal_robots.UniversalRobotsUR10E(name="ur10e")
    gripper = onrobot.OnRobotRG2()

    try:
        # =========================== Add Work Cell ==================================
        # Rerun only: in Isaac Sim the work cell is part of the scene, and on the real robot it
        # is physical.
        table = datatypes.Mesh3D.from_url(url="https://assets.telekinesis.ai/usd/props/tables/telekinesis_office_vention_table_1.usdz", use_cache=False)
        datatypes.visualize(table, entity_path="table/mesh", recording=recording)  # visualize(*datatypes): positional only

        part = datatypes.Mesh3D.from_url(url="https://assets.telekinesis.ai/usd/props/vention_parts/MO-GR-011-0090.usd", use_cache=False)
        for i in (1, 2, 3):
            datatypes.visualize(part, entity_path=f"part_{i}/mesh", recording=recording)

        # =========================== Connect Robot ==================================
        # No connect: the robot stays virtual. Its base is placed from the TF tree, so the robot
        # and its frames always agree. update_rate_hz is optional: it redraws the robot on every
        # state change (about every 16 ms) instead of the default 10 Hz, so it stays in step with
        # the part in the gripper.
        robot.visualize_rerun(
            recording_stream=recording,
            transform_in_world=tree.lookup_transform(source_name="world", target_name="robot_base", rot_type="deg"),
            update_rate_hz=100.0,
        )

        # =========================== Connect Gripper ================================
        # No connect: the gripper stays virtual. It sits 17.5 mm out from the robot flange.
        robot.attach_tool(tool=gripper, transform=[0.0, 0.0, 0.0175, 0, 0, 0])

        # =========================== Add TCP ========================================
        # The point between the fingertips, 0.21 m from the flange. From here on, Cartesian poses
        # place this point, not the flange.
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

        # Optional, visualization only: draw each part moving with the gripper in Rerun.
        part_visualization_subscriber = launch_part_visualization_subscriber(robot, recording, tree, part_indices=(1, 2, 3))

        for i in (1, 2, 3):
            pick = tree.lookup_transform(source_name="robot_base", target_name=f"pick_{i}", rot_type="deg")
            place = tree.lookup_transform(source_name="robot_base", target_name=f"place_{i}", rot_type="deg")

            # Pick: go to 0.1 m above the part, move down, close the gripper, lift.
            robot.pick(pick_pose=pick, approach_offset_z=0.1)

            # Place: go to 0.1 m above the place pose, move down, open the gripper, lift.
            robot.place(place_pose=place, approach_offset_z=0.1)

        robot.set_joint_positions(joint_positions=[0, -90, -90, -90, 90, 0])  # home
        part_visualization_subscriber.delete()  # optional, visualization only
    finally:
        # Nothing was connected, so only shut down.
        gripper.shutdown()
        robot.shutdown()


if __name__ == "__main__":
    main()
