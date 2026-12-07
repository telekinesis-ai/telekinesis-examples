"""
Telekinesis palletizing in Isaac Sim: a Dobot CR12 with a suction gripper moves twelve boxes,
three layers of two by two, from a source pallet to a target pallet.

Only the first pick pose and the first place pose are taught. Every other box is a whole number
of column, row and layer steps away from them. A TF TransformTree holds a pick and a place frame
for every slot, in the robot base frame. The robot reads every target from the tree, and the tree
and the robot are drawn in Rerun so you can check the targets before the robot moves.

All poses are [x, y, z, rx, ry, rz] in meters and Euler XYZ degrees; joint angles are in
degrees. The poses must be taught with the same TCP as the one added below.

Isaac Sim must be running with the Telekinesis Isaac Sim extension and the scene of this
tutorial open.

Run:
    python palletizing.py
"""

import rerun as rr

from telekinesis.synapse.robots.manipulators import dobot
from telekinesis.synapse.tools.suction_grippers import isaacsim
from telekinesis.tf import tftree


def main():
    """Move every box from the source pallet to the same slot on the target pallet."""

    # One Rerun recording for the TF frames and the robot, so they share one view.
    rr.init(application_id="palletizing", spawn=True)
    recording = rr.get_global_data_recording()

    # ===================== Initialize and Visualize TF Tree =====================
    # The robot base stands on its pedestal, 0.516 m above the world origin:
    #   world -> robot_base -> pick_<slot> / place_<slot>
    tree = tftree.TransformTree(root_name="world")
    tree.add(source_name="world", target_name="robot_base", transform=[0, 0, 0.516, 0, 0, 0], rot_type="deg")

    # First pick and place poses of the suction TCP, taught in Isaac Sim.
    # Replace with your poses if you taught your own.
    start_pick = [0.257, -0.521, 0.406, 180, 0, 180]  # source pallet: top layer, near row
    start_place = [-0.256, 0.922, -0.116, 180, 0, 0]  # target pallet: bottom layer, far row

    # Box to box [X per column, Y per row]: the box size plus a gap. The source pallet starts in its
    # near row and the target pallet in its far row, so a carried box never passes over a box of
    # its layer.
    pick_step = [-0.5232, -0.3419]
    place_step = [0.53, -0.36]
    layer_step = 0.26  # box height

    # One pick and one place frame per slot <layer>_<column>_<row>, in the order the boxes are moved.
    slots = []
    for layer in range(3):
        for column in range(2):
            for row in range(2):
                slot = f"{layer}_{column}_{row}"
                # The source stack shrinks from the top, the target stack grows from the bottom.
                tree.add(
                    source_name="robot_base",
                    target_name=f"pick_{slot}",
                    transform=[
                        start_pick[0] + pick_step[0] * column,
                        start_pick[1] + pick_step[1] * row,
                        start_pick[2] - layer_step * layer,
                        *start_pick[3:],
                    ],
                    rot_type="deg",
                )
                tree.add(
                    source_name="robot_base",
                    target_name=f"place_{slot}",
                    transform=[
                        start_place[0] + place_step[0] * column,
                        start_place[1] + place_step[1] * row,
                        start_place[2] + layer_step * layer,
                        *start_place[3:],
                    ],
                    rot_type="deg",
                )
                slots.append(slot)

    # Draw every frame as small axes in Rerun, to check the targets before the robot moves.
    tree.visualize_rerun(axis_len=0.05, recording_stream=recording)

    travel_z = 0.65  # TCP height of every approach and carry; the far place row is in reach

    robot = dobot.DobotCR12(name="cr12")
    gripper = isaacsim.SuctionGripper()

    try:
        # =========================== Connect Robot ==================================
        # Replace with your robot's prim path in the Stage tree.
        robot.connect(simulation_prim_path="/World/ur_pedestal/CR12_assembly/CR12")
        robot.visualize_rerun(
            recording_stream=recording,
            transform_in_world=tree.lookup_transform(source_name="world", target_name="robot_base", rot_type="deg"),
        )

        # =========================== Connect Gripper ================================
        # Replace with your gripper's prim path in the Stage tree.
        gripper.connect(simulation_prim_path="/World/ur_pedestal/CR12_assembly/defitech_surface_gripper")
        # Turned 180° about the flange X axis, so the suction cups point along the tool Z axis.
        robot.attach_tool(tool=gripper, transform=[0, 0, 0, 180, 0, 0])

        # =========================== Add TCP ========================================
        # The center of the suction cups, 0.073 m from the flange. From here on, Cartesian poses
        # place this point, not the flange.
        # Must match the TCP the poses were taught with in Isaac Sim (tcp_gripper in the scene).
        robot.add_tcp(name="suction_tcp", transform=[0, 0, 0.073, 0, 0, 0], set_active=True)

        # =========================== Set Speed ======================================
        # Joint in deg/s and deg/s^2, Cartesian in m/s and m/s^2.
        robot.set_joint_speed(speed=120.0)
        robot.set_joint_acceleration(acceleration=120.0)
        robot.set_cartesian_speed(speed=1.0)
        robot.set_cartesian_acceleration(acceleration=1.0)

        # =========================== Run Palletizing ================================
        # Each target is read from the TF tree, in the robot base frame the robot expects.
        intermediate = [0, -10, -45, -35, 90, 0]  # tool down, between the pallets
        robot.set_joint_positions(joint_positions=intermediate)

        for slot in slots:
            pick = tree.lookup_transform(source_name="robot_base", target_name=f"pick_{slot}", rot_type="deg")
            place = tree.lookup_transform(source_name="robot_base", target_name=f"place_{slot}", rot_type="deg")

            # Pick: go to travel_z above the box, move down, turn the suction on, lift.
            robot.pick(pick_pose=pick, approach_offset_z=travel_z - pick[2])
            # A straight line between the pallets would pass the robot base, so turn in joint space.
            robot.set_joint_positions(joint_positions=intermediate)
            # Place: go to travel_z above the slot, move down, turn the suction off, lift.
            robot.place(place_pose=place, approach_offset_z=travel_z - place[2])
            robot.set_joint_positions(joint_positions=intermediate)
    finally:
        robot.disconnect()
        gripper.disconnect()
        gripper.shutdown()
        robot.shutdown()


if __name__ == "__main__":
    main()
