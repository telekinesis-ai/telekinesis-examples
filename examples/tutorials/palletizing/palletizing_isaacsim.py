"""
Telekinesis palletizing in Isaac Sim: a Dobot CR12 with a Defitech surface gripper palletizes
twelve boxes, three layers of two by two, from a source pallet onto a target pallet.

Only the first pick pose and the first place pose are taught. Every other box is a whole number
of box spacings and box heights away from them. A TF TransformTree holds a pick and a place frame
for every slot, in the robot base frame. The robot reads every target from the tree, and the tree
and the robot are drawn in Rerun so you can check the targets before the robot moves.

All poses are [x, y, z, rx, ry, rz] in meters and Euler XYZ degrees; joint angles are in
degrees. The poses must be taught with the same TCP as the one added below.

Isaac Sim must be running with the Telekinesis Isaac Sim extension and the scene of this
tutorial open.

Run:
    python palletizing_isaacsim.py
"""

import rerun as rr

from telekinesis.synapse.robots.manipulators import dobot
from telekinesis.synapse.tools.suction_grippers import isaacsim
from telekinesis.tf import tfpattern, tftree


def main():
    """Palletize every box from the source pallet into the same slot on the target pallet."""

    # One Rerun recording for the TF frames and the robot, so they share one view.
    rr.init(application_id="palletizing", spawn=True)
    recording = rr.get_global_data_recording()

    # ===================== Initialize and Visualize TF Tree =====================
    # The robot base stands on its pedestal, 0.516 m above the world origin:
    #   world -> robot_base -> pick_<box_slot> / place_<box_slot>
    tree = tftree.TransformTree(root_name="world")
    tree.add(source_name="world", target_name="robot_base", transform=[0, 0, 0.516, 0, 0, 0], rot_type="deg")

    # First pick and place poses of the suction TCP, taught in Isaac Sim.
    # Replace with your poses if you taught your own.
    start_pick_pose = [0.257, -0.521, 0.406, 180, 0, 180]  # source pallet: top layer, near row
    start_place_pose = [-0.256, 0.922, -0.116, 180, 0, 0]  # target pallet: bottom layer, far row

    # Distance from box to box [x between columns, y between rows]: the box size plus a 10 mm gap,
    # the same on both pallets.
    box_spacing = [0.5232, 0.3419]
    box_height = 0.26

    # Only the direction differs. The source pallet is emptied from its near row and the target pallet
    # filled from its far row, so a carried box never passes over a box of its layer.
    source_pitch = [-box_spacing[0], -box_spacing[1]]  # next column in -x, next row in -y
    target_pitch = [box_spacing[0], -box_spacing[1]]  # next column in +x, next row in -y

    # The box slots: one layer of 2 x 2 boxes, three layers high, as offsets from the first box.
    # Both lists are in the order the boxes are moved: layer by layer, column by column.
    source_slots = tfpattern.stack_slots(
        [tfpattern.generate_grid(columns=2, rows=2, pitch=source_pitch)], layers=3, layer_heights=box_height
    )
    target_slots = tfpattern.stack_slots(
        [tfpattern.generate_grid(columns=2, rows=2, pitch=target_pitch)], layers=3, layer_heights=box_height
    )

    # One pick and one place frame per box slot <layer>_<column>_<row>.
    box_slots = []
    for source_slot, target_slot in zip(source_slots, target_slots):
        box_slot = f"{source_slot.layer}_{source_slot.column}_{source_slot.row}"
        # The source stack shrinks from the top, the target stack grows from the bottom.
        tree.add(
            source_name="robot_base",
            target_name=f"pick_{box_slot}",
            transform=[
                start_pick_pose[0] + source_slot.x,
                start_pick_pose[1] + source_slot.y,
                start_pick_pose[2] - source_slot.z,
                *start_pick_pose[3:],
            ],
            rot_type="deg",
        )
        tree.add(
            source_name="robot_base",
            target_name=f"place_{box_slot}",
            transform=[
                start_place_pose[0] + target_slot.x,
                start_place_pose[1] + target_slot.y,
                start_place_pose[2] + target_slot.z,
                *start_place_pose[3:],
            ],
            rot_type="deg",
        )
        box_slots.append(box_slot)

    # Draw every frame as small axes in Rerun, to check the targets before the robot moves.
    tree.visualize_rerun(axis_len=0.05, recording_stream=recording)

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
        robot.add_tcp(name="tcp_gripper", transform=[0, 0, 0.073, 0, 0, 0], set_active=True)

        # =========================== Set Speed ======================================
        # Joint in deg/s and deg/s^2, Cartesian in m/s and m/s^2.
        robot.set_joint_speed(speed=120.0)
        robot.set_joint_acceleration(acceleration=120.0)
        robot.set_cartesian_speed(speed=1.0)
        robot.set_cartesian_acceleration(acceleration=1.0)

        # =========================== Run Palletizing ================================
        # Each target is read from the TF tree, in the robot base frame the robot expects.
        # Tool down, in front of the robot between the two pallets.
        intermediate_joint_positions = [0, -10, -45, -35, 90, 0]
        robot.set_joint_positions(joint_positions=intermediate_joint_positions)

        for box_slot in box_slots:
            pick = tree.lookup_transform(source_name="robot_base", target_name=f"pick_{box_slot}", rot_type="deg")
            place = tree.lookup_transform(source_name="robot_base", target_name=f"place_{box_slot}", rot_type="deg")

            # Pick: approach from 0.72 m above the robot base, move down, turn the suction on, lift. The
            # box must be lifted by more than its own height, or it hits the next box in its layer.
            robot.pick(pick_pose=pick, approach_offset_z=0.72 - pick[2])

            # A straight line between the pallets would pass the robot base, so turn in joint space
            # through the intermediate joint positions.
            robot.set_joint_positions(joint_positions=intermediate_joint_positions)

            # Place: approach from 0.65 m above the robot base, close to the highest the robot reaches over
            # the far row, move down, turn the suction off, lift.
            robot.place(place_pose=place, approach_offset_z=0.65 - place[2])

            # Back between the pallets, ready for the next box.
            robot.set_joint_positions(joint_positions=intermediate_joint_positions)
    finally:
        robot.disconnect()
        gripper.disconnect()
        gripper.shutdown()
        robot.shutdown()


if __name__ == "__main__":
    main()
