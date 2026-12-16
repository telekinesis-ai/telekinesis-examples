"""
Telekinesis palletizing in Isaac Sim: a UR10e with a suction gripper takes eight boxes off the
conveyor and stacks them on the pallet, two layers of 2 x 2.

The light beam and the conveyors are wired to the robot's control box, as on the real cell: the
scene's Action Graph /World/PalletizingGraph sets input DI0 while a box breaks the beam, and runs
the conveyors while output DO0 is on and no box breaks the beam. That handshake lives in the cell,
as it would in the conveyor's PLC, so every box stops at the same taught pick pose and the next
box is fed while the robot places the current one. This program only switches DO0 on to let the
conveyors feed, and waits for DI0 before each pick.

All poses are [x, y, z, rx, ry, rz] in meters and Euler XYZ degrees; joint angles are in
degrees.

Isaac Sim must be running with the Telekinesis Isaac Sim extension.

Run:
    python palletizing_with_conveyor_isaacsim.py
"""

import time

import rerun as rr

from telekinesis.synapse.robots.manipulators import universal_robots
from telekinesis.synapse.tools.suction_grippers import isaacsim
from telekinesis.tf import tfpattern, tftree


def main():
    """Palletize eight boxes from the conveyor, with the conveyors driven through the robot's IOs."""

    # One Rerun recording for the TF frames and the robot, so they share one view.
    rr.init(application_id="palletizing", spawn=True)
    recording = rr.get_global_data_recording()

    # ===================== Initialize and Visualize TF Tree =====================
    # The robot base stands on its mount in the Isaac Sim stage:
    #   world -> ur10e_base -> pick / place_<box_slot>
    tree = tftree.TransformTree(root_name="world")
    tree.add(
        source_name="world",
        target_name="ur10e_base",
        transform=[1.3050475, 4.3957806, 0.7413, 0, 0, 180],
        rot_type="deg",
    )

    # Pick pose and first place pose of the default TCP, taught in Isaac Sim.
    # Replace with your poses if you taught your own.
    pick_pose = [0.69899, 0.51603, 0.36253, -180.0, -0.0, 180.0]  # top of a box standing at the light beam
    start_place_pose = [0.06442, -0.5448, -0.10228, -180.0, -0.0, 180.0]  # pallet: bottom layer, first box

    # Every box stops at the light beam, so one pick frame serves them all.
    tree.add(source_name="ur10e_base", target_name="pick", transform=pick_pose, rot_type="deg")

    # Distance from box to box on the pallet [x between columns, y between rows]: the box size
    # plus a gap.
    box_spacing = [0.56, 0.4]
    box_height = 0.259689

    # The pallet is filled from the box nearest the conveyor: next column in -x, next row in -y.
    pallet_pitch = [-box_spacing[0], -box_spacing[1]]

    # The box slots: one layer of 2 x 2 boxes, two layers high, as offsets from the first box,
    # in the order the boxes are placed: layer by layer, column by column.
    place_slots = tfpattern.stack_slots(
        [tfpattern.generate_grid(columns=2, rows=2, pitch=pallet_pitch)], layers=2, layer_heights=box_height
    )

    # One place frame per box slot <layer>_<column>_<row>. The stack grows from the bottom.
    for slot in place_slots:
        tree.add(
            source_name="ur10e_base",
            target_name=f"place_{slot.layer}_{slot.column}_{slot.row}",
            transform=[
                start_place_pose[0] + slot.x,
                start_place_pose[1] + slot.y,
                start_place_pose[2] + slot.z,
                *start_place_pose[3:],
            ],
            rot_type="deg",
        )

    # Draw every frame as small axes in Rerun, to check the targets before the robot moves.
    tree.visualize_rerun(axis_len=0.1, recording_stream=recording)

    robot = universal_robots.UniversalRobotsUR10E(name="ur10e")
    gripper = isaacsim.SuctionGripper()

    # Control-box IOs the cell is wired to.
    box_at_light_beam = "DI0"  # high while a box breaks the light beam
    conveyors_run = "DO0"  # the conveyors run while it is high and no box breaks the light beam
    robot_connected = False

    try:
        # =========================== Connect Robot ==================================
        # Replace with your robot's prim path in the Stage tree.
        robot.connect(simulation_prim_path="/World/ur10e_assembly/ur10e")
        robot_connected = True
        robot.set_kinematics_settings(timeout_s=0.01)
        robot.visualize_rerun(
            recording_stream=recording,
            transform_in_world=tree.lookup_transform(source_name="world", target_name="ur10e_base", rot_type="deg"),
        )

        # =========================== Connect Gripper ================================
        # Replace with your gripper's prim path in the Stage tree.
        gripper.connect(simulation_prim_path="/World/ur10e_assembly/defitech_modelled_surface_gripper_modelled")
        # The suction gripper sits on the flange, turned so its cup faces away from the robot.
        robot.attach_tool(tool=gripper, transform=[0, 0, 0, 180, 0, 0])

        # =========================== Set Speed ======================================
        # Joint in deg/s and deg/s^2, Cartesian in m/s and m/s^2.
        robot.set_joint_speed(speed=120.0)
        robot.set_joint_acceleration(acceleration=120.0)
        robot.set_cartesian_speed(speed=1.0)
        robot.set_cartesian_acceleration(acceleration=1.0)

        # =========================== Run Palletizing ================================
        # Let the conveyors feed. The cell stops them while a box stands at the light beam and runs
        # them again once it is lifted clear, while the robot carries and places it.
        robot.io.write(conveyors_run, True)

        # Each target is read from the TF tree, in the robot base frame the robot expects.
        robot.set_joint_positions(joint_positions=[0, -90, -90, -90, 90, 90])  # home

        pick = tree.lookup_transform(source_name="ur10e_base", target_name="pick", rot_type="deg")

        # Pick and place approach from 0.4 m above the target.
        approach_offset = 0.40

        for slot in place_slots:
            place = tree.lookup_transform(
                source_name="ur10e_base", target_name=f"place_{slot.layer}_{slot.column}_{slot.row}", rot_type="deg"
            )

            # Wait for the next box to stand at the light beam, at the pick pose.
            deadline = time.monotonic() + 120.0
            while not robot.io.read(box_at_light_beam):
                if time.monotonic() > deadline:
                    raise RuntimeError(
                        f"{box_at_light_beam} did not report a box within 120 s. Check that the simulation is playing."
                    )
                time.sleep(0.05)

            # Move to the pre-pick pose in joint space.
            robot.set_cartesian_pose_in_joint_space(cartesian_pose=[*pick[:2], pick[2] + approach_offset, *pick[3:]])

            # Pick: move down from 0.4 m above the box, turn the suction on, lift.
            robot.pick(pick_pose=pick, approach_offset_z=approach_offset)

            # Move to the pre-place pose in joint space.
            robot.set_cartesian_pose_in_joint_space(cartesian_pose=[*place[:2], place[2] + approach_offset, *place[3:]])

            # Place: move down from 0.4 m above the place pose, turn the suction off, lift.
            robot.place(place_pose=place, approach_offset_z=approach_offset)

        robot.set_joint_positions(joint_positions=[0, -90, -90, -90, 90, 90])  # home
    finally:
        # Leave the conveyors stopped, whether the run finished or failed.
        if robot_connected:
            robot.io.write(conveyors_run, False)
        robot.disconnect()
        gripper.disconnect()
        gripper.shutdown()
        robot.shutdown()


if __name__ == "__main__":
    main()
