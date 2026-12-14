"""
Telekinesis palletizing in Isaac Sim: a UR10e with a suction gripper takes eight boxes off the
conveyor and stacks them on the pallet, two layers of 2 x 2.

The lightbeam and the conveyors are wired to the robot's control box, as on the real cell: the
scene's Action Graph /World/LightBeamIOGraph sets input DI0 while a box breaks the beam, and runs
the conveyors while output DO0 is on and no box breaks the beam. That interlock lives in the cell,
as it would in the conveyor's PLC, so every box stops at the same taught pick pose and the next
box is fed while the robot places the current one. This program only switches DO0 on to let the
conveyors feed, and waits for DI0 before each pick.

Only the pick pose and the first place pose are taught. Every box stops at the lightbeam, so
all boxes share the one pick pose, and every other place pose is a whole number of box spacings
and box heights away from the first. A TF TransformTree holds the pick frame and a place frame
for every slot, in the robot base frame. The robot reads every target from the tree, and the
tree and the robot are drawn in Rerun so you can check the targets before the robot moves.

All poses are [x, y, z, rx, ry, rz] in meters and Euler XYZ degrees; joint angles are in
degrees. The poses must be taught with the same TCP as the one added below.

Isaac Sim must be running with the Telekinesis Isaac Sim extension and the
isaacsim.sensors.physx extension enabled, and the scene of this tutorial open.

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

    # Pick pose and first place pose of the suction TCP, taught in Isaac Sim.
    # Replace with your poses if you taught your own.
    pick_pose = [0.698991, 0.516027, 0.287535, 180, 0, 180]  # top of a box standing at the lightbeam
    start_place_pose = [0.064417, -0.544804, -0.177275, 180, 0, 180]  # pallet: bottom layer, first box

    # Every box stops at the lightbeam, so one pick frame serves them all.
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

    robot = universal_robots.UniversalRobotsUR10E(name="ur10e_1")
    gripper = isaacsim.SuctionGripper()

    # Control-box IOs the cell is wired to.
    box_at_lightbeam = "DI0"  # high while a box breaks the lightbeam
    conveyors_run = "DO0"  # the conveyors run while it is high and no box breaks the lightbeam
    robot_connected = False

    try:
        # =========================== Connect Robot ==================================
        # Replace with your robot's prim path in the Stage tree. Connecting also gives access to the
        # robot's control-box IOs, robot.io.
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

        # =========================== Add TCP ========================================
        # The suction cup face, 0.075 m from the flange. From here on, Cartesian poses place this
        # point, not the flange.
        robot.add_tcp(name="suction_tcp", transform=[0, 0, 0.075, 0, 0, 0], set_active=True)

        # =========================== Set Speed ======================================
        # Joint in deg/s and deg/s^2, Cartesian in m/s and m/s^2.
        robot.set_joint_speed(speed=120.0)
        robot.set_joint_acceleration(acceleration=120.0)
        robot.set_cartesian_speed(speed=1.0)
        robot.set_cartesian_acceleration(acceleration=1.0)

        # =========================== Run Palletizing ================================
        # Each target is read from the TF tree, in the robot base frame the robot expects.
        home_joint_positions = [0.0, -90.0, -90.0, 0.0, 90.0, 0.0]
        robot.set_joint_positions(joint_positions=home_joint_positions)

        pick = tree.lookup_transform(source_name="ur10e_base", target_name="pick", rot_type="deg")
        # Carried boxes travel 0.70 m above the robot base, high enough to clear the stack.
        travel_height = 0.70

        # Let the conveyors feed. The cell stops them while a box stands at the lightbeam and runs
        # them again once it is lifted clear, while the robot carries and places it.
        robot.io.write(conveyors_run, True)

        for slot in place_slots:
            place = tree.lookup_transform(
                source_name="ur10e_base", target_name=f"place_{slot.layer}_{slot.column}_{slot.row}", rot_type="deg"
            )
            # Every box of a layer is approached across the first place of that layer, at the
            # travel height.
            first_place_of_layer = tree.lookup_transform(
                source_name="ur10e_base", target_name=f"place_{slot.layer}_0_0", rot_type="deg"
            )
            layer_entry = [*first_place_of_layer[:2], travel_height, *first_place_of_layer[3:]]

            # Wait for the next box to stand at the lightbeam, at the pick pose.
            deadline = time.monotonic() + 120.0
            while not robot.io.read(box_at_lightbeam):
                if time.monotonic() > deadline:
                    raise RuntimeError(
                        f"{box_at_lightbeam} did not report a box within 120 s. Check that the simulation is playing."
                    )
                time.sleep(0.05)

            # Pick: approach from 0.4 m above the box, move down, turn the suction on, lift.
            robot.pick(pick_pose=pick, approach_offset_z=0.4)

            # Carry: swing towards the pallet, then reach the layer's entry in joint space.
            robot.set_cartesian_pose_in_joint_space(cartesian_pose=layer_entry)

            # Place: approach from the travel height, move down, turn the suction off, retreat.
            robot.place(place_pose=place, approach_offset_z=travel_height - place[2])

            robot.set_joint_positions(joint_positions=home_joint_positions)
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
