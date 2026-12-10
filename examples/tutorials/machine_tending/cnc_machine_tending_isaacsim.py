"""
Telekinesis CNC machine tending in Isaac Sim: a Universal Robots UR10e with an OnRobot RG2 loads
every blank of a 4 x 4 tray into a CNC machine, lets the machine run behind the closed door,
unloads the finished part and puts it back in its pocket.

Only the first pocket pose and the machine pose are taught. Every other pocket is a whole number
of pocket spacings away from the first. A TF TransformTree holds a frame for every pocket and for
the machine, in the robot base frame. The robot reads every target from the tree, and the tree
and the robot are drawn in Rerun so you can check the targets before the robot moves.

The robot's digital output DO0 opens the machine door when high and closes it when low, through
the scene's Action Graph, the same call that switches the output on a real UR controller.

All poses are [x, y, z, rx, ry, rz] in meters and Euler XYZ degrees; joint angles are in
degrees. The poses must be taught with the same TCP as the one added below.

Isaac Sim must be running with the Telekinesis Isaac Sim extension and the scene of this
tutorial open.

Run:
    python cnc_machine_tending_isaacsim.py
"""

import time

import rerun as rr

from telekinesis.synapse.robots.manipulators import universal_robots
from telekinesis.synapse.tools.parallel_grippers import onrobot
from telekinesis.tf import tfpattern, tftree


def main():
    """Load every blank into the CNC machine, run the machine, and put the finished part back."""

    # One Rerun recording for the TF frames and the robot, so they share one view.
    rr.init(application_id="cnc_machine_tending", spawn=True)
    recording = rr.get_global_data_recording()

    # ===================== Initialize and Visualize TF Tree =====================
    # The robot base stands on its mount beside the tray table:
    #   world -> robot_base -> pocket_<i> / machine
    tree = tftree.TransformTree(root_name="world")
    tree.add(source_name="world", target_name="robot_base", transform=[-2.693, -1.559, 1.230, 0, 0, 0], rot_type="deg")

    # Poses of the gripper TCP, taught in Isaac Sim.
    # Replace with your poses if you taught your own.
    start_pocket_pose = [-0.142, 0.485, -0.119, 180, 0, 90]  # tray pocket nearest the robot
    machine_pose = [-0.043, -1.084, 0.287, 180, 0, 180]  # blank on the machine's fixture

    # The tray pockets: 4 x 4, 0.18 m apart in -x and 0.162 m apart in +y, as offsets from the first pocket.
    pockets = tfpattern.generate_grid(columns=4, rows=4, pitch=[-0.18, 0.162])
    for i, pocket in enumerate(pockets):
        tree.add(
            source_name="robot_base",
            target_name=f"pocket_{i}",
            transform=[start_pocket_pose[0] + pocket.x, start_pocket_pose[1] + pocket.y, *start_pocket_pose[2:]],
            rot_type="deg",
        )
    tree.add(source_name="robot_base", target_name="machine", transform=machine_pose, rot_type="deg")

    # Draw every frame as small axes in Rerun, to check the targets before the robot moves.
    tree.visualize_rerun(axis_len=0.05, recording_stream=recording)

    robot = universal_robots.UniversalRobotsUR10E(name="ur10e")
    gripper = onrobot.OnRobotRG2()

    try:
        # =========================== Connect Robot ==================================
        # Replace with your robot's prim path in the Stage tree.
        robot.connect(simulation_prim_path="/World/UR10e_assembly/UR10e")
        robot.visualize_rerun(
            recording_stream=recording,
            transform_in_world=tree.lookup_transform(source_name="world", target_name="robot_base", rot_type="deg"),
        )

        # =========================== Connect Gripper ================================
        # Replace with your gripper's prim path in the Stage tree.
        gripper.connect(simulation_prim_path="/World/UR10e_assembly/RG2")
        # The gripper sits 17.5 mm out from the robot flange.
        robot.attach_tool(tool=gripper, transform=[0.0, 0.0, 0.0175, 0, 0, 0])

        # =========================== Add TCP ========================================
        # The point between the fingertips, 0.21 m from the flange. From here on, Cartesian poses
        # place this point, not the flange.
        # Must match the TCP the poses were taught with in Isaac Sim.
        robot.add_tcp(name="gripper_tcp", transform=[0, 0, 0.21, 0, 0, 0], set_active=True)

        # =========================== Set Speed ======================================
        # Joint in deg/s and deg/s^2, Cartesian in m/s and m/s^2. Slow, so a blank held between two
        # fingertips does not swing.
        robot.set_joint_speed(speed=20.0)
        robot.set_joint_acceleration(acceleration=20.0)
        robot.set_cartesian_speed(speed=0.2)
        robot.set_cartesian_acceleration(acceleration=0.2)

        # =========================== Run Machine Tending ============================
        # Each target is read from the TF tree, in the robot base frame the robot expects.
        facing_tray = [90, -90, -60, -120, 90, 0]  # tool down, above the tray
        facing_machine = [-90, -90, -60, -120, 90, 0]  # tool down, in front of the door
        # The door reports no position, so the script waits until it has moved.
        door_seconds = 3.0
        # Stands in for the machining time; the machine does not cut.
        machining_seconds = 3.0

        robot.io.write("DO0", False)  # close the door
        robot.set_joint_positions(joint_positions=facing_tray)

        for i in range(len(pockets)):
            pocket = tree.lookup_transform(source_name="robot_base", target_name=f"pocket_{i}", rot_type="deg")
            machine = tree.lookup_transform(source_name="robot_base", target_name="machine", rot_type="deg")

            # Pick the blank: go to 0.35 m above it, move down, close the gripper, lift.
            robot.pick(pick_pose=pocket, approach_offset_z=0.35)

            # Load: turn to the machine, open the door, move in, open the gripper, back out.
            robot.set_joint_positions(joint_positions=facing_tray)
            robot.set_joint_positions(joint_positions=facing_machine)
            robot.io.write("DO0", True)
            time.sleep(door_seconds)
            robot.place(place_pose=machine, approach_offset_z=0.06)
            robot.set_joint_positions(joint_positions=facing_machine)

            # Run the machine with the door closed, then open the door again.
            robot.io.write("DO0", False)
            time.sleep(door_seconds + machining_seconds)
            robot.io.write("DO0", True)
            time.sleep(door_seconds)

            # Unload: move in, close the gripper, back out, close the door.
            robot.pick(pick_pose=machine, approach_offset_z=0.06)
            robot.set_joint_positions(joint_positions=facing_machine)
            robot.io.write("DO0", False)

            # Put the finished part back in its pocket: go to 0.35 m above it, move down, open the
            # gripper, lift.
            robot.set_joint_positions(joint_positions=facing_tray)
            robot.place(place_pose=pocket, approach_offset_z=0.35)
            robot.set_joint_positions(joint_positions=facing_tray)
    finally:
        robot.disconnect()
        gripper.disconnect()
        gripper.shutdown()
        robot.shutdown()


if __name__ == "__main__":
    main()
