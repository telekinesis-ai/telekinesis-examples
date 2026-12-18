"""
Picks one object and places it with an OnRobot RG2 attached to a UR10e, and visualizes it in Rerun.

Supports Universal Robots (UR), virtual, and Isaac Sim.

- Virtual (no arguments): the robot and the gripper both run offline. The robot moves in
  Rerun, and the RG2 fingers open and close at the gripper's datasheet speed.
- Isaac Sim (--prim_path and --gripper_prim_path): both are connected to the simulation.
  The poses below belong to the scene of the Pick and Place in Isaac Sim tutorial.
- Real hardware (--ip and --gripper_ip): the robot connects at its controller's IP, and
  the RG2 at the IP of its OnRobot Compute Box.

Usage:
    python place.py
    python place.py --ip <ROBOT_IP> --gripper_ip <COMPUTE_BOX_IP>
    python place.py --prim_path <ROBOT_PRIM_PATH> --gripper_prim_path <GRIPPER_PRIM_PATH>
    python place.py --prim_path <ROBOT_PRIM_PATH> --gripper_prim_path <GRIPPER_PRIM_PATH> --save-rrd place.rrd
"""

import argparse
import time

import numpy as np
import rerun as rr
from loguru import logger

from telekinesis.synapse.robots.manipulators import universal_robots
from telekinesis.synapse.tools.parallel_grippers import onrobot
from telekinesis.tf import tfutils

# TCP poses [x, y, z, rx, ry, rz] in meters and Euler XYZ degrees, robot base frame.
# Replace with poses taught in your own cell.
PICK_POSE = [0.76, -0.27, 0, -180, 0, -90]
PLACE_POSE = [0.25, 0.4, 0, 180, 0, 0]
APPROACH_OFFSET_Z = 0.1  # m, pre-pick and pre-place distance above the poses
HOME_JOINTS = [0, -90, -90, -90, 90, 0]  # degrees

# The gripper sits 17.5 mm out from the robot flange.
FLANGE_T_GRIPPER = [0, 0, 0.0175, 0, 0, 0]
# Distance from the flange to the point between the fingertips, in meters. The poses place
# this point. The values are those of the Pick and Place tutorials.
TCP_OFFSET_Z_SIMULATION = 0.21
TCP_OFFSET_Z_REAL = 0.225

# Length of the axis arrows drawn at the pick and place poses, in meters.
AXIS_LENGTH = 0.05


def init_rerun(app_id: str, save_rrd: str | None) -> "rr.RecordingStream":
    """Start a Rerun recording, live in the viewer or saved to an .rrd file."""
    rr.init(app_id, spawn=save_rrd is None)
    recording = rr.get_global_data_recording()
    if save_rrd:
        recording.save(save_rrd)
    return recording


def log_frame(path: str, base_T_frame: np.ndarray) -> None:
    """Draw a 4 x 4 pose as three colored axes: x red, y green, z blue."""
    origin = base_T_frame[:3, 3]
    rr.log(path,
           rr.Arrows3D(origins=[origin, origin, origin],
                       vectors=[base_T_frame[:3, axis] * AXIS_LENGTH for axis in range(3)],
                       colors=[[255, 0, 0], [0, 255, 0], [0, 0, 255]]))


def main(ip: str | None,
         gripper_ip: str | None,
         prim_path: str | None,
         gripper_prim_path: str | None,
         save_rrd: str | None) -> None:
    """Pick one object and place it."""

    #===================== Start Rerun ==========================================
    recording = init_rerun("telekinesis_synapse_place", save_rrd)

    #===================== Create Robot and Gripper =============================
    robot = universal_robots.UniversalRobotsUR10E(name="ur10e")
    gripper = onrobot.OnRobotRG2()

    # ==================== Visualization (Optional) =============================
    # The robot is drawn live in every mode. Attaching the gripper below draws it
    # The robot is drawn live in every mode. Attaching the gripper below draws it
    # on the flange, and the pick and place poses are drawn as axes together with
    # their pre-poses, which sit APPROACH_OFFSET_Z back along each pose's z-axis.
    robot.visualize_rerun(recording_stream=recording)

    approach = np.eye(4)
    approach[2, 3] = -APPROACH_OFFSET_Z
    for name, pose in (("pick", PICK_POSE), ("place", PLACE_POSE)):
        base_T_pose = tfutils.pose_to_transformation_matrix(pose, rot_type="deg")
        log_frame(f"/{name}/{name}_pose", base_T_pose)
        log_frame(f"/{name}/pre_{name}_pose", base_T_pose @ approach)

    try:
        #===================== Connect Robot and Gripper ========================
        # Neither --ip nor --prim_path: both stay offline.
        if ip:
            robot.connect(ip=ip)
            gripper.connect(ip=gripper_ip)  # the OnRobot Compute Box
        elif prim_path:
            robot.connect(simulation_prim_path=prim_path)
            gripper.connect(simulation_prim_path=gripper_prim_path)
        robot.attach_tool(gripper, transform=FLANGE_T_GRIPPER)

        # ==================== Add TCP ==========================================
        tcp_offset_z = TCP_OFFSET_Z_REAL if ip else TCP_OFFSET_Z_SIMULATION
        robot.add_tcp(name="gripper_tcp", transform=[0, 0, tcp_offset_z, 0, 0, 0], set_active=True)

        # ==================== Set Speed ========================================
        # Joint in deg/s and deg/s^2, Cartesian in m/s and m/s^2.
        robot.set_joint_speed(speed=20.0)
        robot.set_joint_acceleration(acceleration=20.0)
        robot.set_cartesian_speed(speed=0.2)
        robot.set_cartesian_acceleration(acceleration=0.2)

        # ==================== Run Skill ========================================
        robot.set_joint_positions(HOME_JOINTS)
        robot.pick(PICK_POSE, APPROACH_OFFSET_Z)
        robot.place(PLACE_POSE, APPROACH_OFFSET_Z)
        logger.success("Placed the object.")
        rr.log("/place/status", rr.TextLog("Placed the object."))

        # Give the live view time to draw the final pose before the recording ends.
        time.sleep(1.0)
    except (ConnectionError, OSError, RuntimeError) as e:
        logger.error(f"Error occurred: {e}")
        rr.log("/place/status", rr.TextLog(f"Place failed: {e}"))
    finally:
        gripper.disconnect()
        gripper.shutdown()
        gripper.disconnect()
        gripper.shutdown()
        robot.disconnect()
        robot.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Place Synapse example")
    parser.add_argument("--ip", type=str, default=None,
                         help="UR robot IP address for real hardware, e.g. 192.168.1.100")
    parser.add_argument("--gripper_ip", type=str, default=None,
                         help="OnRobot Compute Box IP address for real hardware, e.g. 192.168.1.1. "
                              "Required with --ip.")
    parser.add_argument("--prim_path", type=str, default=None,
                         help='Isaac Sim robot prim path, e.g. '
                              '"/World/robot_mount/UR10e_assembly/UR10e"')
    parser.add_argument("--gripper_prim_path", type=str, default=None,
                         help='Isaac Sim gripper prim path, e.g. '
                              '"/World/robot_mount/UR10e_assembly/RG2". '
                              'Required with --prim_path.')
    parser.add_argument("--save-rrd", type=str, default=None,
                         help="Save the Rerun recording to this .rrd file instead of opening the viewer")
    args = parser.parse_args()
    if args.ip and not args.gripper_ip:
        parser.error("--ip needs --gripper_ip: the place needs the real gripper")
    if args.prim_path and not args.gripper_prim_path:
        parser.error("--prim_path needs --gripper_prim_path: the place needs the simulated gripper")

    main(ip=args.ip,
         gripper_ip=args.gripper_ip,
         prim_path=args.prim_path,
         gripper_prim_path=args.gripper_prim_path,
         save_rrd=args.save_rrd)
