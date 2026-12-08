"""
Picks one object and places it with a Robotiq Hand-E attached to a UR10e, and visualizes it in Rerun.

Supports Universal Robots (UR), virtual, and Isaac Sim.

- Virtual (no arguments): the robot and the gripper both run offline. The robot moves in
  Rerun, and the Hand-E fingers open and close at the gripper's datasheet speed.
- Isaac Sim (--prim_path and --gripper_prim_path): both are connected to the simulation.
- Real hardware (--ip): the robot connects at that IP, and the Hand-E through the
  Robotiq URCap on the same UR controller.

Usage:
    python place.py [--ip <ROBOT_IP>]
    python place.py --prim_path <ROBOT_PRIM_PATH> --gripper_prim_path <GRIPPER_PRIM_PATH>
    python place.py --prim_path <ROBOT_PRIM_PATH> --gripper_prim_path <GRIPPER_PRIM_PATH> --save-rrd place.rrd
"""

import argparse
import time

import numpy as np
import rerun as rr
from loguru import logger

from telekinesis.synapse.robots.manipulators import universal_robots
from telekinesis.synapse.tools.parallel_grippers import robotiq
from telekinesis.tf import tfutils

# Cartesian poses [x, y, z, rx, ry, rz] in meters and Euler XYZ degrees, robot base frame.
PICK_POSE = [0.09, 0.509, 0.15, 180, 0, 0]
PLACE_POSE = [-0.6, -0.1, 0.15, 180, 0, 90]
APPROACH_OFFSET_Z = 0.1  # m, pre-pick and pre-place distance above the poses

# Joint angles in degrees.
HOME_JOINTS = [-90, -90, 90, -90, -90, 0]
INTERMEDIATE_JOINTS = [-45, -90, 90, -90, -90, 0]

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
         prim_path: str | None,
         gripper_prim_path: str | None,
         save_rrd: str | None) -> None:
    """Pick one object and place it."""

    #===================== Start Rerun ==========================================
    recording = init_rerun("telekinesis_synapse_place", save_rrd)

    #===================== Create Robot and Gripper =============================
    robot = universal_robots.UniversalRobotsUR10E(name="ur10e")
    gripper = robotiq.RobotiqHandE()

    # ==================== Visualization (Optional) =============================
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
            gripper.connect(ip=ip, protocol="URCAP")  # the URCap on the UR controller
        elif prim_path:
            robot.connect(simulation_prim_path=prim_path)
            gripper.connect(simulation_prim_path=gripper_prim_path)
        robot.attach_tool(gripper)

        # ==================== Run Skill ========================================
        robot.set_joint_positions(HOME_JOINTS)
        robot.pick(PICK_POSE, APPROACH_OFFSET_Z)

        robot.set_joint_positions(INTERMEDIATE_JOINTS)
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
        robot.disconnect()
        robot.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Place Synapse example")
    parser.add_argument("--ip", type=str, default=None,
                         help="UR robot IP address for real hardware, e.g. 192.168.1.100")
    parser.add_argument("--prim_path", type=str, default=None,
                         help='Isaac Sim robot prim path, e.g. '
                              '"/World/vention_table/robot_mount/UR10e_assembly/UR10e"')
    parser.add_argument("--gripper_prim_path", type=str, default=None,
                         help='Isaac Sim gripper prim path, e.g. '
                              '"/World/vention_table/robot_mount/UR10e_assembly/Hand_E". '
                              'Required with --prim_path.')
    parser.add_argument("--save-rrd", type=str, default=None,
                         help="Save the Rerun recording to this .rrd file instead of opening the viewer")
    args = parser.parse_args()
    if args.prim_path and not args.gripper_prim_path:
        parser.error("--prim_path needs --gripper_prim_path: the place needs the simulated gripper")

    main(ip=args.ip,
         prim_path=args.prim_path,
         gripper_prim_path=args.gripper_prim_path,
         save_rrd=args.save_rrd)
