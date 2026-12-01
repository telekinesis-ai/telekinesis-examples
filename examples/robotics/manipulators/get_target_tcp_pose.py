"""
Logs the controller-commanded target TCP pose.

Supports Universal Robots (UR), Epson, virtual, and Isaac Sim.

Usage:
    python get_target_tcp_pose.py [--ip <ROBOT_IP>] [--prim_path <PRIM_PATH>]
    python get_target_tcp_pose.py --save-rrd get_target_tcp_pose.rrd
"""

import argparse

import rerun as rr
from loguru import logger

from telekinesis.synapse.robots.manipulators import universal_robots


def init_rerun(app_id: str, save_rrd: str | None) -> "rr.RecordingStream":
    """Start a Rerun recording, live in the viewer or saved to an .rrd file."""
    rr.init(app_id, spawn=save_rrd is None)
    recording = rr.get_global_data_recording()
    if save_rrd:
        recording.save(save_rrd)
    return recording


def main(ip: str | None, prim_path: str | None, save_rrd: str | None) -> None:
    """Log the controller-commanded target TCP pose."""

    #===================== Start Rerun ==========================================
    recording = init_rerun("telekinesis_synapse_get_target_tcp_pose", save_rrd)

    #===================== Create Robot ==========================================
    robot = universal_robots.UniversalRobotsUR10E(name='UR10e')

    try:
        #===================== Connect Robot ==========================================
        if ip:
            robot.connect(ip=ip)
        elif prim_path:
            robot.connect(simulation_prim_path=prim_path)
            robot.set_joint_positions(robot.default_joint_configuration)

        # ==================== Run Skill ============================================
        target_tcp_pose = robot.get_target_tcp_pose()
        logger.success(f"target_tcp_pose [m, deg]: {target_tcp_pose}")

        # ==================== Visualization (Optional) =============================
        # The robot is drawn once, the target TCP pose is marked at the TCP, and its values
        # are listed beside the robot.
        robot.visualize_rerun(recording_stream=recording, live=False)
        rr.log("/target_tcp_pose/tcp", rr.Points3D([target_tcp_pose[:3]], radii=0.02, colors=[[255, 200, 0]]))
        labels = [
            f"x, y, z [m]: {[round(v, 3) for v in target_tcp_pose[:3]]}",
            f"rx, ry, rz [deg]: {[round(v, 1) for v in target_tcp_pose[3:]]}",
        ]
        label_positions = [[-0.5, 0.0, 1.1 - 0.1 * i] for i in range(len(labels))]
        rr.log("/target_tcp_pose", rr.Points3D(label_positions, labels=labels, radii=0.005))
    except (ConnectionError, OSError) as e:
        logger.error(f"Error occurred: {e}")
    finally:
        robot.disconnect()
        robot.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Read target TCP pose Synapse example")
    parser.add_argument("--ip", type=str, default=None,
                         help="UR robot IP address for real hardware, e.g. 192.168.1.100")
    parser.add_argument("--prim_path", type=str, default=None,
                         help='Isaac Sim articulation prim path, e.g. "/World/ur10e"')
    parser.add_argument("--save-rrd", type=str, default=None,
                         help="Save the Rerun recording to this .rrd file instead of opening the viewer")
    args = parser.parse_args()

    main(ip=args.ip, prim_path=args.prim_path, save_rrd=args.save_rrd)
