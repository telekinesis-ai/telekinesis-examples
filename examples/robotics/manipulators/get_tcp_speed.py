"""
Logs the live TCP velocity.

Supports Universal Robots (UR), Epson, virtual, and Isaac Sim.

Usage:
    python get_tcp_speed.py [--ip <ROBOT_IP>] [--prim_path <PRIM_PATH>]
    python get_tcp_speed.py --save-rrd get_tcp_speed.rrd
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
    """Log the live TCP speed [m/s, deg/s]."""

    #===================== Start Rerun ==========================================
    recording = init_rerun("telekinesis_synapse_get_tcp_speed", save_rrd)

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
        tcp_speed = robot.get_tcp_speed()
        logger.success(f"tcp_speed [m/s, deg/s]: {tcp_speed}")

        # ==================== Visualization (Optional) =============================
        # The robot and its TCP frame are drawn once, with the returned speed labelled at the TCP.
        robot.visualize_rerun(recording_stream=recording, live=False)
        tcp_position = robot.get_cartesian_pose()[:3]
        label_position = [tcp_position[0], tcp_position[1], tcp_position[2] + 0.15]  # above the tool
        rr.log("/readings/tcp_speed", rr.Points3D(
            [label_position], radii=0.015, labels=[f"tcp_speed [m/s, deg/s]: {tcp_speed}"], show_labels=True))
    except (ConnectionError, OSError) as e:
        logger.error(f"Error occurred: {e}")
    finally:
        robot.disconnect()
        robot.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Read TCP speed Synapse example")
    parser.add_argument("--ip", type=str, default=None,
                         help="UR robot IP address for real hardware, e.g. 192.168.1.100")
    parser.add_argument("--prim_path", type=str, default=None,
                         help='Isaac Sim articulation prim path, e.g. "/World/ur10e"')
    parser.add_argument("--save-rrd", type=str, default=None,
                         help="Save the Rerun recording to this .rrd file instead of opening the viewer")
    args = parser.parse_args()

    main(ip=args.ip, prim_path=args.prim_path, save_rrd=args.save_rrd)
