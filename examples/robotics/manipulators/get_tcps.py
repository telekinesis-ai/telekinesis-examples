"""
Reads all registered TCP frames and reports the active TCP.

Supports Universal Robots (UR), Epson, virtual, and Isaac Sim.

Usage:
    python get_tcps.py [--ip <ROBOT_IP>] [--prim_path <PRIM_PATH>]
    python get_tcps.py --save-rrd get_tcps.rrd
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
    """Read all registered TCPs from the robot and report the active TCP."""

    #===================== Start Rerun ==========================================
    recording = init_rerun("telekinesis_synapse_get_tcps", save_rrd)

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
        tcps = robot.get_tcps()
        logger.info(f"Registered TCPs: {tcps}")

        logger.info(f"Active TCP: {robot.active_tcp}"
                    f" \nActive TCP transform: {robot.get_active_tcp_transform()}"
                    f" \n TCP pose: {robot.get_cartesian_pose()}")

        # ==================== Visualization (Optional) =============================
        # The robot and its TCP frames are drawn once, with the active TCP and its pose labelled.
        robot.visualize_rerun(recording_stream=recording, live=False)
        tcp_pose = [round(float(v), 3) for v in robot.get_cartesian_pose()]
        rr.log("/readings/active_tcp", rr.Points3D(
            [[tcp_pose[0], tcp_pose[1], tcp_pose[2] + 0.15]], radii=0.015,
            labels=[f"Active TCP: {robot.active_tcp}, TCP pose [m, deg]: {tcp_pose}"], show_labels=True))
    except (ConnectionError, OSError) as e:
        logger.error(f"Error occurred: {e}")
    finally:
        robot.disconnect()
        robot.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="List all registered TCPs on the robot")
    parser.add_argument("--ip", type=str, default=None,
                         help="UR robot IP address for real hardware, e.g. 192.168.1.100")
    parser.add_argument("--prim_path", type=str, default=None,
                         help='Isaac Sim articulation prim path, e.g. "/World/ur10e"')
    parser.add_argument("--save-rrd", type=str, default=None,
                         help="Save the Rerun recording to this .rrd file instead of opening the viewer")
    args = parser.parse_args()

    main(ip=args.ip, prim_path=args.prim_path, save_rrd=args.save_rrd)
