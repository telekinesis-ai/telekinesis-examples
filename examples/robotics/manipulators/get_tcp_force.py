"""
Logs the live generalized force/torque at the TCP.

Supports Universal Robots (UR), Epson, virtual, and Isaac Sim.

Usage:
    python get_tcp_force.py [--ip <ROBOT_IP>] [--prim_path <PRIM_PATH>]
    python get_tcp_force.py --save-rrd get_tcp_force.rrd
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
    """Log the live TCP force/torque [N, N·m]."""

    #===================== Start Rerun ==========================================
    recording = init_rerun("telekinesis_synapse_get_tcp_force", save_rrd)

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
        tcp_force = robot.get_tcp_force()
        logger.success(f"tcp_force [N, N·m]: {tcp_force}")

        # ==================== Visualization (Optional) =============================
        # The robot and its TCP frame are drawn once, with the returned wrench labelled at the TCP.
        robot.visualize_rerun(recording_stream=recording, live=False)
        tcp_position = robot.get_cartesian_pose()[:3]
        label_position = [tcp_position[0], tcp_position[1], tcp_position[2] + 0.15]  # above the tool
        rr.log("/readings/tcp_force", rr.Points3D(
            [label_position], radii=0.015, labels=[f"tcp_force [N, N·m]: {tcp_force}"], show_labels=True))
    except (ConnectionError, OSError) as e:
        logger.error(f"Error occurred: {e}")
    finally:
        robot.disconnect()
        robot.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Read TCP force Synapse example")
    parser.add_argument("--ip", type=str, default=None,
                         help="UR robot IP address for real hardware, e.g. 192.168.1.100")
    parser.add_argument("--prim_path", type=str, default=None,
                         help='Isaac Sim articulation prim path, e.g. "/World/ur10e"')
    parser.add_argument("--save-rrd", type=str, default=None,
                         help="Save the Rerun recording to this .rrd file instead of opening the viewer")
    args = parser.parse_args()

    main(ip=args.ip, prim_path=args.prim_path, save_rrd=args.save_rrd)
