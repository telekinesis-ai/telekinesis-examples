"""
Reads the active TCP's offset from the robot's default TCP.

Supports Universal Robots (UR), Epson, virtual, and Isaac Sim.

Usage:
    python get_active_tcp_transform.py [--ip <ROBOT_IP>] [--prim_path <PRIM_PATH>]
    python get_active_tcp_transform.py --save-rrd get_active_tcp_transform.rrd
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
    """Add a TCP, make it active and read its transform."""

    #===================== Start Rerun ==========================================
    recording = init_rerun("telekinesis_synapse_get_active_tcp_transform", save_rrd)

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
        logger.info(f"Active TCP: {robot.active_tcp}"
                    f" \nActive TCP transform: {robot.get_active_tcp_transform()}")

        # A TCP 15 cm along the tool Z axis [x, y, z, rx, ry, rz] (m, deg)
        robot.add_tcp(name="tool_tip", transform=[0, 0, 0.15, 0, 0, 0], set_active=True)
        logger.success(f"Active TCP: {robot.active_tcp}"
                       f" \nActive TCP transform: {robot.get_active_tcp_transform()}")

        # ==================== Visualization (Optional) =============================
        # The robot is drawn once with its TCP frames, and the active TCP is listed beside it.
        robot.visualize_rerun(recording_stream=recording, live=False)
        labels = [
            f"active_tcp: {robot.active_tcp}",
            f"transform [m, deg]: {[round(float(v), 3) for v in robot.get_active_tcp_transform()]}",
        ]
        label_positions = [[-0.5, 0.0, 1.1 - 0.1 * i] for i in range(len(labels))]
        rr.log("/active_tcp", rr.Points3D(label_positions, labels=labels, radii=0.005))
    except (ConnectionError, OSError) as e:
        logger.error(f"Error occurred: {e}")
    finally:
        robot.disconnect()
        robot.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Read the active TCP transform")
    parser.add_argument("--ip", type=str, default=None,
                         help="UR robot IP address for real hardware, e.g. 192.168.1.100")
    parser.add_argument("--prim_path", type=str, default=None,
                         help='Isaac Sim articulation prim path, e.g. "/World/ur10e"')
    parser.add_argument("--save-rrd", type=str, default=None,
                         help="Save the Rerun recording to this .rrd file instead of opening the viewer")
    args = parser.parse_args()

    main(ip=args.ip, prim_path=args.prim_path, save_rrd=args.save_rrd)
