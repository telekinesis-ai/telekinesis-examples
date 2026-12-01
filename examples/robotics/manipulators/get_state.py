"""
Logs the full live robot state dictionary.

Supports Universal Robots (UR), Epson, virtual, and Isaac Sim.

Usage:
    python get_state.py [--ip <ROBOT_IP>] [--prim_path <PRIM_PATH>]
    python get_state.py --save-rrd get_state.rrd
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
    """Log the full live robot state dictionary."""

    #===================== Start Rerun ==========================================
    recording = init_rerun("telekinesis_synapse_get_state", save_rrd)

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
        state = robot.get_state()
        for key, value in state.items():
            logger.success(f"{key}: {value}")

        # ==================== Visualization (Optional) =============================
        # The robot is drawn once, and every entry of the state is listed beside it.
        robot.visualize_rerun(recording_stream=recording, live=False)
        labels = [
            f"{key}: {[round(v, 3) for v in value] if isinstance(value, list) else value}"
            for key, value in state.items()
        ]
        label_positions = [[-1.0, 0.0, 1.3 - 0.1 * i] for i in range(len(labels))]
        rr.log("/state", rr.Points3D(label_positions, labels=labels, radii=0.005))
    except (ConnectionError, OSError) as e:
        logger.error(f"Error occurred: {e}")
    finally:
        robot.disconnect()
        robot.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Read full robot state Synapse example")
    parser.add_argument("--ip", type=str, default=None,
                         help="UR robot IP address for real hardware, e.g. 192.168.1.100")
    parser.add_argument("--prim_path", type=str, default=None,
                         help='Isaac Sim articulation prim path, e.g. "/World/ur10e"')
    parser.add_argument("--save-rrd", type=str, default=None,
                         help="Save the Rerun recording to this .rrd file instead of opening the viewer")
    args = parser.parse_args()

    main(ip=args.ip, prim_path=args.prim_path, save_rrd=args.save_rrd)
