"""
Reports the robot controller's health as ok, pause, or error.

Supports Universal Robots (UR) and Epson.

Usage:
    python check_health.py [--ip <ROBOT_IP>]
    python check_health.py --save-rrd check_health.rrd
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


def main(ip: str | None, save_rrd: str | None) -> None:
    """Check the controller health and log its state, cause and message."""

    #===================== Start Rerun ==========================================
    recording = init_rerun("telekinesis_synapse_check_health", save_rrd)

    #===================== Create Robot ==========================================
    robot = universal_robots.UniversalRobotsUR10E(name='UR10e')

    try:
        #===================== Connect Robot ==========================================
        if ip:
            robot.connect(ip=ip)

        # ==================== Run Skill ============================================
        # Without a real controller the health is "error" with cause "status_unavailable"
        health = robot.check_health()
        logger.success(f"Health: state={health.state!r}, cause={health.cause!r}, "
                       f"message={health.message!r}")

        # ==================== Visualization (Optional) =============================
        # The robot is drawn once, and the health report is listed beside it.
        robot.visualize_rerun(recording_stream=recording, live=False)
        labels = [f"state: {health.state}", f"cause: {health.cause}", f"message: {health.message}"]
        label_positions = [[-0.5, 0.0, 1.1 - 0.1 * i] for i in range(len(labels))]
        rr.log("/health", rr.Points3D(label_positions, labels=labels, radii=0.005))
    except (ConnectionError, OSError) as e:
        logger.error(f"Error occurred: {e}")
    finally:
        robot.disconnect()
        robot.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check robot controller health Synapse example")
    parser.add_argument("--ip", type=str, default=None,
                         help="UR robot IP address for real hardware, e.g. 192.168.1.100")
    parser.add_argument("--save-rrd", type=str, default=None,
                         help="Save the Rerun recording to this .rrd file instead of opening the viewer")
    args = parser.parse_args()

    main(ip=args.ip, save_rrd=args.save_rrd)
