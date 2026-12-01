"""
Logs a normalized Robot controller status snapshot.

Supports Epson, Universal Robots (UR), and Dobot.

Usage:
    python get_status.py [--ip <ROBOT_IP>]
    python get_status.py --save-rrd get_status.rrd
"""

import argparse

import rerun as rr
from loguru import logger

from telekinesis.synapse.robots.manipulators import epson


def init_rerun(app_id: str, save_rrd: str | None) -> "rr.RecordingStream":
    """Start a Rerun recording, live in the viewer or saved to an .rrd file."""
    rr.init(app_id, spawn=save_rrd is None)
    recording = rr.get_global_data_recording()
    if save_rrd:
        recording.save(save_rrd)
    return recording


def main(ip: str | None, save_rrd: str | None) -> None:
    """Log the current normalized Epson controller status."""

    #===================== Start Rerun ==========================================
    recording = init_rerun("telekinesis_synapse_get_status", save_rrd)

    #===================== Create Robot ==========================================
    robot = epson.EpsonCX4A601S(name='EpsonCX4A601S')

    try:
        #===================== Connect Robot ==========================================
        if ip:
            robot.connect(ip=ip)

        # ==================== Run Skill ============================================
        status = robot.get_status()
        logger.success(f"status: {status}")

        # ==================== Visualization (Optional) =============================
        # The robot is drawn once, and the controller status is listed beside it.
        robot.visualize_rerun(recording_stream=recording, live=False)
        labels = [
            f"communication_interface: {status.communication_interface.value}",
            f"connected: {status.connected}",
            f"controller: {status.controller}",
        ]
        label_positions = [[0.0, -0.5, 0.8 - 0.1 * i] for i in range(len(labels))]
        rr.log("/status", rr.Points3D(label_positions, labels=labels, radii=0.005))
    except (ConnectionError, OSError) as e:
        logger.error(f"Error occurred: {e}")
    finally:
        robot.disconnect()
        robot.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Read normalized Epson status Synapse example")
    parser.add_argument("--ip", type=str, default=None,
                         help="Epson controller IP address for real hardware, e.g. 192.168.0.1")
    parser.add_argument("--save-rrd", type=str, default=None,
                         help="Save the Rerun recording to this .rrd file instead of opening the viewer")
    args = parser.parse_args()

    main(ip=args.ip, save_rrd=args.save_rrd)
