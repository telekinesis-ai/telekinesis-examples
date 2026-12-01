"""
Recovers a Robot controller after automatic motor-on was rejected.

Supports Universal Robots (UR), Epson, and Dobot.

Usage:
    python reset_controller.py [--ip <ROBOT_IP>]
    python reset_controller.py --save-rrd reset_controller.rrd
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
    """Reset Epson and turn motors on after the physical cause is cleared."""

    #===================== Start Rerun ==========================================
    recording = init_rerun("telekinesis_synapse_reset_controller", save_rrd)

    #===================== Create Robot ==========================================
    robot = universal_robots.UniversalRobotsUR10E(name='UR10e')

    try:
        #===================== Connect Robot ==========================================
        if ip:
            robot.connect(ip=ip)

        # ==================== Run Skill ============================================
        status = robot.get_status()
        if status.controller is not None and not status.controller.motors_on:
            logger.warning(
                "Motors are off. Release any physical E-stop or safeguard before "
                "continuing with controller reset."
            )
            robot.reset_controller()
            logger.success("Controller reset and motors turned on.")
        else:
            logger.success("Controller connected with motors already on; no reset required.")

        # ==================== Visualization (Optional) =============================
        # The robot is drawn once, with the controller status the skill checked labelled at the TCP.
        robot.visualize_rerun(recording_stream=recording, live=False)
        reset_required = status.controller is not None and not status.controller.motors_on
        tcp_position = robot.get_cartesian_pose()[:3]
        label_position = [tcp_position[0], tcp_position[1], tcp_position[2] + 0.15]  # above the tool
        rr.log("/readings/controller", rr.Points3D(
            [label_position], radii=0.015, show_labels=True,
            labels=[f"connected={status.connected}, controller={status.controller}, reset required: {reset_required}"]))
    except (ConnectionError, OSError) as e:
        logger.error(f"Error occurred: {e}")
    finally:
        robot.disconnect()
        robot.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Reset an Epson controller Synapse example")
    parser.add_argument("--ip", type=str, default=None,
                         help="Epson controller IP address for real hardware, e.g. 192.168.0.1")
    parser.add_argument("--save-rrd", type=str, default=None,
                         help="Save the Rerun recording to this .rrd file instead of opening the viewer")
    args = parser.parse_args()

    main(ip=args.ip, save_rrd=args.save_rrd)
