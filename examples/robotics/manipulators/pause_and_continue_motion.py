"""
Start an asynchronous joint move, pause it mid-motion, then continue it.

Supports Epson, Dobot, virtual, and Isaac Sim.

Usage:
    python pause_and_continue_motion.py [--ip <ROBOT_IP>] [--prim_path <PRIM_PATH>]
    python pause_and_continue_motion.py --save-rrd pause_and_continue_motion.rrd
"""

import argparse
import time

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


def main(ip: str | None, prim_path: str | None, save_rrd: str | None) -> None:
    """Start an async joint move, pause it with pause_motion and resume it with continue_motion."""

    #===================== Start Rerun ==========================================
    recording = init_rerun("telekinesis_synapse_pause_and_continue_motion", save_rrd)

    #===================== Create Robot ==========================================
    robot = epson.EpsonCX4A601S(name='EpsonCX4A601S')

    # ==================== Visualization (Optional) =============================
    # Live: subscribes to the robot's state topic and redraws as it moves.
    robot.visualize_rerun(recording_stream=recording, live=True)

    try:
        #===================== Connect Robot ==========================================
        if ip:
            robot.connect(ip=ip)
        elif prim_path:
            robot.connect(simulation_prim_path=prim_path)
            robot.set_joint_positions(robot.default_joint_configuration)

        #===================== Prepare Target ==========================================
        target_joint_positions = list(robot.get_joint_positions())
        target_joint_positions[0] += 30  # Asynchronous +30 deg move on joint 0

        robot.set_joint_positions(
            joint_positions=target_joint_positions,
            speed=20,
            acceleration=40,
            asynchronous=True,
        )

        # ==================== Run Skill ============================================
        # Let the move run briefly, then pause it without discarding the remaining path
        time.sleep(0.5)
        robot.pause_motion()
        logger.info(f"Paused at joint positions: {robot.get_joint_positions()}")
        paused_position = robot.get_cartesian_pose()[:3]

        time.sleep(2.0)

        # Confirm the cell is safe before continuing on real hardware
        robot.continue_motion()
        logger.info("Continued motion.")

        # Give the remaining path time to finish
        time.sleep(3.0)
        logger.success(f"Final joint positions: {robot.get_joint_positions()}")

        # ==================== Visualization of the Result (Optional) ===============
        # The TCP where the motion was paused and where it finished, joined by a line, with the robot redrawn at its final pose.
        robot.visualize_rerun(recording_stream=recording, live=False)  # redraw at the final pose
        final_position = robot.get_cartesian_pose()[:3]
        rr.log("/motion/path", rr.LineStrips3D([[paused_position, final_position]], radii=0.004))
        rr.log("/motion/waypoints", rr.Points3D(
            [paused_position, final_position], radii=0.015, colors=[255, 200, 0]))
        # Labels sit on separate points, offset above the paused TCP and below the final TCP, so they do not cover the markers.
        label_offset = [0.0, 0.0, 0.06]
        rr.log("/motion/labels", rr.Points3D(
            [[p + o for p, o in zip(paused_position, label_offset)],
             [p - o for p, o in zip(final_position, label_offset)]],
            radii=0.001, colors=[255, 200, 0], show_labels=True, labels=["paused", "final"]))
    except (ConnectionError, OSError) as e:
        logger.error(f"Error occurred: {e}")
    finally:
        robot.disconnect()
        robot.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pause and continue an asynchronous motion")
    parser.add_argument("--ip", type=str, default=None,
                         help="Epson controller IP address for real hardware, e.g. 192.168.0.1")
    parser.add_argument("--prim_path", type=str, default=None,
                         help='Isaac Sim articulation prim path, e.g. "/World/epson_cx4a601s"')
    parser.add_argument("--save-rrd", type=str, default=None,
                         help="Save the Rerun recording to this .rrd file instead of opening the viewer")
    args = parser.parse_args()

    main(ip=args.ip, prim_path=args.prim_path, save_rrd=args.save_rrd)
