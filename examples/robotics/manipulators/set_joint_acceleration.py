"""
Set the default joint acceleration, then make a joint move that uses it.

Supports Universal Robots (UR), Epson, virtual, and Isaac Sim.

Usage:
    python set_joint_acceleration.py [--ip <ROBOT_IP>] [--prim_path <PRIM_PATH>]
    python set_joint_acceleration.py --save-rrd set_joint_acceleration.rrd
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
    """Set the default joint acceleration and move with it."""

    #===================== Start Rerun ==========================================
    recording = init_rerun("telekinesis_synapse_set_joint_acceleration", save_rrd)

    #===================== Create Robot ==========================================
    robot = universal_robots.UniversalRobotsUR10E(name='UR10e')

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

        # ==================== Run Skill ============================================
        # Joint acceleration [deg/s^2] for joint moves called without one
        robot.set_joint_acceleration(acceleration=40)
        logger.info("Default joint acceleration set to 40 deg/s^2.")

        #===================== Move With Defaults ==========================================
        start_position = robot.get_cartesian_pose()[:3]
        target_joint_positions = list(robot.get_joint_positions())
        target_joint_positions[0] += 20  # +20 deg on joint 0

        # Called without speed/acceleration, so the defaults set above are used
        robot.set_joint_positions(joint_positions=target_joint_positions)
        logger.success(f"Moved to target joint positions: {target_joint_positions}")

        # ==================== Visualization of the Result (Optional) ===============
        # The TCP before and after the move, joined by a line.
        robot.visualize_rerun(recording_stream=recording, live=False)  # redraw at the final pose
        end_position = robot.get_cartesian_pose()[:3]
        rr.log("/move/path", rr.LineStrips3D([[start_position, end_position]], radii=0.004))
        rr.log("/move/waypoints", rr.Points3D(
            [start_position, end_position], radii=0.015, show_labels=True,
            labels=["TCP at start", "TCP after move (acceleration 40 deg/s^2, joint 0 +20 deg)"]))
    except (ConnectionError, OSError) as e:
        logger.error(f"Error occurred: {e}")
    finally:
        robot.disconnect()
        robot.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Set the default joint acceleration and move with it.")
    parser.add_argument("--ip", type=str, default=None,
                         help="UR robot IP address for real hardware, e.g. 192.168.1.100")
    parser.add_argument("--prim_path", type=str, default=None,
                         help='Isaac Sim articulation prim path, e.g. "/World/ur10e"')
    parser.add_argument("--save-rrd", type=str, default=None,
                         help="Save the Rerun recording to this .rrd file instead of opening the viewer")
    args = parser.parse_args()

    main(ip=args.ip, prim_path=args.prim_path, save_rrd=args.save_rrd)
