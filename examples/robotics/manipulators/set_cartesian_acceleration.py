"""
Set the default Cartesian acceleration, then make a Cartesian move that uses it.

Supports Universal Robots (UR), Epson, virtual, and Isaac Sim.

Usage:
    python set_cartesian_acceleration.py [--ip <ROBOT_IP>] [--prim_path <PRIM_PATH>]
    python set_cartesian_acceleration.py --save-rrd set_cartesian_acceleration.rrd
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
    """Set the default Cartesian acceleration and move with it."""

    #===================== Start Rerun ==========================================
    recording = init_rerun("telekinesis_synapse_set_cartesian_acceleration", save_rrd)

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
        # TCP linear acceleration [m/s^2] for Cartesian moves called without one
        robot.set_cartesian_acceleration(acceleration=0.3)
        logger.info("Default Cartesian acceleration set to 0.3 m/s^2.")

        #===================== Move With Defaults ==========================================
        target_cartesian_pose = robot.get_cartesian_pose().copy()
        start_position = target_cartesian_pose[:3].copy()
        target_cartesian_pose[2] += 0.1  # Move 10 cm up in Z

        # Called without speed/acceleration, so the defaults set above are used
        robot.set_cartesian_pose(cartesian_pose=target_cartesian_pose)
        logger.success(f"Moved to target Cartesian pose: {target_cartesian_pose}")

        # ==================== Visualization of the Result (Optional) ===============
        # The start and target TCP positions, joined by a line.
        robot.visualize_rerun(recording_stream=recording, live=False)  # redraw at the final pose
        rr.log("/move/path", rr.LineStrips3D([[start_position, target_cartesian_pose[:3]]], radii=0.004))
        rr.log("/move/waypoints", rr.Points3D(
            [start_position, target_cartesian_pose[:3]], radii=0.015, show_labels=True,
            labels=["start", "target (acceleration 0.3 m/s^2)"]))
    except (ConnectionError, OSError) as e:
        logger.error(f"Error occurred: {e}")
    finally:
        robot.disconnect()
        robot.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Set the default Cartesian acceleration and move with it.")
    parser.add_argument("--ip", type=str, default=None,
                         help="UR robot IP address for real hardware, e.g. 192.168.1.100")
    parser.add_argument("--prim_path", type=str, default=None,
                         help='Isaac Sim articulation prim path, e.g. "/World/ur10e"')
    parser.add_argument("--save-rrd", type=str, default=None,
                         help="Save the Rerun recording to this .rrd file instead of opening the viewer")
    args = parser.parse_args()

    main(ip=args.ip, prim_path=args.prim_path, save_rrd=args.save_rrd)
