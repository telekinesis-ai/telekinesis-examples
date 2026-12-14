"""
Checks whether the TCP force is a measurement before acting on it.

Supports Universal Robots (UR), virtual, and Isaac Sim. Only a connected UR measures the force:
virtual and Isaac Sim report no measurement.

Usage:
    python is_tcp_force_valid.py [--ip <ROBOT_IP>] [--prim_path <PRIM_PATH>]
    python is_tcp_force_valid.py --save-rrd is_tcp_force_valid.rrd
"""

import argparse

import rerun as rr
from loguru import logger

from telekinesis.synapse.robots.manipulators import universal_robots


def main(ip: str | None, prim_path: str | None, save_rrd: str | None) -> None:
    """Log the TCP force [N, N·m] only when it is a measurement."""

    #===================== Start Rerun ==========================================
    # Live in the viewer, or saved to an .rrd file with --save-rrd
    rr.init("telekinesis_synapse_is_tcp_force_valid", spawn=save_rrd is None)
    recording = rr.get_global_data_recording()
    if save_rrd:
        recording.save(save_rrd)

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
        # False offline, in Isaac Sim, after the connection is lost, or for a broken reading:
        # get_tcp_force() then returns zeros, which are no measurement
        tcp_force_valid = robot.is_tcp_force_valid()
        if tcp_force_valid:
            reading = f"tcp_force [N, N·m]: {robot.get_tcp_force()}"
            logger.success(reading)
        else:
            reading = "tcp_force: no measurement"
            logger.warning(reading)

        # ==================== Visualization (Optional) =============================
        # The robot and its TCP frame are drawn once, with the reading labelled at the TCP.
        robot.visualize_rerun(recording_stream=recording, live=False)
        tcp_position = robot.get_cartesian_pose()[:3]
        label_position = [tcp_position[0], tcp_position[1], tcp_position[2] + 0.15]  # above the tool
        rr.log("/readings/tcp_force", rr.Points3D(
            [label_position], radii=0.015, labels=[reading], show_labels=True))
    except (ConnectionError, OSError) as e:
        logger.error(f"Error occurred: {e}")
    finally:
        robot.disconnect()
        robot.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check TCP force validity Synapse example")
    parser.add_argument("--ip", type=str, default=None,
                         help="UR robot IP address for real hardware, e.g. 192.168.1.100")
    parser.add_argument("--prim_path", type=str, default=None,
                         help='Isaac Sim articulation prim path, e.g. "/World/ur10e"')
    parser.add_argument("--save-rrd", type=str, default=None,
                         help="Save the Rerun recording to this .rrd file instead of opening the viewer")
    args = parser.parse_args()

    main(ip=args.ip, prim_path=args.prim_path, save_rrd=args.save_rrd)
