"""
Restrict the TCP to an axis-aligned cuboid, then try moves inside and outside it.

Supports Epson, virtual, and Isaac Sim.

Usage:
    python add_safety_cuboid.py [--ip <ROBOT_IP>] [--prim_path <PRIM_PATH>]
    python add_safety_cuboid.py --save-rrd add_safety_cuboid.rrd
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


def main(ip: str | None, prim_path: str | None, save_rrd: str | None) -> None:
    """Add a safety cuboid around the current TCP and check that moves outside it are rejected."""

    #===================== Start Rerun ==========================================
    recording = init_rerun("telekinesis_synapse_add_safety_cuboid", save_rrd)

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

        # ==================== Run Skill ============================================
        # Allowed TCP workspace: a 10 cm cube centred on the current TCP position [m]
        x, y, z = robot.get_cartesian_pose()[:3]
        min_corner = [x - 0.05, y - 0.05, z - 0.05]
        max_corner = [x + 0.05, y + 0.05, z + 0.05]
        robot.add_safety_cuboid(min_corner=min_corner, max_corner=max_corner)
        logger.info(f"Safety cuboid set: min={min_corner}, max={max_corner}")

        # A move that stays inside the cuboid is executed
        inside_pose = robot.get_cartesian_pose().copy()
        inside_pose[2] += 0.03
        robot.set_cartesian_pose(cartesian_pose=inside_pose, speed=0.1, acceleration=0.5)
        logger.success(f"Moved inside the cuboid to: {inside_pose}")

        # A move that leaves the cuboid is rejected. From the default joint configuration this
        # target is within the arm's reach, so the cuboid rejects it, not inverse kinematics.
        outside_pose = robot.get_cartesian_pose().copy()
        outside_pose[2] += 0.06
        try:
            robot.set_cartesian_pose(cartesian_pose=outside_pose, speed=0.1, acceleration=0.5)
            logger.warning(f"Move outside the cuboid was not rejected: {outside_pose}")
        except (ValueError, RuntimeError) as e:
            logger.success(f"Move outside the cuboid rejected: {e}")

        # ==================== Visualization (Optional) =============================
        # The robot keeps drawing live. The safety cuboid is drawn as a box, the move inside
        # it in green and the rejected move outside it in red.
        centre = [(lo + hi) / 2 for lo, hi in zip(min_corner, max_corner)]
        half_size = [(hi - lo) / 2 for lo, hi in zip(min_corner, max_corner)]
        rr.log("/safety_cuboid", rr.Boxes3D(centers=[centre], half_sizes=[half_size],
                                            colors=[[255, 200, 0]]))
        rr.log("/safety_cuboid/inside_pose", rr.Points3D([inside_pose[:3]], radii=0.01,
                                                          colors=[[0, 200, 0]], labels=["inside: executed"]))
        rr.log("/safety_cuboid/outside_pose", rr.Points3D([outside_pose[:3]], radii=0.01,
                                                           colors=[[220, 0, 0]], labels=["outside: rejected"]))
    except (ConnectionError, OSError) as e:
        logger.error(f"Error occurred: {e}")
    finally:
        robot.disconnect()
        robot.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Restrict the TCP workspace with a safety cuboid")
    parser.add_argument("--ip", type=str, default=None,
                         help="Epson controller IP address for real hardware, e.g. 192.168.0.1")
    parser.add_argument("--prim_path", type=str, default=None,
                         help='Isaac Sim articulation prim path, e.g. "/World/epson_cx4a601s"')
    parser.add_argument("--save-rrd", type=str, default=None,
                         help="Save the Rerun recording to this .rrd file instead of opening the viewer")
    args = parser.parse_args()

    main(ip=args.ip, prim_path=args.prim_path, save_rrd=args.save_rrd)
