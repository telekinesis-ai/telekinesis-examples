"""
Read when a trajectory counts as having a joint jump.

Supports virtual and Isaac Sim. On real hardware the robot controller applies its own limits.

Usage:
    python get_jump_threshold.py [--prim_path <PRIM_PATH>]
    python get_jump_threshold.py --save-rrd get_jump_threshold.rrd
"""

import argparse

import rerun as rr
from loguru import logger

from telekinesis.synapse.robots.manipulators import universal_robots


def main(prim_path: str | None, save_rrd: str | None) -> None:
    """Log the robot's jump threshold."""

    #===================== Start Rerun ==========================================
    # Live in the viewer, or saved to an .rrd file with --save-rrd
    rr.init("telekinesis_synapse_get_jump_threshold", spawn=save_rrd is None)
    recording = rr.get_global_data_recording()
    if save_rrd:
        recording.save(save_rrd)

    #===================== Create Robot ==========================================
    robot = universal_robots.UniversalRobotsUR10E(name='UR10e')

    try:
        #===================== Connect Robot ==========================================
        if prim_path:
            robot.connect(simulation_prim_path=prim_path)
            robot.set_joint_positions(robot.default_joint_configuration)

        # ==================== Run Skill ============================================
        # None for a limit that is not set; all None when jump detection is off
        jump_threshold = robot.get_jump_threshold()
        logger.success(f"Jump threshold: {jump_threshold}")

        # ==================== Visualization (Optional) =============================
        # The robot is drawn once, and the jump threshold is listed beside it.
        robot.visualize_rerun(recording_stream=recording, live=False)
        labels = [
            f"max_step_deg: {jump_threshold['max_step_deg']}",
            f"max_step_m: {jump_threshold['max_step_m']}",
            f"relative_factor: {jump_threshold['relative_factor']}",
        ]
        label_positions = [[-0.5, 0.0, 1.1 - 0.1 * i] for i in range(len(labels))]
        rr.log("/jump_threshold/values", rr.Points3D(label_positions, labels=labels, radii=0.005))
    except (ConnectionError, OSError) as e:
        logger.error(f"Error occurred: {e}")
    finally:
        robot.disconnect()
        robot.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Get jump threshold Synapse example")
    parser.add_argument("--prim_path", type=str, default=None,
                         help='Isaac Sim articulation prim path, e.g. "/World/ur10e"')
    parser.add_argument("--save-rrd", type=str, default=None,
                         help="Save the Rerun recording to this .rrd file instead of opening the viewer")
    args = parser.parse_args()

    main(prim_path=args.prim_path, save_rrd=args.save_rrd)
