"""
Attach every supported parallel gripper to a manipulator in turn and visualize
the result.

Supports Universal Robots (UR), Epson, and virtual.

Usage:
    python attach_and_visualize_all_tools_supported.py
    python attach_and_visualize_all_tools_supported.py --save-rrd attach_and_visualize_all_tools_supported.rrd
"""

import argparse
import time

import rerun as rr
from loguru import logger

from telekinesis.synapse.robots.manipulators import universal_robots
from telekinesis.synapse.tools.parallel_grippers import robotiq, onrobot, schunk
from telekinesis.synapse.tools.suction_grippers import piab

# Every parallel gripper model the SDK ships, keyed by short name.
_GRIPPERS = {
    "2f85":    robotiq.Robotiq2F85,
    "2f140":   robotiq.Robotiq2F140,
    "hande":   robotiq.RobotiqHandE,
    "rg6":     onrobot.OnRobotRG6,
    "rg2":     onrobot.OnRobotRG2,
    "egu50":   schunk.SchunkEGU50,
    "egu60":   schunk.SchunkEGU60,
    "egp":     schunk.SchunkEGP,
    "pznplus": schunk.SchunkPZNPlus,
    "pzv64":   schunk.SchunkPZV64,
    "piabpicobot": piab.PiabPiCobotElectric,
}

# Pause between grippers, so each one is visible in the viewer before the
# next replaces it.
DELAY_BETWEEN_TOOLS_S = 1.0


def init_rerun(app_id: str, save_rrd: str | None) -> "rr.RecordingStream":
    """Start a Rerun recording, live in the viewer or saved to an .rrd file."""
    rr.init(app_id, spawn=save_rrd is None)
    recording = rr.get_global_data_recording()
    if save_rrd:
        recording.save(save_rrd)
    return recording


def main(save_rrd: str | None) -> None:
    """Attaches each supported parallel gripper to a UR10e and visualizes it."""

    #===================== Start Rerun ==========================================
    recording = init_rerun("telekinesis_synapse_attach_and_visualize_all_tools_supported", save_rrd)

    #===================== Create Robot =========================================
    robot = universal_robots.UniversalRobotsUR10E(name='UR10e')

    # ==================== Visualization (Optional) =============================
    robot.visualize_rerun(recording_stream=recording, live=True)

    # ==================== Run Skill ============================================
    # Move the robot to an end-effector-down orientation
    robot.set_joint_positions([180, -90, 90, -90, -90, 0])

    # Attach and visualize each supported tool in turn
    for name, gripper_cls in _GRIPPERS.items():
        gripper = gripper_cls()

        # A tool whose URDF failed to load has no model, so it cannot be visualized.
        if gripper._model is None:
            print(f"Skipping {name}: no URDF model available.")
            continue

        robot.detach_tool()
        robot.attach_tool(gripper)

        time.sleep(DELAY_BETWEEN_TOOLS_S)

    # =================== Shutdown ===============================================
    robot.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Attach and visualize every supported tool Synapse example")
    parser.add_argument("--save-rrd", type=str, default=None,
                         help="Save the Rerun recording to this .rrd file instead of opening the viewer")
    args = parser.parse_args()

    main(save_rrd=args.save_rrd)
