"""
Visualize a robot live in Rerun while it moves.

Supports Universal Robots (UR), Epson, and virtual.

Usage:
    python visualize.py
    python visualize.py --save-rrd visualize.rrd
"""

import argparse

import rerun as rr

from telekinesis.synapse.robots.manipulators import universal_robots


def init_rerun(app_id: str, save_rrd: str | None) -> "rr.RecordingStream":
    """Start a Rerun recording, live in the viewer or saved to an .rrd file."""
    rr.init(app_id, spawn=save_rrd is None)
    recording = rr.get_global_data_recording()
    if save_rrd:
        recording.save(save_rrd)
    return recording


def main(save_rrd: str | None) -> None:
    """Visualize the robot live in Rerun while its base joint turns out and back."""

    #===================== Start Rerun ==========================================
    recording = init_rerun("telekinesis_synapse_visualize", save_rrd)

    #===================== Create Robot ==========================================
    robot = universal_robots.UniversalRobotsUR10E(name='UR10e')

    # ==================== Run Skill ============================================
    # Live: subscribes to the robot's state topic and redraws as it moves.
    robot.visualize_rerun(recording_stream=recording, live=True)

    # Move the robot so the live view has motion to follow: base joint +45 deg, then back
    start_joint_positions = robot.get_joint_positions().copy()
    turned_joint_positions = start_joint_positions.copy()
    turned_joint_positions[0] += 45
    for target_joint_positions in (turned_joint_positions, start_joint_positions):
        robot.set_joint_positions(joint_positions=target_joint_positions, speed=60, acceleration=80)

    robot.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize a robot live in Rerun Synapse example")
    parser.add_argument("--save-rrd", type=str, default=None,
                         help="Save the Rerun recording to this .rrd file instead of opening the viewer")
    args = parser.parse_args()

    main(save_rrd=args.save_rrd)
