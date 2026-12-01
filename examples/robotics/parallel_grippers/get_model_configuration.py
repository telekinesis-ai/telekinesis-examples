"""
Demonstrates how to read the URDF joint configuration of a gripper kinematics
model for the Synapse SDK.

Supports all.

Usage:
    python get_model_configuration.py
    python get_model_configuration.py --save-rrd get_model_configuration.rrd
"""

import argparse

import rerun as rr
from loguru import logger

from telekinesis.synapse.tools.parallel_grippers import onrobot


def init_rerun(app_id: str, save_rrd: str | None) -> "rr.RecordingStream":
    """Start a Rerun recording, live in the viewer or saved to an .rrd file."""
    rr.init(app_id, spawn=save_rrd is None)
    recording = rr.get_global_data_recording()
    if save_rrd:
        recording.save(save_rrd)
    return recording


def main(save_rrd: str | None) -> None:
    """Reads the model configuration of an OnRobot gripper, then queries other openings."""

    #===================== Start Rerun ==========================================
    recording = init_rerun("telekinesis_synapse_get_model_configuration", save_rrd)

    #===================== Create Gripper ======================================
    gripper = onrobot.OnRobotRG6()

    # ==================== Run Skill ===========================================
    q = gripper.get_model_configuration()
    logger.success(f"Model configuration (URDF units): {q}")

    # The same model queried at other openings, without changing the gripper.
    q_half = gripper.get_model_configuration_at_joint_travel_fraction(0.5)
    q_30mm = gripper.get_model_configuration_at_opening_width(30.0, unit="mm")
    logger.info(f"Halfway through joint travel: {q_half}")
    logger.info(f"At a 30 mm opening: {q_30mm}")

    # ==================== Visualization (Optional) =============================
    # The gripper is drawn once, with the configurations the skill returned labelled above it.
    gripper.visualize_rerun(recording_stream=recording)
    rr.log("/readings/model_configuration", rr.Points3D(
        [[0.0, 0.0, 0.3]], radii=0.005, colors=[255, 200, 0], show_labels=True,
        labels=[f"Model configuration (URDF units): {q}\n"
                f"Halfway through joint travel: {q_half}\n"
                f"At a 30 mm opening: {q_30mm}"]))
    recording.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Gripper model configuration Synapse example")
    parser.add_argument("--save-rrd", type=str, default=None,
                        help="Save the Rerun recording to this .rrd file instead of opening the viewer")
    args = parser.parse_args()

    main(save_rrd=args.save_rrd)
