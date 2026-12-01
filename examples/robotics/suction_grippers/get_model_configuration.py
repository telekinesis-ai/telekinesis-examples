"""
Demonstrates how to read the URDF joint configuration of a suction gripper
kinematics model for the Synapse SDK.

Supports Piab grippers.

Usage:
    python get_model_configuration.py
    python get_model_configuration.py --save-rrd get_model_configuration.rrd
"""

import argparse

import rerun as rr
from loguru import logger

from telekinesis.synapse.tools.suction_grippers import piab


def init_rerun(app_id: str, save_rrd: str | None) -> "rr.RecordingStream":
    """Start a Rerun recording, live in the viewer or saved to an .rrd file."""
    rr.init(app_id, spawn=save_rrd is None)
    recording = rr.get_global_data_recording()
    if save_rrd:
        recording.save(save_rrd)
    return recording


def main(save_rrd: str | None) -> None:
    """Reads the model configuration of a Piab gripper."""

    #===================== Start Rerun ==========================================
    recording = init_rerun("telekinesis_synapse_get_model_configuration", save_rrd)

    #===================== Create Gripper ======================================
    gripper = piab.PiabPiCobotElectric()

    # ==================== Run Skill ===========================================
    q = gripper.get_model_configuration()
    logger.success(f"Model configuration (URDF units): {q} (shape {q.shape})")

    # ==================== Visualization (Optional) =============================
    # The gripper is drawn once, with the configuration the skill returned labelled above it.
    gripper.visualize_rerun(recording_stream=recording)
    rr.log("/readings/model_configuration", rr.Points3D(
        [[0.0, 0.0, 0.2]], radii=0.005, colors=[255, 200, 0], show_labels=True,
        labels=[f"Model configuration (URDF units): {q} (shape {q.shape})"]))
    recording.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Suction gripper model configuration Synapse example")
    parser.add_argument("--save-rrd", type=str, default=None,
                        help="Save the Rerun recording to this .rrd file instead of opening the viewer")
    args = parser.parse_args()

    main(save_rrd=args.save_rrd)
