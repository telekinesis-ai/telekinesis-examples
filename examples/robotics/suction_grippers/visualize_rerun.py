"""
Demonstrates how to visualize the meshes of a suction gripper kinematics model
in Rerun for the Synapse SDK.

Supports Piab grippers.

Usage:
    python visualize_rerun.py
    python visualize_rerun.py --save-rrd visualize_rerun.rrd
"""

import argparse

import rerun as rr

from telekinesis.synapse.tools.suction_grippers import piab


def init_rerun(app_id: str, save_rrd: str | None) -> "rr.RecordingStream":
    """Start a Rerun recording, live in the viewer or saved to an .rrd file."""
    rr.init(app_id, spawn=save_rrd is None)
    recording = rr.get_global_data_recording()
    if save_rrd:
        recording.save(save_rrd)
    return recording


def main(save_rrd: str | None = None) -> None:
    """Visualizes a Piab gripper in Rerun while translating it along +X."""

    #===================== Create Gripper ======================================
    gripper = piab.PiabPiCobotElectric()

    # =================== Visualization (Optional) ==============================
    # The first call uploads the static meshes; subsequent calls only update
    # the transforms.
    recording = init_rerun("telekinesis_synapse_visualize_rerun", save_rrd)
    gripper.visualize_rerun(recording_stream=recording)
    recording.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Gripper visualization Synapse example")
    parser.add_argument("--save-rrd", type=str, default=None,
                        help="Save the Rerun recording to this .rrd file instead of opening the viewer")
    args = parser.parse_args()

    main(save_rrd=args.save_rrd)
