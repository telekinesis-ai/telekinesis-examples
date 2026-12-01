"""
Demonstrates limiting how far a parallel gripper can be commanded to open.

Supports all.

Usage:
    python set_max_opening_width.py
    python set_max_opening_width.py --save-rrd set_max_opening_width.rrd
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
    """Limits an OnRobot gripper to a 40 mm maximum opening."""

    #===================== Start Rerun ==========================================
    recording = init_rerun("telekinesis_synapse_set_max_opening_width", save_rrd)

    #===================== Create Gripper ======================================
    gripper = onrobot.OnRobotRG6()

    # ==================== Run Skill ===========================================
    logger.info(f"Physical maximum opening: {gripper.physical_max_opening_width_mm} mm")
    gripper.set_max_opening_width_mm(40.0)
    logger.success("Maximum commanded opening set to 40.0 mm.")

    # ==================== Visualization (Optional) =============================
    # The gripper is drawn once, with its physical maximum opening and the new command limit labelled above it.
    gripper.visualize_rerun(recording_stream=recording)
    rr.log("/readings/max_opening_width", rr.Points3D(
        [[0.0, 0.0, 0.3]], radii=0.005, colors=[255, 200, 0], show_labels=True,
        labels=[f"Physical maximum opening: {gripper.physical_max_opening_width_mm} mm\n"
                "Maximum commanded opening: 40.0 mm"]))
    recording.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Gripper maximum opening width Synapse example")
    parser.add_argument("--save-rrd", type=str, default=None,
                        help="Save the Rerun recording to this .rrd file instead of opening the viewer")
    args = parser.parse_args()

    main(save_rrd=args.save_rrd)
