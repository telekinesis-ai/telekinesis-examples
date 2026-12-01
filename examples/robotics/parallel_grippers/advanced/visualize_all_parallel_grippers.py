"""Example: load every supported parallel gripper, across every brand, and
visualize each in Rerun.

Run:
    python visualize_all_parallel_grippers.py
    python visualize_all_parallel_grippers.py --save-rrd visualize_all_parallel_grippers.rrd

With --save-rrd every gripper is drawn into one recording, laid out on a grid, instead
of opening one viewer window per gripper.
"""

import argparse
import inspect
import time

import numpy as np
import rerun as rr
from loguru import logger

from telekinesis.synapse.tools.parallel_grippers import (
    onrobot,
    robotiq,
    schunk,
)

# All parallel-gripper brand modules paired with their brand base class.
_BRAND_MODULES = [
    (robotiq, robotiq.Robotiq),
    (onrobot, onrobot.OnRobot),
    (schunk, schunk.SchunkEGU),
]


# Grid layout used when saving one recording: grippers per row and spacing between them [m].
_GRID_COLUMNS = 4
_GRID_SPACING = 0.35


def init_rerun(app_id: str, save_rrd: str | None) -> "rr.RecordingStream":
    """Start a Rerun recording, live in the viewer or saved to an .rrd file."""
    rr.init(app_id, spawn=save_rrd is None)
    recording = rr.get_global_data_recording()
    if save_rrd:
        recording.save(save_rrd)
    return recording


# ============================ Get All Gripper Classes ===================================
def _all_gripper_classes() -> list[type]:
    """Return every concrete parallel-gripper model class across all brands.

    The brand base classes (e.g. ``Robotiq``, ``OnRobot``) are excluded — only
    the concrete models that ship a URDF bundle (e.g. ``Robotiq2F85``,
    ``OnRobotRG6``) are returned.
    """
    classes = []
    for module, base_cls in _BRAND_MODULES:
        classes.extend(
            obj
            for obj in vars(module).values()
            if inspect.isclass(obj) and issubclass(obj, base_cls) and obj is not base_cls
        )
    return classes


def main(save_rrd: str | None) -> None:
    """
    Load every supported parallel gripper, across every brand, and visualize
    each in Rerun.
    """

    #===================== Start Rerun ==========================================
    # With --save-rrd all grippers go into one recording; otherwise each gets its own viewer.
    recording = init_rerun("telekinesis_synapse_visualize_all_parallel_grippers", save_rrd) if save_rrd else None
    shown = 0

    # ================================== Create Gripper =============================================
    gripper_classes = _all_gripper_classes()
    logger.info(f"Found {len(gripper_classes)} grippers across {len(_BRAND_MODULES)} brands.")

    for gripper_cls in gripper_classes:
        logger.info(f"Loading {gripper_cls.__name__}...")
        try:
            gripper = gripper_cls()
        except Exception as e:
            cause = e.__cause__ if e.__cause__ is not None else e
            logger.error(
                f"Skipping {gripper_cls.__name__}: failed to load ({e}) caused by: {cause!r}"
            )
            continue

        # A gripper whose URDF bundle could not be fetched has no model, so
        # there is nothing to visualize — skip it rather than raise.
        if gripper.urdf_path is None or gripper._model is None:
            logger.error(f"Skipping {gripper_cls.__name__}: no URDF model available.")
            continue

    # ================================== Visualize ================================================
        if recording is not None:
            # Place this gripper on the grid, with its name on the floor in front of it.
            row, column = divmod(shown, _GRID_COLUMNS)
            x, y = column * _GRID_SPACING, -row * _GRID_SPACING
            tcp_transform = np.eye(4)
            tcp_transform[:2, 3] = [x, y]
            gripper.visualize_rerun(tcp_transform=tcp_transform, recording_stream=recording)
            rr.log(f"/names/{gripper_cls.__name__}", rr.Points3D(
                [[x, y - 0.12, 0.0]], radii=0.005, colors=[255, 200, 0],
                labels=[gripper_cls.__name__], show_labels=True), static=True)
            shown += 1
            continue

        # Each gripper gets its own spawned viewer window. The first
        # visualize_rerun call uploads the static meshes; there are no further
        # updates here since the gripper is not moving.
        rr.init(f"telekinesis_synapse_{gripper_cls.__name__}", spawn=True)
        gripper.visualize_rerun(recording_stream=rr.get_global_data_recording())
        time.sleep(3.0)

    if recording is not None:
        recording.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize all parallel grippers Synapse example")
    parser.add_argument("--save-rrd", type=str, default=None,
                        help="Save the Rerun recording to this .rrd file instead of opening the viewer")
    args = parser.parse_args()

    main(save_rrd=args.save_rrd)
