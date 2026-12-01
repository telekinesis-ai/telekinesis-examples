"""Example: load every supported manipulator, across every brand, and
visualize each in Rerun.

Run:
    python visualize_all_manipulators.py
    python visualize_all_manipulators.py --save-rrd visualize_all_manipulators.rrd

With --save-rrd every manipulator is still loaded, but one recording is written that shows the
first loaded model of each brand that has visual meshes on a grid, instead of opening one viewer window per robot.
"""

import argparse
import inspect
import time

import numpy as np
import rerun as rr
from loguru import logger

from telekinesis.synapse.robots.manipulators import (
    abb,
    epson,
    fanuc,
    franka_robotics,
    kuka,
    motoman,
    neura_robotics,
    universal_robots,
)

# All manufacturer modules
_MANUFACTURER_MODULES = [
    (abb, abb.ABB),
    (kuka, kuka.Kuka),
    (motoman, motoman.Motoman),
    (fanuc, fanuc.Fanuc),
    (neura_robotics, neura_robotics.NeuraRobotics),
    (franka_robotics, franka_robotics.FrankaRobotics),
    (epson, epson.Epson),
    (universal_robots, universal_robots.UniversalRobots),
]

# Grid layout used when saving one recording: robots per row and spacing between them [m].
_GRID_COLUMNS = 4
_GRID_SPACING = 2.4


def init_rerun(app_id: str, save_rrd: str | None) -> "rr.RecordingStream":
    """Start a Rerun recording, live in the viewer or saved to an .rrd file."""
    rr.init(app_id, spawn=save_rrd is None)
    recording = rr.get_global_data_recording()
    if save_rrd:
        recording.save(save_rrd)
    return recording


def _log_robot_on_grid(robot, name: str, grid_index: int, recording: "rr.RecordingStream") -> bool:
    """Draw a robot's visual meshes at its current joint configuration in one grid cell, with its name.

    Returns False, drawing nothing, when the model has no visual meshes.
    """
    meshes = robot.get_visual_meshes_data()
    if all(mesh["vertices"] is None for mesh in meshes.values()):
        return False
    row, column = divmod(grid_index, _GRID_COLUMNS)
    x, y = column * _GRID_SPACING, -row * _GRID_SPACING
    world_T_base = np.eye(4)
    world_T_base[:2, 3] = [x, y]

    for link, mesh in meshes.items():
        if mesh["vertices"] is None:
            continue
        kwargs = {
            "vertex_positions": mesh["vertices"],
            "triangle_indices": mesh["triangles"],
            "vertex_normals": mesh["vertex_normals"],
        }
        if mesh["vertex_colors"] is not None:
            kwargs["vertex_colors"] = mesh["vertex_colors"]
        else:
            kwargs["albedo_factor"] = mesh["color"] or [179, 179, 179]
        rr.log(f"/{name}/{link}", rr.Mesh3D(**kwargs), static=True, recording=recording)

    for link, transform in robot.get_visual_mesh_transforms().items():
        world_T_mesh = world_T_base @ transform
        rr.log(f"/{name}/{link}", rr.Transform3D(
            translation=world_T_mesh[:3, 3], mat3x3=world_T_mesh[:3, :3]), recording=recording)

    rr.log(f"/{name}/name", rr.Points3D(
        [[x, y - 0.45, 0.0]], radii=0.01, colors=[255, 200, 0], labels=[name], show_labels=True),
        static=True, recording=recording)
    return True


# ============================ Get All Robot Classes =====================================
def _all_robot_classes() -> list[type]:
    """Return every concrete manipulator class across all brands."""
    classes = []
    for module, base_cls in _MANUFACTURER_MODULES:
        classes.extend(
            obj
            for obj in vars(module).values()
            if inspect.isclass(obj) and issubclass(obj, base_cls) and obj is not base_cls
        )
    return classes


def main(save_rrd: str | None) -> None:
    """
    Load every supported manipulator, across every brand, and visualize each in Rerun.
    """

    #===================== Start Rerun ==========================================
    # With --save-rrd one recording shows the first model of each brand with visual meshes; otherwise each robot gets its own viewer.
    recording = init_rerun("telekinesis_synapse_visualize_all_manipulators", save_rrd) if save_rrd else None
    shown_brands: list[str] = []

    # ================================== Create Robot ================================================
    robot_classes = _all_robot_classes()
    logger.info(f"Found {len(robot_classes)} robots across {len(_MANUFACTURER_MODULES)} brands.")

    for robot_cls in robot_classes:
        logger.info(f"Loading {robot_cls.__name__}...")
        try:
            robot = robot_cls(name=robot_cls.__name__.lower())
        except Exception as e:
            cause = e.__cause__ if e.__cause__ is not None else e
            logger.error(f"Skipping {robot_cls.__name__}: failed to load ({e}) caused by: {cause!r}")
            continue

    
    # ================================== Visualize ================================================
        try:
            if recording is None:
                robot.visualize_rerun(live=False)
                time.sleep(3.0)
            else:
                brand = next(base.__name__ for _, base in _MANUFACTURER_MODULES if issubclass(robot_cls, base))
                if brand not in shown_brands and _log_robot_on_grid(
                        robot, robot_cls.__name__, len(shown_brands), recording):
                    shown_brands.append(brand)

    # ================================== Shutdown ================================================
        finally:
            robot.shutdown()

    if recording is not None:
        recording.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize all manipulators Synapse example")
    parser.add_argument("--save-rrd", type=str, default=None,
                        help="Save the Rerun recording to this .rrd file instead of opening the viewer")
    args = parser.parse_args()

    main(save_rrd=args.save_rrd)
