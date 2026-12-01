"""
Read per-link visual mesh data.

Supports Universal Robots (UR), Epson, and virtual.

Usage:
    python get_visual_meshes_data.py
    python get_visual_meshes_data.py --save-rrd get_visual_meshes_data.rrd
"""

import argparse

import rerun as rr
from loguru import logger

from telekinesis.synapse.robots.manipulators import universal_robots


def init_rerun(app_id: str, save_rrd: str | None) -> "rr.RecordingStream":
    """Start a Rerun recording, live in the viewer or saved to an .rrd file."""
    rr.init(app_id, spawn=save_rrd is None)
    recording = rr.get_global_data_recording()
    if save_rrd:
        recording.save(save_rrd)
    return recording


def main(save_rrd: str | None) -> None:
    """Read per-link visual mesh data and log a summary per link."""

    #===================== Start Rerun ==========================================
    recording = init_rerun("telekinesis_synapse_get_visual_meshes_data", save_rrd)

    #===================== Create Robot ==========================================
    robot = universal_robots.UniversalRobotsUR10E(name='UR10e')

    # ==================== Run Skill ============================================
    meshes = robot.get_visual_meshes_data()
    logger.info(f"Number of links: {len(meshes)}")

    # Log a shape summary per link (vertices / triangles / colors)
    for link_name, mesh in meshes.items():
        if mesh["vertices"] is None:
            logger.warning(f"{link_name}: no visual mesh")
            continue
        n_vertices = mesh["vertices"].shape[0]
        n_triangles = mesh["triangles"].shape[0]
        has_colors = mesh["vertex_colors"] is not None
        logger.success(
            f"{link_name}: vertices={n_vertices}, triangles={n_triangles}, "
            f"vertex_colors={has_colors}, mesh_origin={mesh['mesh_origin']}"
        )

    # ==================== Visualization (Optional) =============================
    # The robot is drawn once from this mesh data, with each link's vertex and triangle counts labelled.
    robot.visualize_rerun(recording_stream=recording, live=False)
    link_origins = {name: T[:3, 3] for name, T in robot.get_visual_mesh_transforms().items()}
    labelled = [name for name, mesh in meshes.items() if mesh["vertices"] is not None and name in link_origins]
    labelled.sort(key=lambda name: -link_origins[name][2])
    # One label per link in a column beside the robot, joined to its link by a line.
    label_positions = [[1.0, 0.2, 1.2 - 0.12 * k] for k in range(len(labelled))]
    rr.log("/mesh_summary/labels", rr.Points3D(
        label_positions, radii=0.01, show_labels=True,
        labels=[f"{name}: {meshes[name]['vertices'].shape[0]} vertices, {meshes[name]['triangles'].shape[0]} triangles"
                for name in labelled]))
    rr.log("/mesh_summary/leaders", rr.LineStrips3D(
        [[link_origins[name], position] for name, position in zip(labelled, label_positions)], radii=0.002))

    robot.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visual meshes data Synapse example")
    parser.add_argument("--save-rrd", type=str, default=None,
                        help="Save the Rerun recording to this .rrd file instead of opening the viewer")
    args = parser.parse_args()

    main(save_rrd=args.save_rrd)
