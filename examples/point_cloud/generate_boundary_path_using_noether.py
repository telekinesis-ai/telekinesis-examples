"""
Demonstrates planning a weld path along the edges of a steel angle bracket with the Noether boundary planner.
"""

import numpy as np
from loguru import logger
import rerun as rr

from telekinesis import vitreous, datatypes


def generate_boundary_path_using_noether_example():
    """
    Plans a closed edge path around the inside of a steel angle bracket.

    The bracket is an L: an upright leg and a flat leg joined by a bend.
    `approach_direction` points diagonally into the inside of the L, so the
    faces within 60 degrees of the tool (both inner faces, each at 45
    degrees) are kept. The Skill then traces the edge loop of that surface,
    across the bend, as used for fillet welding or deburring. Waypoints are
    2 mm apart, and loops shorter than 5 cm, around the bolt holes, are
    dropped.
    """
    # ===================== Load Data ==========================================
    # Steel angle bracket from NVIDIA SimReady Assets (CC BY 4.0), converted
    # from USD to PLY in metres. See THIRD_PARTY_DATA.md.
    mesh = datatypes.Mesh3D.from_url(
        url="https://assets.telekinesis.ai/examples/v1/meshes/hardware_bracket_largeCorner_a01.ply",
        use_cache=True,
    )

    # ===================== Run Skill ==========================================
    surface_frames, segment_ids = vitreous.generate_boundary_path_using_noether(
        mesh=mesh,
        point_spacing=0.002,
        approach_direction=[0.0, 1.0, -1.0],
        max_normal_angle_deg=60.0,
        min_segment_length=0.05,
    )

    # ===================== Log ================================================
    frames = surface_frames.data
    ids = segment_ids.data
    loops = np.unique(ids[:, 0])
    logger.success(f"Planned boundary paths over {mesh}")
    logger.success(f"Results: {surface_frames}, {segment_ids}")
    for loop in loops:
        points = frames[ids[:, 0] == loop, :3, 3]
        length = np.linalg.norm(np.diff(points, axis=0), axis=1).sum()
        logger.info(f"Loop {loop}: {len(points)} waypoints, {length * 1000:.0f} mm long")

    # ===================== Visualization  (Optional) ===========================
    rr.init("generate_boundary_path_using_noether_example", spawn=True)
    datatypes.visualize(mesh, entity_path="/1-angle_bracket")
    strips = [frames[ids[:, 0] == loop, :3, 3] for loop in loops]
    rr.log(
        "/2-boundary_loops",
        rr.LineStrips3D(strips, radii=0.0005),
        static=True,
    )
    rr.log(
        "/3-boundary_points",
        rr.Points3D(frames[:, :3, 3], radii=0.0008),
        static=True,
    )
    rr.log(
        "/4-direction_of_travel",
        rr.Arrows3D(
            origins=frames[::4, :3, 3],
            vectors=frames[::4, :3, 0] * 0.005,
        ),
        static=True,
    )


if __name__ == "__main__":
    generate_boundary_path_using_noether_example()
