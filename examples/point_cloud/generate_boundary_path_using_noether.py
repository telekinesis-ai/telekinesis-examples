"""
Demonstrates planning paths along the edges of a car door's outer skin with the Noether boundary planner.
"""

import numpy as np
from loguru import logger
import rerun as rr

from telekinesis import vitreous, datatypes


def generate_boundary_path_using_noether_example():
    """
    Plans edge paths around the outer skin of a car door.

    `approach_direction` keeps the faces the tool can see from outside the
    door (the tool moves along -X). The Skill then traces every edge loop
    of that surface: the door outline, the window opening and the rim of
    the round cut-out. Each loop is closed, so a sealing or deburring tool
    ends where it started. Loops shorter than 30 cm, around small holes and
    clips, are dropped.
    """
    # ===================== Load Data ==========================================
    # Rear car door from NVIDIA SimReady Assets (CC BY 4.0), converted from USD
    # to PLY in metres. See THIRD_PARTY_DATA.md.
    mesh = datatypes.Mesh3D.from_url(
        url="https://assets.telekinesis.ai/examples/v1/meshes/door_rear_d01.ply",
        use_cache=True,
    )

    # ===================== Run Skill ==========================================
    surface_frames, segment_ids = vitreous.generate_boundary_path_using_noether(
        mesh=mesh,
        point_spacing=0.01,
        approach_direction=[-1.0, 0.0, 0.0],
        max_normal_angle_deg=60.0,
        min_segment_length=0.3,
    )

    # ===================== Log ================================================
    frames = np.asarray(surface_frames.data)
    ids = np.asarray(segment_ids.data)
    loops = np.unique(ids[:, 0])
    logger.success(f"Planned boundary paths over {mesh}")
    logger.success(f"Results: {surface_frames}, {segment_ids}")
    for loop in loops:
        points = frames[ids[:, 0] == loop, :3, 3]
        length = np.linalg.norm(np.diff(points, axis=0), axis=1).sum()
        logger.info(f"Loop {loop}: {len(points)} waypoints, {length:.2f} m long")

    # ===================== Visualization  (Optional) ===========================
    rr.init("generate_boundary_path_using_noether_example", spawn=True)
    datatypes.visualize(mesh, entity_path="/1-door")
    strips = [frames[ids[:, 0] == loop, :3, 3] for loop in loops]
    rr.log(
        "/2-boundary_loops",
        rr.LineStrips3D(strips, radii=0.003),
        static=True,
    )
    rr.log(
        "/3-direction_of_travel",
        rr.Arrows3D(
            origins=frames[::5, :3, 3],
            vectors=frames[::5, :3, 0] * 0.03,
        ),
        static=True,
    )


if __name__ == "__main__":
    generate_boundary_path_using_noether_example()
