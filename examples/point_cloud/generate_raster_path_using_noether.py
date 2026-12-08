"""
Demonstrates planning a back-and-forth raster path over the outer skin of a car door with the Noether plane-slicer.
"""

import numpy as np
from loguru import logger
import rerun as rr

from telekinesis import vitreous, datatypes


def generate_raster_path_using_noether_example():
    """
    Plans a sanding or painting path over the outer skin of a car door.

    The door is a closed CAD part, so `approach_direction` tells the Skill
    which side the tool works on: here the tool moves along -X toward the
    outer skin, and the inner panel and everything hidden behind the skin
    are left out. Lines are 5 cm apart (about a sanding pad's width), run
    horizontally across the door, and alternate direction. Faces up to 80
    degrees from the tool are kept, each line stops 5 mm inside the part's
    edges, and only pieces shorter than 1 cm are dropped, so the narrow
    window-frame pillars are covered too.
    """
    # ===================== Load Data ==========================================
    # Rear car door from NVIDIA SimReady Assets (CC BY 4.0), converted from USD
    # to PLY in metres. See THIRD_PARTY_DATA.md.
    mesh = datatypes.Mesh3D.from_url(
        url="https://assets.telekinesis.ai/examples/v1/meshes/door_rear_d01.ply",
        use_cache=True,
    )

    # ===================== Run Skill ==========================================
    surface_frames, segment_ids = vitreous.generate_raster_path_using_noether(
        mesh=mesh,
        line_spacing=0.05,
        point_spacing=0.02,
        approach_direction=[-1.0, 0.0, 0.0],
        raster_direction=[0.0, 1.0, 0.0],
        max_normal_angle_deg=80.0,
        edge_trim=0.005,
        min_segment_length=0.01,
    )

    # ===================== Log ================================================
    frames = surface_frames.data
    ids = segment_ids.data
    segments = np.unique(ids, axis=0)
    logger.success(f"Planned a raster path over {mesh}")
    logger.success(f"Results: {surface_frames}, {segment_ids}")
    logger.info(
        f"{len(frames)} waypoints on {len(np.unique(ids[:, 0]))} raster "
        f"lines, in {len(segments)} segments"
    )
    logger.info(f"First waypoint frame (+Z is the surface normal):\n{np.round(frames[0], 4)}")

    # ===================== Visualization  (Optional) ===========================
    rr.init("generate_raster_path_using_noether_example", spawn=True)
    datatypes.visualize(mesh, entity_path="/1-door")
    strips = [frames[(ids == key).all(axis=1), :3, 3] for key in segments]
    rr.log(
        "/2-raster_segments",
        rr.LineStrips3D(strips, radii=0.002),
        static=True,
    )
    rr.log(
        "/3-surface_normals",
        rr.Arrows3D(
            origins=frames[:, :3, 3],
            vectors=frames[:, :3, 2] * 0.03,
        ),
        static=True,
    )


if __name__ == "__main__":
    generate_raster_path_using_noether_example()
