"""
Demonstrates preparing a raw sensor point cloud in a single step.
"""

from loguru import logger
import rerun as rr

from telekinesis import vitreous, datatypes


def prepare_point_cloud_example():
    """
    Prepares a raw sensor point cloud for downstream processing.

    Drops invalid points, downsamples the cloud on a voxel grid, and
    removes isolated outlier points.
    """
    # ===================== Load Data ==========================================
    # Example data: XYZ-IBD (CC BY-NC-SA 4.0), modified. Credits and licences: THIRD_PARTY_DATA.md
    point_cloud_url = "https://assets.telekinesis.ai/examples/v1/point_clouds/xyzibd_brackets_bin_photoneo_downsampled.ply"
    point_cloud = datatypes.PointCloud.from_url(url=point_cloud_url, use_cache=True)

    # ===================== Run Skill ==========================================
    prepared_point_cloud = vitreous.prepare_point_cloud(
        point_cloud=point_cloud,
        voxel_size=2.0,
        num_points=8,
        neighborhood_radius=6.0,
    )

    # ===================== Log ================================================
    logger.success(f"Prepared {point_cloud}")
    logger.success(f"Results: {prepared_point_cloud}")
    logger.info(
        f"Prepared point cloud positions shape: {prepared_point_cloud.positions.shape}"
    )
    logger.info(
        f"Prepared point cloud has normals shape: "
        f"{prepared_point_cloud.normals.shape if prepared_point_cloud.has_normals else None}"
    )
    logger.info(
        f"Prepared point cloud has colors shape: "
        f"{prepared_point_cloud.colors.shape if prepared_point_cloud.has_colors else None}"
    )

    # ===================== Visualization  (Optional) ===========================
    rr.init("prepare_point_cloud_example", spawn=True)
    datatypes.visualize(point_cloud, entity_path="/1-input_point_cloud")
    datatypes.visualize(prepared_point_cloud, entity_path="/2-prepared_point_cloud")


if __name__ == "__main__":
    prepare_point_cloud_example()
