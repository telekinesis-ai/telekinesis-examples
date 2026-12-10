"""
6D pose estimation with FoundationPose, all parts in one batched call.

Finds the 6D pose of every Vention MO-GR-011-0090 part in a bin, in one frame
of an Intel RealSense camera, from the color image, the depth image and the
part's CAD model:

1. Load the camera intrinsics and the CAD model.
2. Download the color image and the depth image.
3. Segment the parts with SAM3 from a text prompt: one mask per part.
4. Estimate the pose of every part with one batched FoundationPose call.

Distances are in meters.

Run:
    python pose_estimation_using_foundationpose.py
"""

import numpy as np
import rerun as rr

from telekinesis import cornea, datatypes, vitreous

OBJECT_PROMPT = "metal parts"  # Change this to describe your part
MESH_URL = "https://assets.telekinesis.ai/usd/props/vention_parts/MO-GR-011-0090.usd"
RGB_IMAGE_URL = "https://assets.telekinesis.ai/examples/v1/images/vention_parts_bin.png"
DEPTH_IMAGE_URL = (
    "https://assets.telekinesis.ai/examples/v1/depth_images/vention_parts_bin_depth.png"
)


def main():
    camera_calibration = datatypes.CameraCalibration(
        width=848,
        height=480,
        distortion_model="plumb_bob",
        distortion_parameters=[0.0, 0.0, 0.0, 0.0, 0.0],
        intrinsic_matrix=[
            429.88900143880596,
            0.0,
            420.9985841812585,
            0.0,
            429.47734451593567,
            244.810290190968,
            0.0,
            0.0,
            1.0,
        ],
    )
    mesh = datatypes.Mesh3D.from_url(MESH_URL)

    rgb_image = datatypes.Image.from_url(RGB_IMAGE_URL)
    depth_image = datatypes.DepthImage.from_url(
        DEPTH_IMAGE_URL, depth_scale=0.0001
    )  # scale to meters

    segmentation = cornea.segment_image_using_sam3(
        image=rgb_image, objects=[OBJECT_PROMPT], threshold=0.5, mask_threshold=0.5
    )
    masks = [
        mask.astype(np.uint8)
        for mask in segmentation.as_masks()["segmentations"]
        if mask is not None
    ]
    if not masks:
        print("No parts found.")
        return

    poses, scores, _ = vitreous.estimate_multi_object_pose_using_foundation_pose(
        rgb_image=rgb_image,
        depth_image=depth_image,
        meshes=[mesh] * len(masks),
        masks=masks,
        camera_calibration=camera_calibration,
    )
    print(f"Estimated {len(poses)} poses.")
    print(f"Pose matrices:\n{poses.data}")
    print(f"Scores:\n{scores.data}")

    # ===================== Visualization (Optional) ===========================
    raw_point_cloud = vitreous.convert_depth_image_to_point_cloud(
        depth_image=depth_image,
        intrinsic_matrix=camera_calibration.intrinsic_matrix,
    )
    valid = depth_image.depth.reshape(-1) > 0
    point_cloud = datatypes.PointCloud(
        positions=raw_point_cloud.positions[valid],
        colors=rgb_image.data.reshape(-1, 3)[valid],
    )
    all_parts_mask = datatypes.SegmentationImage(np.maximum.reduce(masks))
    rr.init(application_id="pose_estimation_using_foundationpose", spawn=True)
    rr.log(
        "/1-camera",
        rr.Pinhole(
            image_from_camera=camera_calibration.intrinsic_matrix,
            resolution=[camera_calibration.width, camera_calibration.height],
            camera_xyz=rr.ViewCoordinates.RDF,
            image_plane_distance=0.05,
        ),
    )
    datatypes.visualize(rgb_image, entity_path="/1-camera/rgb_image")
    datatypes.visualize(all_parts_mask, entity_path="/1-camera/mask")
    datatypes.visualize(point_cloud, entity_path="/5-point_cloud")
    datatypes.visualize(poses, entity_path="/5-point_cloud/poses")
    meshes_at_poses = [
        datatypes.Mesh3D(
            vertex_positions=mesh.vertex_positions @ pose[:3, :3].T + pose[:3, 3],
            triangle_indices=mesh.triangle_indices,
            vertex_normals=(
                mesh.vertex_normals @ pose[:3, :3].T
                if mesh.has_vertex_normals
                else None
            ),
        )
        for pose in poses.data
    ]
    datatypes.visualize(
        datatypes.Mesh3DBatch(meshes_at_poses), entity_path="/5-point_cloud/meshes"
    )


if __name__ == "__main__":
    main()
