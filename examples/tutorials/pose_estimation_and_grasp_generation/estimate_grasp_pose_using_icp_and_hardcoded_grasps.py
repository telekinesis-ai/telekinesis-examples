"""
Demonstrates CAD-based bin picking: your segmentation model + point-to-plane ICP +
taught grasps, in one request.

Application: picking a known part (here a 50-pin Centronics connector)
from a bin of mixed parts, e.g. machine tending or assembly feeding.

1. Client side: a custom Iris segmentation model, trained on these parts,
   finds every part in the image. Its saved output is loaded here, so the
   example runs anywhere. Its Centronics mask is the input of the server
   skill.
2. Server side, one request (`vitreous.estimate_grasp_pose_using_cad_model`):
   - point-to-plane ICP fits the CAD to the part's masked depth points
     (depth only; no colour needed). It starts from several rotations
     of the CAD placed on the observed surface and keeps the one that
     explains the most observed points.
   - taught (hardcoded) grasps, given in the part's CAD frame, are moved to
     the estimated pose. They are only valid for the gripper and TCP they
     were taught with (here a Robotiq Hand-E).
   - Grasps approaching more than `max_approach_angle_deg` off the camera's
     viewing axis are dropped and the rest are ranked. Every pose comes
     back in the camera frame (`camera_T_object`, `camera_T_tcp`).
"""

import numpy as np
import requests
import rerun as rr
import rerun.blueprint as rrb
from loguru import logger

from telekinesis import datatypes, vitreous


def estimate_grasp_pose_using_icp_and_hardcoded_grasps_example():
    """Finds the connector's pose and a grasp on it."""
    # ===================== Load Data ==========================================
    # RealSense D4xx RGB-D frame of a bin of mixed connectors. The depth
    # image is stored in millimetres; depth_scale converts it to metres.
    rgb_image = datatypes.Image.from_url(
        "https://assets.telekinesis.ai/examples/v1/images/male_pin_connector_binpicking.png"
    )
    depth_image = datatypes.DepthImage.from_url(
        "https://assets.telekinesis.ai/examples/v1/depth_images/male_pin_connector_binpicking.png",
        depth_scale=0.001,
    )

    # CAD model of the 50-pin male Centronics connector, in metres.
    mesh = datatypes.Mesh3D.from_url(
        "https://assets.telekinesis.ai/examples/v1/meshes/male_pin_connector.obj"
    )

    # Taught Robotiq Hand-E TCP grasps in the connector's CAD frame, preferred
    # first: each row is [x, y, z] in metres and [rx, ry, rz] xyz Euler angles
    # in degrees.
    taught_grasps = datatypes.Transforms3D.from_pose(
        requests.get(
            "https://assets.telekinesis.ai/examples/v1/data/centronics_connector_taught_grasps.json",
            timeout=30,
        ).json()["grasps"]
    )

    # ===================== Camera Calibration =================================
    # RealSense colour-camera intrinsics, [[fx, 0, cx], [0, fy, cy], [0, 0, 1]].
    intrinsic_matrix = np.array(
        [
            [435.46856689453125, 0.0, 420.7252502441406],
            [0.0, 434.5237731933594, 244.55136108398438],
            [0.0, 0.0, 1.0],
        ]
    )
    camera_calibration = datatypes.CameraCalibration.from_intrinsic_matrix(
        intrinsic_matrix=intrinsic_matrix,
        width=rgb_image.width,
        height=rgb_image.height,
    )

    # ===================== Segment Parts ======================================
    # The saved output of a custom Iris segmentation model trained on these
    # parts: 0 = background, 1..N = parts, best score first.
    instance_labels = datatypes.SegmentationImage.from_url(
        "https://assets.telekinesis.ai/examples/v1/images/mixed_connectors_bin_instance_labels.png"
    )
    instances = requests.get(
        "https://assets.telekinesis.ai/examples/v1/data/mixed_connectors_bin_instances.json",
        timeout=30,
    ).json()["instances"]

    # Keep the model's best Centronics connector.
    connector = next(i for i in instances if i["class_name"].startswith("50_pin_male"))
    mask = datatypes.SegmentationImage(
        (instance_labels.data == connector["label"]).astype(np.uint8)
    )
    logger.info(
        f"Custom model: {len(instances)} parts; using Centronics instance "
        f"{connector['label']} (score {connector['score']:.2f})"
    )

    # ===================== Run Skill ==========================================
    max_approach_angle_deg = (
        45.0  # drop grasps tilted more than this off the camera's viewing axis
    )
    min_fit_score = (
        0.5  # fail if less than half of the part's points lie on the posed CAD
    )

    grasp_pose, grasp_poses, grasp_scores, object_pose, fit_score = (
        vitreous.estimate_grasp_pose_using_cad_model(
            rgb_image=rgb_image,
            depth_image=depth_image,
            camera_calibration=camera_calibration,
            mesh=mesh,
            mask=mask,
            pose_estimator="point_to_plane_icp",
            grasp_generator="hardcoded",
            hardcoded_grasps=taught_grasps,
            max_approach_angle_deg=max_approach_angle_deg,
            min_fit_score=min_fit_score,
        )
    )

    # ===================== Log ================================================
    # The connector looks almost the same turned 180 deg about its face
    # normal, so ICP (depth only) may return that twin pose. Both give valid
    # grasps because the taught grasps cover both ways up.
    logger.info(f"grasp_pose (camera_T_tcp):\n{np.round(grasp_pose.data, 4)}")
    logger.info(f"object_pose (camera_T_object):\n{np.round(object_pose.data, 4)}")
    logger.info(
        f"num_grasps: {len(grasp_scores.data)}, best grasp score: {grasp_scores.data[0]}"
    )
    logger.info(f"fit_score: {fit_score.data}")

    # ===================== Visualization ======================================
    camera_T_object, camera_T_tcp = object_pose.data, grasp_pose.data

    rr.init("estimate_grasp_pose_using_icp_and_hardcoded_grasps_example", spawn=True)
    rr.send_blueprint(
        rrb.Horizontal(
            rrb.Vertical(
                rrb.Spatial2DView(origin="/detection", name="Detection"),
                rrb.Spatial2DView(
                    origin="/image", name="Image with Detection and Pose"
                ),
            ),
            rrb.Spatial3DView(origin="/scene", name="3D Scene"),
            column_shares=[1, 2],
        )
    )

    # Detection: the Centronics connector's mask.
    datatypes.visualize(mask, entity_path="/detection")

    # Image with detection and pose: the mask in green over the image and the
    # object pose's and the best grasp's 3 cm axes projected into the image
    # (X red, Y green, Z blue).
    datatypes.visualize(rgb_image, entity_path="/image")
    rr.log(
        "/image/detection",
        rr.AnnotationContext(
            [(0, "background", (0, 0, 0, 0)), (1, "detection", (0, 220, 120))]
        ),
    )
    rr.log(
        "/image/detection",
        rr.SegmentationImage((mask.data > 0).astype(np.uint8), opacity=0.4),
    )
    points = camera_T_object[:3, 3] + np.vstack(
        [np.zeros(3), 0.03 * camera_T_object[:3, :3].T]
    )
    pixels = (points @ intrinsic_matrix.T)[:, :2] / points[:, 2:]
    rr.log(
        "/image/object_pose",
        rr.Arrows2D(
            origins=[pixels[0]] * 3,
            vectors=pixels[1:] - pixels[0],
            colors=[[255, 0, 0], [0, 255, 0], [0, 0, 255]],
            radii=2,
        ),
    )
    points = camera_T_tcp[:3, 3] + np.vstack(
        [np.zeros(3), 0.03 * camera_T_tcp[:3, :3].T]
    )
    pixels = (points @ intrinsic_matrix.T)[:, :2] / points[:, 2:]
    rr.log(
        "/image/grasp_pose",
        rr.Arrows2D(
            origins=[pixels[0]] * 3,
            vectors=pixels[1:] - pixels[0],
            colors=[[255, 0, 0], [0, 255, 0], [0, 0, 255]],
            radii=2,
        ),
    )

    # 3D scene: the coloured point cloud in the camera frame, the CAD at the
    # estimated pose, and the pose and the best grasp as 3 cm axes. The skill
    # keeps the valid pixels within 1 m in pixel order, so the same pixels give
    # the colours.
    point_cloud = vitreous.convert_depth_image_to_point_cloud(
        depth_image=depth_image,
        intrinsic_matrix=intrinsic_matrix,
        depth_max=1.0,
    )
    kept = (depth_image.depth > 0) & (depth_image.depth <= 1.0)
    datatypes.visualize(
        datatypes.PointCloud(
            positions=point_cloud.positions, colors=rgb_image.data[kept]
        ),
        entity_path="/scene/point_cloud",
    )
    # The CAD at the estimated pose.
    rr.log(
        "/scene/model",
        rr.Transform3D(
            translation=camera_T_object[:3, 3], mat3x3=camera_T_object[:3, :3]
        ),
    )
    datatypes.visualize(mesh, entity_path="/scene/model")
    rr.log(
        "/scene/object_pose",
        rr.Transform3D(
            translation=camera_T_object[:3, 3], mat3x3=camera_T_object[:3, :3]
        ),
        rr.Arrows3D(
            origins=np.zeros((3, 3)),
            vectors=0.03 * np.eye(3),
            colors=[[255, 0, 0], [0, 255, 0], [0, 0, 255]],
            radii=0.0015,
        ),
    )
    rr.log(
        "/scene/grasp_pose",
        rr.Transform3D(translation=camera_T_tcp[:3, 3], mat3x3=camera_T_tcp[:3, :3]),
        rr.Arrows3D(
            origins=np.zeros((3, 3)),
            vectors=0.03 * np.eye(3),
            colors=[[255, 0, 0], [0, 255, 0], [0, 0, 255]],
            radii=0.0015,
        ),
    )


if __name__ == "__main__":
    estimate_grasp_pose_using_icp_and_hardcoded_grasps_example()
