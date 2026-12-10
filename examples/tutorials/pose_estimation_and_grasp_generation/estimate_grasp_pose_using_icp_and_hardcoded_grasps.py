"""
Demonstrates CAD-based bin picking: your segmentation model + point-to-plane ICP +
taught grasps, in one request.

Application: picking a known part (here a slotted bracket) from a bin of
identical parts, e.g. machine tending or assembly feeding.

1. Client side: a custom Iris segmentation model, trained on these parts,
   finds every part in the image. Its saved output is loaded here, so the
   example runs anywhere. The best-scoring part's mask is the input of the
   server skill.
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

import json
from pathlib import Path

import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from loguru import logger

from telekinesis import datatypes, vitreous


# TEMPORARY: local copies of the files, until they are uploaded to the assets server.
DATA = (
    Path(__file__).resolve().parents[3]
    / "data"
    / "pose_estimation_and_grasp_generation"
)


def estimate_grasp_pose_using_icp_and_hardcoded_grasps_example():
    """Finds the bracket's pose and a grasp on it."""
    # ===================== Load Data ==========================================
    # RealSense RGB-D frame of a bin of slotted brackets. The depth image
    # is stored in units of 0.1 mm; depth_scale converts it to metres.
    rgb_image = datatypes.Image.from_path(DATA / "images/bracket_bin.png")
    depth_image = datatypes.DepthImage.from_path(
        DATA / "depth_images/bracket_bin.png",
        depth_scale=0.0001,
    )

    # CAD model of the slotted bracket, in metres.
    mesh = datatypes.Mesh3D.from_path(DATA / "meshes/slotted_bracket.obj")

    # Taught Robotiq Hand-E TCP grasps in the bracket's CAD frame, preferred
    # first: each row is [x, y, z] in metres and [rx, ry, rz] xyz Euler angles
    # in degrees.
    taught_grasps = datatypes.Transforms3D.from_pose(
        json.loads((DATA / "data/slotted_bracket_taught_grasps.json").read_text())[
            "grasps"
        ]
    )

    # ===================== Camera Calibration =================================
    # RealSense colour-camera intrinsics, [[fx, 0, cx], [0, fy, cy], [0, 0, 1]].
    intrinsic_matrix = np.array(
        [
            [429.88900143880596, 0.0, 420.9985841812585],
            [0.0, 429.47734451593567, 244.810290190968],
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
    instance_labels = datatypes.SegmentationImage.from_path(
        DATA / "images/bracket_bin_instance_labels.png"
    )
    instances = json.loads((DATA / "data/bracket_bin_instances.json").read_text())[
        "instances"
    ]

    # Keep the model's best-scoring bracket (instances are ordered best first).
    bracket = instances[0]
    mask = datatypes.SegmentationImage(
        (instance_labels.data == bracket["label"]).astype(np.uint8)
    )
    logger.info(
        f"Custom model: {len(instances)} parts; using instance "
        f"{bracket['label']} (score {bracket['score']:.2f})"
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
    # The taught grasps cover both faces of the bracket, so valid grasps remain
    # whichever way up the part lies.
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

    # Detection: the bracket's mask.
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
        rr.TransformAxes3D(axis_length=0.03),
    )
    rr.log(
        "/scene/grasp_pose",
        rr.Transform3D(translation=camera_T_tcp[:3, 3], mat3x3=camera_T_tcp[:3, :3]),
        rr.TransformAxes3D(axis_length=0.03),
    )


if __name__ == "__main__":
    estimate_grasp_pose_using_icp_and_hardcoded_grasps_example()
