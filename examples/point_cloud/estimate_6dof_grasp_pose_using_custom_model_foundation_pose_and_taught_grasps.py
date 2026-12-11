"""
Estimates a 6-DoF grasp pose for a Centronics connector with your own Iris model,
FoundationPose and taught grasps.

Application: picking a known part (here a Centronics connector) from a bin of
mixed parts, e.g. machine tending or assembly feeding.

1. Client side: your Iris model (ONNX), trained on these parts, segments every
   part in the RGB image. The mask of the best Centronics connector is the input of the
   server skill. Needs the Iris package (`pip install telekinesis-iris`) and
   `onnxruntime`.
2. Server side, one request (`vitreous.estimate_6dof_grasp_pose_using_custom_model_foundation_pose_and_taught_grasps`):
   - FoundationPose fits the CAD to the part's mask from the colour and
     depth images.
   - taught grasps, given in the part's CAD frame, are moved to the
     estimated pose. They are only valid for the gripper and TCP they were
     taught with (here a Robotiq Hand-E).
   - Grasps approaching more than `max_approach_angle_deg` off the camera's
     viewing axis are dropped and the rest are ranked. Every pose comes
     back in the camera frame (`camera_T_object`, `camera_T_tcp`).
"""

import urllib.request
from pathlib import Path

import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from loguru import logger

from telekinesis import datatypes, vitreous
from telekinesis.iris.deploy import Model


def taught_grasps_for_centronics_connector() -> datatypes.Transforms3D:
    """Returns the taught Robotiq Hand-E TCP grasps, preferred first.

    Each row is [x, y, z] in metres and [rx, ry, rz] xyz Euler angles in
    degrees, in the Centronics connector's CAD frame. The first four close
    across the connector's long side, the rest across its short side.
    """
    return datatypes.Transforms3D.from_pose(
        [
            [-0.031, 0.0202, 0.001, 180.0, 0.0, 180.0],
            [0.031, 0.0202, -0.001, 0.0, 0.0, 0.0],
            [-0.02, 0.0202, 0.001, 180.0, 0.0, 180.0],
            [0.02, 0.0202, -0.001, 0.0, 0.0, 0.0],
            [0.0, 0.0452, -0.0055, 180.0, 0.0, 90.0],
            [0.0, 0.0452, 0.0055, 0.0, 0.0, 90.0],
            [0.0, 0.0462, -0.0055, 180.0, 0.0, -90.0],
            [0.0, 0.0462, 0.0055, 0.0, 0.0, -90.0],
            [0.0, 0.0462, -0.004, 180.0, 0.0, 90.0],
            [0.0, 0.0462, 0.004, 0.0, 0.0, 90.0],
            [0.0, 0.0462, -0.004, 180.0, 0.0, -90.0],
            [0.0, 0.0462, 0.004, 0.0, 0.0, -90.0],
        ]
    )


def estimate_6dof_grasp_pose_using_custom_model_foundation_pose_and_taught_grasps_example():
    """Finds the Centronics connector's pose and a grasp on it."""
    # ===================== Load Data ==========================================
    # RealSense D4xx RGB-D frame of a bin of mixed connectors. The depth image
    # is stored in millimetres; depth_scale converts it to metres.
    rgb_image = datatypes.Image.from_url(
        "https://assets.telekinesis.ai/examples/v1/images/connector_bin_rgb.webp"
    )
    depth_image = datatypes.DepthImage.from_url(
        "https://assets.telekinesis.ai/examples/v1/depth_images/connector_bin_depth.png",
        depth_scale=0.001,
    )

    # CAD model of the Centronics connector, in metres.
    mesh = datatypes.Mesh3D.from_url(
        "https://assets.telekinesis.ai/examples/v1/meshes/male_pin_connector.ply"
    )

    # Taught Robotiq Hand-E grasps in the Centronics connector's CAD frame, preferred first.
    taught_grasps = taught_grasps_for_centronics_connector()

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
    # Iris model (RF-DETR instance segmentation, trained on these parts). The
    # ONNX file is downloaded once and cached.
    model_path = Path.home() / ".cache/telekinesis/rfdetr_seg_medium_connector.onnx"
    if not model_path.exists():
        model_path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(
            "https://assets.telekinesis.ai/examples/v1/models/rfdetr_seg_medium_connector.onnx",
            f"{model_path}.part",
        )
        Path(f"{model_path}.part").replace(model_path)
    prediction = Model(model_path).predict(rgb_image.data, confidence_threshold=0.5)

    # The best Centronics connector; `prediction.masks` holds one boolean (H, W) mask per
    # detection.
    candidates = [
        i
        for i, name in enumerate(prediction.class_names)
        if name == "50_pin_male_Centronics_connector"
    ]
    if not candidates:
        raise RuntimeError("Iris found no Centronics connector in the image.")
    best = max(candidates, key=lambda i: prediction.scores[i])
    mask = datatypes.SegmentationImage(prediction.masks[best].astype(np.uint8))
    logger.info(
        f"Iris: {len(prediction)} parts, {len(candidates)} Centronics connector(s)"
    )

    # ===================== Run Skill ==========================================
    # Drop grasps tilted more than this off the camera's viewing axis.
    max_approach_angle_deg = 45.0
    # Fail if less than half of the part's points lie on the posed CAD.
    min_fit_score = 0.5

    grasp_pose, grasp_poses, grasp_scores, object_pose, fit_score = (
        vitreous.estimate_6dof_grasp_pose_using_custom_model_foundation_pose_and_taught_grasps(
            rgb_image=rgb_image,
            depth_image=depth_image,
            camera_calibration=camera_calibration,
            mesh=mesh,
            mask=mask,
            hardcoded_grasps=taught_grasps,
            max_approach_angle_deg=max_approach_angle_deg,
            min_fit_score=min_fit_score,
        )
    )

    # ===================== Log ================================================
    logger.info(f"grasp_pose (camera_T_tcp):\n{np.round(grasp_pose.data, 4)}")
    logger.info(f"object_pose (camera_T_object):\n{np.round(object_pose.data, 4)}")
    logger.info(f"{len(grasp_scores.data)} grasps, best score {grasp_scores.data[0]}")
    logger.info(f"fit_score: {fit_score.data}")

    # ===================== Visualization ======================================
    rr.init(
        "estimate_6dof_grasp_pose_using_custom_model_foundation_pose_and_taught_grasps_example",
        spawn=True,
    )
    rr.send_blueprint(
        rrb.Horizontal(
            rrb.Spatial2DView(
                origin="/image",
                name="Image with Detection Mask and Foundation Pose",
            ),
            rrb.Spatial3DView(origin="/scene", name="3D Scene with Taught Grasp Pose"),
            column_shares=[1, 2],
        )
    )

    # The scene is in the camera frame: X right, Y down, Z forward.
    rr.log("/scene", rr.ViewCoordinates.RDF, static=True)

    # The mask in green over the image.
    datatypes.visualize(rgb_image, entity_path="/image")
    rr.log(
        "/image/detection",
        rr.AnnotationContext(
            [(0, "background", (0, 0, 0, 0)), (1, "detection", (0, 220, 120))]
        ),
        rr.SegmentationImage(mask.data, opacity=0.4),
    )

    # Image: the FoundationPose object pose as 8 cm axes (X red, Y green, Z blue)
    # projected into the image.
    corners = object_pose.data[:3, 3] + np.vstack(
        [np.zeros(3), 0.08 * object_pose.data[:3, :3].T]
    )
    pixels = (corners @ intrinsic_matrix.T)[:, :2] / corners[:, 2:]
    rr.log(
        "/image/object_pose",
        rr.Arrows2D(
            origins=[pixels[0]] * 3,
            vectors=pixels[1:] - pixels[0],
            colors=[[255, 0, 0], [0, 255, 0], [0, 0, 255]],
            radii=2,
        ),
    )

    # 3D scene: the grasp pose (camera_T_tcp) as 8 cm axes (X red, Y green,
    # Z blue; Z is the approach direction).
    rr.log(
        "/scene/grasp_pose",
        rr.Transform3D(
            translation=grasp_pose.data[:3, 3], mat3x3=grasp_pose.data[:3, :3]
        ),
        rr.Arrows3D(
            origins=np.zeros((3, 3)),
            vectors=0.08 * np.eye(3),  # X, Y, Z axes, 8 cm
            colors=[[255, 0, 0], [0, 255, 0], [0, 0, 255]],
            radii=0.003,
        ),
    )

    # The coloured point cloud (valid pixels within 1 m, in pixel order) and the
    # CAD at the estimated pose.
    point_cloud = vitreous.convert_depth_image_to_point_cloud(
        depth_image=depth_image, intrinsic_matrix=intrinsic_matrix, depth_max=1.0
    )
    kept = (depth_image.depth > 0) & (depth_image.depth <= 1.0)
    datatypes.visualize(
        datatypes.PointCloud(
            positions=point_cloud.positions, colors=rgb_image.data[kept]
        ),
        entity_path="/scene/point_cloud",
    )
    rr.log(
        "/scene/model",
        rr.Transform3D(
            translation=object_pose.data[:3, 3], mat3x3=object_pose.data[:3, :3]
        ),
    )
    datatypes.visualize(mesh, entity_path="/scene/model")


if __name__ == "__main__":
    estimate_6dof_grasp_pose_using_custom_model_foundation_pose_and_taught_grasps_example()
