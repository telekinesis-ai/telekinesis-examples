"""
Demonstrates CAD-based bin picking: your segmentation model + point-to-plane ICP +
taught grasps, in one request.

Application: picking a known part (here a 50-pin Centronics connector)
from a bin of mixed parts, e.g. machine tending or assembly feeding.

1. Client side: a custom Iris segmentation model, trained on these parts,
   finds every part in the image. Its Centronics mask is the input of the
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

Without `--iris-model`, the saved output of the custom model is used.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import rerun as rr
from loguru import logger

from telekinesis import datatypes, vitreous


def estimate_grasp_pose_using_icp_and_hardcoded_grasps_example(iris_model=None, visualize=True):
    """Finds the connector's pose and a grasp on it.

    Args:
        iris_model: Path of an exported Iris segmentation model (`.onnx`) to
            run on the client. Without it, that model's saved output is used.
        visualize: Whether to show the result in the rerun viewer.
    """
    # ===================== Load Data ==========================================
    examples_url = "https://assets.telekinesis.ai/examples/v1"
    data_dir = (
        Path(__file__).resolve().parents[3] / "data" / "pose_estimation_and_grasp_generation"
    )

    # RealSense D4xx RGB-D frame of a bin of mixed connectors. The depth
    # image is stored in millimetres; depth_scale converts it to metres.
    rgb_image = datatypes.Image.from_url(
        f"{examples_url}/images/male_pin_connector_binpicking.png"
    )
    depth_image = datatypes.DepthImage.from_url(
        f"{examples_url}/depth_images/male_pin_connector_binpicking.png",
        depth_scale=0.001,
    )

    # CAD model of the 50-pin male Centronics connector, in metres.
    mesh = datatypes.Mesh3D.from_url(f"{examples_url}/meshes/male_pin_connector.obj")

    # Taught Robotiq Hand-E TCP grasps in the connector's CAD frame, preferred
    # first: each row is [x, y, z] in metres and [rx, ry, rz] xyz Euler angles
    # in degrees.
    taught_grasps = datatypes.Transforms3D.from_pose(
        json.loads((data_dir / "centronics_connector_taught_grasps.json").read_text())[
            "grasps"
        ]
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

    # ===================== Segment Parts (Client Side) ========================
    # The custom Iris model labels every part: 0 = background, 1..N = parts,
    # best score first. With `iris_model` it runs here; without it, that
    # same model's saved output is loaded, so the example runs anywhere.
    if iris_model is None:
        labels = np.asarray(
            datatypes.SegmentationImage.from_path(
                str(data_dir / "mixed_connectors_bin_instance_labels.png")
            ).data,
            np.uint8,
        )
        instances = json.loads(
            (data_dir / "mixed_connectors_bin_instances.json").read_text()
        )["instances"]
    else:
        from telekinesis.iris.deploy import Model  # pylint: disable=import-outside-toplevel

        prediction = Model(iris_model).predict(
            np.asarray(rgb_image.data), confidence_threshold=0.3
        )
        labels = np.zeros(prediction.masks.shape[1:], np.uint8)
        instances = []
        for label, index in enumerate(np.argsort(-prediction.scores), start=1):
            labels[prediction.masks[index] & (labels == 0)] = label
            class_name = (
                prediction.class_names[index]
                if prediction.class_names
                else str(prediction.class_ids[index])
            )
            instances.append(
                {"label": label, "class_name": class_name, "score": float(prediction.scores[index])}
            )

    # Keep the model's best Centronics connector.
    connector = next(i for i in instances if i["class_name"].startswith("50_pin_male"))
    mask = datatypes.SegmentationImage((labels == connector["label"]).astype(np.uint8))
    logger.info(
        f"Custom model: {len(instances)} parts; using Centronics instance "
        f"{connector['label']} (score {connector['score']:.2f})"
    )

    # ===================== Run Skill ==========================================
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
            # Poses come back in the camera frame. The camera looks down into
            # the bin, so dropping grasps that approach more than 45 deg off
            # its viewing axis keeps grasps that come from above.
            max_approach_angle_deg=45.0,
            # Fail if less than half of the part's points lie on the posed CAD.
            min_fit_score=0.5,
        )
    )

    # ===================== Log ================================================
    # The connector looks almost the same turned 180 deg about its face
    # normal, so ICP (depth only) may return that twin pose. Both give valid
    # grasps because the taught grasps cover both ways up.
    logger.success(
        f"{len(grasp_scores.data)} grasps, CAD fit {fit_score.data:.2f}, "
        f"best grasp score {grasp_scores.data[0]:.2f}"
    )
    logger.info(f"Object pose (camera_T_object):\n{np.round(object_pose.data, 4)}")
    logger.info(f"Best grasp (camera_T_tcp):\n{np.round(grasp_pose.data, 4)}")

    # ===================== Visualization (Optional) ===========================
    if visualize:
        rr.init("estimate_grasp_pose_using_icp_and_hardcoded_grasps_example", spawn=True)
        datatypes.visualize(rgb_image, entity_path="/image")
        datatypes.visualize(mask, entity_path="/image/mask")

        # The scene as a point cloud in the camera frame.
        depth = np.asarray(depth_image.depth)
        rows, cols = np.nonzero((depth > 0) & (depth < 1.0))
        pixels = np.column_stack((cols, rows, np.ones(len(rows))))
        positions = (pixels @ np.linalg.inv(intrinsic_matrix).T) * depth[rows, cols, None]
        scene_cloud = datatypes.PointCloud(
            positions=positions.astype(np.float32),
            colors=np.asarray(rgb_image.data)[rows, cols],
        )
        datatypes.visualize(scene_cloud, entity_path="/scene/points")

        # The CAD at the estimated pose and the best 5 grasps (already in
        # the camera frame).
        camera_T_object = np.asarray(object_pose.data)
        vertices = np.asarray(mesh.vertex_positions)
        datatypes.visualize(
            datatypes.Mesh3D(
                vertex_positions=vertices @ camera_T_object[:3, :3].T + camera_T_object[:3, 3],
                triangle_indices=np.asarray(mesh.triangle_indices),
            ),
            entity_path="/scene/cad",
        )
        datatypes.visualize(
            datatypes.Transforms3D(np.asarray(grasp_poses.data)[:5]),
            entity_path="/scene/grasps",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--iris-model",
        type=Path,
        help="exported Iris segmentation model (.onnx) to run on the client",
    )
    parser.add_argument("--no-visualize", action="store_true")
    args = parser.parse_args()
    estimate_grasp_pose_using_icp_and_hardcoded_grasps_example(args.iris_model, not args.no_visualize)
