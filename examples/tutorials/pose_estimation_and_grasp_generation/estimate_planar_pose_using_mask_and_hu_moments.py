"""
Demonstrates planar picking from your own segmentation model + Hu moments.

Application: bin or tray picking with a segmentation model trained on
your parts, when generic segmenters are not reliable. Here: find the
50-pin Centronics connector among circular connectors, cable glands and
pilot lights.

1. Client side: a custom Iris model segments every part (instance labels).
2. Server side, one request: each part's outline (Retina) is compared with
   the connector's outline rendered from its CAD using Hu moments, and the
   best match's position and yaw come from Pupil.

Without `--iris-model`, the saved output of the custom model is used.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import rerun as rr
from loguru import logger

from telekinesis import datatypes, vitreous


def estimate_planar_pose_using_mask_and_hu_moments_example(iris_model=None, visualize=True):
    """Finds a Centronics connector in a mixed bin by its outline.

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

    # Top-down outline of the connector, rendered from its CAD model.
    template_mask = datatypes.SegmentationImage.from_path(
        str(data_dir / "centronics_connector_template_mask.png")
    )

    # ===================== Camera Calibration =================================
    # RealSense colour-camera intrinsics, [[fx, 0, cx], [0, fy, cy], [0, 0, 1]].
    camera_calibration = datatypes.CameraCalibration.from_intrinsic_matrix(
        intrinsic_matrix=[
            [435.46856689453125, 0.0, 420.7252502441406],
            [0.0, 434.5237731933594, 244.55136108398438],
            [0.0, 0.0, 1.0],
        ],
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
    instance_labels = datatypes.SegmentationImage(labels)
    logger.info(f"Custom model: {len(instances)} parts in the bin")

    # ===================== Run Skill ==========================================
    pose, transform, mask, score, num_instances = (
        vitreous.estimate_planar_pose_using_mask_and_hu_moments(
            mask=instance_labels,
            depth_image=depth_image,
            camera_calibration=camera_calibration,
            template_mask=template_mask,
            # Reject the pick if no part's outline resembles the connector.
            hu_max_distance=0.2,
            contour_min_area=300,
        )
    )

    # ===================== Log ================================================
    chosen = int(np.bincount(labels[np.asarray(mask.data) > 0]).argmax())
    class_name = next(i["class_name"] for i in instances if i["label"] == chosen)
    x, y, z, _, _, yaw = np.asarray(pose.data, float)
    logger.success(
        f"Best match: instance {chosen} ({class_name}), Hu distance "
        f"{score.data:.4f}; pick pose: x={x * 1000:.1f} mm, "
        f"y={y * 1000:.1f} mm, z={z * 1000:.1f} mm, yaw={yaw:.1f} deg"
    )
    logger.info(f"Pose (camera frame): {pose}")

    # ===================== Visualization (Optional) ===========================
    if visualize:
        rr.init("estimate_planar_pose_using_mask_and_hu_moments_example", spawn=True)
        datatypes.visualize(template_mask, entity_path="/template")
        datatypes.visualize(rgb_image, entity_path="/image")
        datatypes.visualize(instance_labels, entity_path="/image/instances")
        datatypes.visualize(mask, entity_path="/image/chosen")
        datatypes.visualize(pose, entity_path="/pose", label="pick pose")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--iris-model",
        type=Path,
        help="exported Iris segmentation model (.onnx) to run on the client",
    )
    parser.add_argument("--no-visualize", action="store_true")
    args = parser.parse_args()
    estimate_planar_pose_using_mask_and_hu_moments_example(args.iris_model, not args.no_visualize)
