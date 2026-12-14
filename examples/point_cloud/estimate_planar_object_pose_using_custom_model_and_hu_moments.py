"""
Estimates a planar object pose (x, y, z, yaw) with your own Iris model and Hu
moments.

Application: bin or tray picking with a segmentation model trained on your
parts, when generic segmenters are not reliable. Here: pick the slotted
bracket whose outline best matches the part's CAD outline from a bin of
brackets.

1. Client side: your Iris model (ONNX), trained on this part, segments every
   part in the RGB image; the masks become one instance label image. Needs the
   Iris package (`pip install telekinesis-iris`) and `onnxruntime`.
2. Server side, one request
   (`vitreous.estimate_planar_object_pose_using_custom_model_and_hu_moments`):
   each part's outline (Retina) is compared with the bracket's CAD outline
   using Hu moments, and the best match's position and yaw come from Pupil.
"""

import urllib.request
from pathlib import Path

import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from loguru import logger

from telekinesis import datatypes, vitreous
from telekinesis.iris.deploy import Model

# TEMPORARY: local copy of the outline, until it is uploaded to the assets server.
DATA = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "pose_estimation_and_grasp_generation"
)


def estimate_planar_object_pose_using_custom_model_and_hu_moments_example():
    """Finds the best-matching slotted bracket in a bin by its outline."""
    # ===================== Load Data ==========================================
    # RealSense RGB-D frame of a bin of slotted brackets. The depth image is
    # stored in units of 0.1 mm; depth_scale converts it to metres.
    rgb_image = datatypes.Image.from_url(
        "https://assets.telekinesis.ai/examples/v1/images/bracket_bin_rgb.webp"
    )
    depth_image = datatypes.DepthImage.from_url(
        "https://assets.telekinesis.ai/examples/v1/depth_images/bracket_bin_depth.png",
        depth_scale=0.0001,
    )
    # Top-down outline of the bracket, rendered from its CAD model.
    template_mask = datatypes.SegmentationImage(
        datatypes.Image.from_path(DATA / "bracket_template.webp").data[..., 0]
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
    # Iris model (RF-DETR instance segmentation, trained on this part). The ONNX
    # file is downloaded once and cached.
    model_path = (
        Path.home() / ".cache/telekinesis/rfdetr_seg_small_vention_mo_gr_011_0090.onnx"
    )
    if not model_path.exists():
        model_path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(
            "https://assets.telekinesis.ai/examples/v1/models/rfdetr_seg_small_vention_mo_gr_011_0090.onnx",
            f"{model_path}.part",
        )
        Path(f"{model_path}.part").replace(model_path)
    prediction = Model(model_path).predict(rgb_image.data, confidence_threshold=0.5)

    # One label image for the skill: 0 = background, 1..N = parts, best score
    # first. `prediction.masks` holds one boolean (H, W) mask per detection.
    labels = np.zeros(depth_image.depth.shape, np.uint8)
    for label, i in enumerate(np.argsort(-prediction.scores), start=1):
        labels[prediction.masks[i] & (labels == 0)] = label
    logger.info(f"Iris found {len(prediction)} brackets in the bin")

    # ===================== Run Skill ==========================================
    # Reject the pick if no part's outline resembles the bracket.
    hu_max_distance = 0.2
    # Drop contour fragments smaller than this, in pixels.
    contour_min_area = 300

    pose, transform, mask, score, num_instances = (
        vitreous.estimate_planar_object_pose_using_custom_model_and_hu_moments(
            mask=datatypes.SegmentationImage(labels),
            depth_image=depth_image,
            camera_calibration=camera_calibration,
            template_mask=template_mask,
            hu_max_distance=hu_max_distance,
            contour_min_area=contour_min_area,
        )
    )

    # ===================== Log ================================================
    logger.info(f"pose [x, y, z, roll, pitch, yaw] (m, deg): {np.round(pose.data, 4)}")
    logger.info(f"transform (camera_T_object):\n{np.round(transform.data, 4)}")
    logger.info(f"mask: {np.count_nonzero(mask.data)} object pixels")
    logger.info(f"best Hu distance: {score.data}, num_instances: {num_instances.data}")

    # ===================== Visualization ======================================
    rr.init(
        "estimate_planar_object_pose_using_custom_model_and_hu_moments_example",
        spawn=True,
    )
    rr.send_blueprint(
        rrb.Horizontal(
            rrb.Spatial2DView(
                origin="/image", name="Image with Detection Mask and Pose"
            ),
            rrb.Spatial3DView(origin="/scene", name="3D Scene"),
            column_shares=[1, 2],
        )
    )

    # The scene is in the camera frame: X right, Y down, Z forward.
    rr.log("/scene", rr.ViewCoordinates.RDF, static=True)

    # Image: the mask in green over the image.
    datatypes.visualize(rgb_image, entity_path="/image")
    rr.log(
        "/image/detection",
        rr.AnnotationContext(
            [(0, "background", (0, 0, 0, 0)), (1, "detection", (0, 220, 120))]
        ),
        rr.SegmentationImage((mask.data > 0).astype(np.uint8), opacity=0.4),
    )

    # The pose as 8 cm axes (X red, Y green, Z blue), projected into the image
    # and in the 3D scene.
    pose_matrix = transform.data
    corners = pose_matrix[:3, 3] + np.vstack(
        [np.zeros(3), 0.08 * pose_matrix[:3, :3].T]
    )
    pixels = (corners @ intrinsic_matrix.T)[:, :2] / corners[:, 2:]
    rr.log(
        "/image/pose",
        rr.Arrows2D(
            origins=[pixels[0]] * 3,
            vectors=pixels[1:] - pixels[0],
            colors=[[255, 0, 0], [0, 255, 0], [0, 0, 255]],
            radii=2,
        ),
    )
    rr.log(
        "/scene/pose",
        rr.Transform3D(translation=pose_matrix[:3, 3], mat3x3=pose_matrix[:3, :3]),
        rr.Arrows3D(
            origins=np.zeros((3, 3)),
            vectors=0.08 * np.eye(3),  # X, Y, Z axes, 8 cm
            colors=[[255, 0, 0], [0, 255, 0], [0, 0, 255]],
            radii=0.003,
        ),
    )

    # The coloured point cloud (valid pixels within 1 m, in pixel order).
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


if __name__ == "__main__":
    estimate_planar_object_pose_using_custom_model_and_hu_moments_example()
