"""
Demonstrates model-free bin picking: SAM3 + GraspGenX in one request.

Application: picking unknown or varied parts from a bin when no CAD model
is available (mixed-SKU bins, kitting, returns handling).

The server runs the whole pipeline: SAM3 (Cornea) segments the part named
by a text prompt, its masked depth becomes a point cloud, GraspGenX
generates grasps for the Robotiq 2F-85, and grasps that would hit
neighbouring parts are dropped. The 3 most confident detections are tried
and the single best-scored collision-free grasp comes back (or empty
outputs when there is none), in the camera frame: `camera_T_hand`, the
gripper base (pass `hand_T_tcp` to get `camera_T_tcp`).

GraspGenX serves any gripper from one model: the gripper is described by
its link meshes at the fully-open and half-open states, which the synapse
gripper model provides.
"""

import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from loguru import logger

from telekinesis import datatypes, vitreous
from telekinesis.synapse.tools.parallel_grippers import robotiq


def estimate_grasp_pose_using_sam3_and_graspgenx_example():
    """Finds a collision-free grasp on a Centronics connector in a bin."""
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

    # ===================== Gripper Geometry ===================================
    # GraspGenX needs the gripper's link meshes, in its base frame, fully
    # open and half open. The synapse gripper model places them from its URDF.
    gripper = robotiq.Robotiq2F85()
    try:
        max_opening_mm = gripper.physical_max_opening_width_mm
        gripper_open = gripper.get_visual_meshes_at_opening_width(
            max_opening_mm, unit="mm"
        )
        gripper_half_open = gripper.get_visual_meshes_at_opening_width(
            max_opening_mm / 2, unit="mm"
        )
    finally:
        gripper.shutdown()

    # ===================== Run Skill ==========================================
    objects = "black connector"  # SAM3 text prompt
    selection_policy = "highest_score"  # rank detections by SAM3 score
    num_candidates = 3  # detections tried; the best grasp among them wins
    depth_max = 1.0  # m; ignore depth beyond the bin
    voxel_size = 0.002  # m; point cloud downsampling
    num_grasps = 200  # grasps GraspGenX samples per detection
    topk_num_grasps = 100  # best grasps kept per detection
    use_scene_collision = True  # drop grasps that hit neighbouring parts
    collision_threshold = 0.005  # m; minimum gripper clearance
    max_approach_angle_deg = 45.0  # max tilt from the camera's viewing axis

    grasp_pose, grasp_score, mask, detection_score, message = (
        vitreous.estimate_grasp_pose_using_sam3_and_graspgenx(
            rgb_image=rgb_image,
            depth_image=depth_image,
            camera_calibration=camera_calibration,
            objects=objects,
            gripper_open=gripper_open,
            gripper_half_open=gripper_half_open,
            selection_policy=selection_policy,
            num_candidates=num_candidates,
            depth_max=depth_max,
            voxel_size=voxel_size,
            num_grasps=num_grasps,
            topk_num_grasps=topk_num_grasps,
            use_scene_collision=use_scene_collision,
            collision_threshold=collision_threshold,
            max_approach_angle_deg=max_approach_angle_deg,
        )
    )

    # ===================== Log ================================================
    # No grasp: the pose and scores are empty, the mask is all zeros and
    # `message` says why.
    logger.info(f"grasp_pose (camera_T_hand):\n{np.round(grasp_pose.data, 4)}")
    logger.info(f"grasp_score: {grasp_score.data}")
    logger.info(f"mask: {np.count_nonzero(mask.data)} object pixels")
    logger.info(f"detection_score: {detection_score.data}")
    logger.info(f"message: {message.data!r}")
    found = len(grasp_pose.data) > 0

    # ===================== Visualization ======================================
    rr.init("estimate_grasp_pose_using_sam3_and_graspgenx_example", spawn=True)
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

    # Detection: the SAM3 mask of the chosen part.
    datatypes.visualize(mask, entity_path="/detection")

    # Image with detection and pose: the mask in green over the image and,
    # with a grasp, its 5 cm axes projected into the image (X red, Y green,
    # Z blue).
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
    if found:
        pose = grasp_pose.data[0]
        points = pose[:3, 3] + np.vstack([np.zeros(3), 0.05 * pose[:3, :3].T])
        pixels = (points @ intrinsic_matrix.T)[:, :2] / points[:, 2:]
        rr.log(
            "/image/pose",
            rr.Arrows2D(
                origins=[pixels[0]] * 3,
                vectors=pixels[1:] - pixels[0],
                colors=[[255, 0, 0], [0, 255, 0], [0, 0, 255]],
                radii=2,
            ),
        )

    # 3D scene: the coloured point cloud in the camera frame and, with a
    # grasp, its 5 cm axes and the open gripper placed at it. The skill keeps the
    # valid pixels in pixel order, so the same pixels give the colours.
    point_cloud = vitreous.convert_depth_image_to_point_cloud(
        depth_image=depth_image,
        intrinsic_matrix=intrinsic_matrix,
        depth_max=depth_max,
    )
    kept = (depth_image.depth > 0) & (depth_image.depth <= depth_max)
    datatypes.visualize(
        datatypes.PointCloud(
            positions=point_cloud.positions, colors=rgb_image.data[kept]
        ),
        entity_path="/scene/point_cloud",
    )
    if found:
        rr.log(
            "/scene/grasp_pose",
            rr.Transform3D(translation=pose[:3, 3], mat3x3=pose[:3, :3]),
            rr.Arrows3D(
                origins=np.zeros((3, 3)),
                vectors=0.05 * np.eye(3),
                colors=[[255, 0, 0], [0, 255, 0], [0, 0, 255]],
                radii=0.0025,
            ),
        )
        rr.log(
            "/scene/gripper",
            rr.Transform3D(translation=pose[:3, 3], mat3x3=pose[:3, :3]),
        )
        datatypes.visualize(gripper_open, entity_path="/scene/gripper")


if __name__ == "__main__":
    estimate_grasp_pose_using_sam3_and_graspgenx_example()
