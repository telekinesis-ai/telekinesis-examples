"""
Vision-based pick and place in Isaac Sim, with your own Iris model and Hu moments.

A Universal Robots UR10e with an OnRobot RG2 gripper and a wrist-mounted Intel RealSense D405
detects three Vention brackets on a Vention table and places them in a row. Before each pick, the
camera captures new images:

1. The wrist camera captures a color image and a depth image of the workpieces.
2. Your Iris model (RF-DETR instance segmentation, trained on simulation renders of the bracket)
   segments every bracket in the color image, and the leftmost one is picked next.
3. `vitreous.estimate_planar_object_pose_using_custom_model_and_hu_moments` checks that its
   outline matches the bracket (Hu moments) and returns its planar pose: position and yaw.
4. The robot picks it and places it at its place pose.

Rerun shows the robot cell in 3D and the live wrist camera.

Poses are [x, y, z, rx, ry, rz] in meters and degrees. Joint angles are in degrees.

Needs the Iris package and onnxruntime: pip install telekinesis-iris onnxruntime

Before you run: start Isaac Sim with the Telekinesis extension, open
vision_based_pick_and_place_scene.usda and press Play.

Run:
    python vision_based_pick_and_place_isaacsim_using_custom_model_and_hu_moments.py
"""

import urllib.request
from pathlib import Path

import numpy as np
import rerun as rr
import rerun.blueprint as rrb

from telekinesis import datatypes, vitreous
from telekinesis.iris.deploy import Model
from telekinesis.medulla.cameras import realsense
from telekinesis.synapse import grasps
from telekinesis.synapse.robots.manipulators import universal_robots
from telekinesis.synapse.tools.parallel_grippers import onrobot
from telekinesis.tf import tftree, tfutils

# TEMPORARY: local copy of the bracket outline, until it is uploaded to the assets server.
DATA = Path(__file__).resolve().parents[3] / "data" / "pose_estimation_and_grasp_generation"


def main():
    """Find the workpieces with the wrist camera, then pick and place each one in Isaac Sim."""

    # =========================== Open Rerun =====================================
    # Two views: the robot cell in 3D, and the live wrist camera.
    rr.init(application_id="vision_pick_and_place", spawn=True)
    recording = rr.get_global_data_recording()
    rr.send_blueprint(
        rrb.Horizontal(
            rrb.Spatial3DView(name="Robot cell", origin="/", contents=["+ /**", "- /wrist_camera/**"]),
            rrb.Spatial2DView(name="Wrist camera", origin="/wrist_camera/image"),
        ),
        recording=recording,
    )

    # =========================== Create TF Tree =================================
    # The TF tree stores every pose. Its root, "world", is the table:
    #   world -> robot_base -> place_i            where to put each workpiece
    #                       -> part_i -> pick_i   added when the workpieces are detected
    tree = tftree.TransformTree(root_name="world")

    # The robot base on the table. The robot is turned 180 degrees to face the table.
    tree.add(source_name="world", target_name="robot_base", transform=[-0.0852, 0.0178, 0.3765, 0, 0, 180], rot_type="deg")

    # Where the gripper places each workpiece, in the robot base frame: a row on the table.
    tree.add(source_name="robot_base", target_name="place_1", transform=[0.25, 0.4, 0, 180, 0, 0], rot_type="deg")
    tree.add(source_name="robot_base", target_name="place_2", transform=[0.34, 0.4, 0, 180, 0, 0], rot_type="deg")
    tree.add(source_name="robot_base", target_name="place_3", transform=[0.42, 0.4, 0, 180, 0, 0], rot_type="deg")

    # Every image is captured from the same scan pose: the camera 0.4 m above the workpieces,
    # with the tool pointing down.
    scan_pose = [0.75, -0.25, 0.194, 180, 0, -90]

    # The hand-eye calibration: the camera pose relative to the robot's default TCP (the flange),
    # calibrated with the default TCP active. On a real robot you measure it, here it is read from
    # the scene.
    default_tcp_T_camera = tfutils.pose_to_transformation_matrix([-0.0093, -0.0844, 0.0425, -19.73, -0.90, -1.66], rot_type="deg")

    # =========================== Show Table in Rerun ============================
    # Only for Rerun: in Isaac Sim the table is already part of the scene.
    table = datatypes.Mesh3D.from_url(url="https://assets.telekinesis.ai/usd/props/tables/telekinesis_office_vention_table_1.usdz")
    datatypes.visualize(table, entity_path="table/mesh", recording=recording)

    # =========================== Connect Robot ==================================
    # Use the robot's prim path from the Isaac Sim Stage tree.
    robot = universal_robots.UniversalRobotsUR10E(name="ur10e")
    robot.connect(simulation_prim_path="/World/telekinesis_office_vention_table_1/vention_table/UR_mounting_plate/robot_mount/UR10e_assembly/UR10e")
    robot.set_joint_positions(joint_positions=[-180, -90, 90, -90, -90, 0])  # home, above the table

    # =========================== Attach Gripper =================================
    # The gripper sits 17.5 mm out from the robot flange.
    gripper = onrobot.OnRobotRG2()
    gripper.connect(simulation_prim_path="/World/telekinesis_office_vention_table_1/vention_table/UR_mounting_plate/robot_mount/UR10e_assembly/RG2")
    robot.attach_tool(tool=gripper, transform=[0.0, 0.0, 0.0175, 0, 0, 0])

    # =========================== Add TCP ========================================
    # The Tool Center Point (TCP) is the point between the closed fingertips, 0.23 m from the
    # flange. From now on, every pose the robot moves to is a pose of this point.
    robot.add_tcp(name="gripper_tcp", transform=[0.0, 0.0, 0.23, 0, 0, 0], set_active=True)

    # Show the robot and gripper in Rerun. They follow the robot in Isaac Sim.
    robot.visualize_rerun(
        recording_stream=recording,
        transform_in_world=tree.lookup_transform(source_name="world", target_name="robot_base"),
        rot_type="mat",
    )

    # =========================== Connect Camera =================================
    # An Intel RealSense D405 mounted on the robot wrist. Ask for 1280x720 color images before
    # connecting, so the image size is known before the first capture.
    camera = realsense.RealSenseD405(name="camera")
    camera.set_parameter("stream_profile", realsense.StreamProfile.from_strings("color", 1280, 720, "rgb8", 0))
    camera.connect(simulation_prim_path="/World/telekinesis_office_vention_table_1/vention_table/UR_mounting_plate/robot_mount/UR10e_assembly/wrist_camera/D405")

    # The camera calibration, needed to turn pixels and depth into 3D. The simulated camera has
    # no lens distortion.
    color_profile = next(p for p in camera.get_parameter("stream_profile") if p.stream_type.name == "color")
    intrinsic_matrix, _ = camera.get_parameter("intrinsics")
    camera_calibration = datatypes.CameraCalibration.from_intrinsic_matrix(intrinsic_matrix, width=color_profile.width, height=color_profile.height)

    # Stream the camera image and show it live in Rerun while the robot works. The stream runs in
    # the background; the single captures below are still safe while it runs.
    camera.start_image_stream(max_rate_hz=5.0)
    camera.visualize_rerun("image", recording_stream=recording, entity_path="/wrist_camera")

    # =========================== Prepare ========================================
    # The Iris model, trained on simulation renders of the bracket. The ONNX file is downloaded
    # once and cached.
    model_path = Path.home() / ".cache/telekinesis/rfdetr_seg_small_vention_mo_gr_011_0090.onnx"
    if not model_path.exists():
        model_path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(
            "https://assets.telekinesis.ai/examples/v1/models/rfdetr_seg_small_vention_mo_gr_011_0090.onnx",
            f"{model_path}.part",
        )
        Path(f"{model_path}.part").replace(model_path)
    iris_model = Model(model_path)

    # The top-down outline of the bracket, rendered from its CAD model. Hu moments compare it
    # with the outline of every detected part.
    template_mask = datatypes.SegmentationImage(datatypes.Image.from_path(DATA / "bracket_template.webp").data[..., 0])

    # The gripper closes onto the bracket this deep below its top surface, in meters.
    grasp_depth = 0.006

    # A parallel gripper grips the same way when turned 180 degrees, so every grasp has a twin.
    grasp_symmetry = grasps.SymmetricGrasp(symmetry_axis=(0, 0, 1), fold=2)

    # Mask colors on the live camera image: the workpiece picked next, and the others.
    rr.log(
        "/wrist_camera/image/masks",
        rr.AnnotationContext([(0, "background", (0, 0, 0, 0)), (1, "next part", (0, 200, 0)), (2, "other parts", (0, 120, 255))]),
        static=True,
        recording=recording,
    )

    try:
        # Capture new images before every pick: each workpiece is detected where it lies now,
        # even if an earlier pick nudged it. One workpiece per round, one place pose each.
        for i in range(1, 4):
            # =========================== Capture Image =========================
            # Move to the scan pose and capture a color image and a depth image.
            robot.set_cartesian_pose(scan_pose)
            rgb_image = camera.capture_image()
            depth_image = camera.capture_depth()

            # Where the camera is: the robot's current default TCP pose, then the hand-eye calibration.
            base_T_camera = robot.get_link_transforms()[robot.default_tcp] @ default_tcp_T_camera

            # =========================== Detect Workpieces ==================
            # Your Iris model segments every bracket and returns one mask per detection.
            prediction = iris_model.predict(rgb_image.data, confidence_threshold=0.5)
            masks = [mask.astype(np.uint8) for mask in prediction.masks]
            if not masks:
                print(f"No workpieces left on the table after {i - 1} picks.")
                break
            # Pick the leftmost workpiece next, so the workpieces are always picked in the same order.
            next_mask = min(masks, key=lambda mask: np.where(mask)[1].mean())

            # =========================== Estimate Workpiece Pose =================
            # The brackets are identical, so Hu moments cannot rank them: send only the next
            # workpiece (label 1). The skill checks that its outline matches the bracket
            # (hu_max_distance) and returns its pose in the camera frame. The workpieces lie
            # flat, so the pose is a position and a yaw; z is the top surface of the bracket.
            pose, camera_T_part, _, _, _ = vitreous.estimate_planar_object_pose_using_custom_model_and_hu_moments(
                mask=datatypes.SegmentationImage(next_mask),
                depth_image=depth_image,
                camera_calibration=camera_calibration,
                template_mask=template_mask,
                hu_max_distance=0.2,
                contour_min_area=300,
            )
            base_T_part = base_T_camera @ camera_T_part.data

            # Draw the masks over the live camera image: the next workpiece green, the others blue.
            labels = np.zeros(next_mask.shape, dtype=np.uint8)
            for mask in masks:
                labels[mask > 0] = 2
            labels[next_mask > 0] = 1
            rr.log("/wrist_camera/image/masks", rr.SegmentationImage(labels), recording=recording)

            # Keep only the position and the rotation about Z (yaw) in the robot base frame.
            yaw = np.degrees(np.arctan2(base_T_part[1, 0], base_T_part[0, 0]))
            x, y, z = base_T_part[:3, 3]
            tree.add(source_name="robot_base", target_name=f"part_{i}", transform=[x, y, z, 0, 0, yaw], rot_type="deg")

            # The grasp: the gripper points down onto the workpiece, `grasp_depth` below its top surface.
            base_T_part = tree.lookup_transform(source_name="robot_base", target_name=f"part_{i}")
            base_T_grasp = base_T_part @ tfutils.pose_to_transformation_matrix([0, 0, -grasp_depth, 180, 0, 0], rot_type="deg")

            # Of the grasp and its twin, use the one whose X axis points along +X of the robot
            # base, so the wrist never turns more than 90 degrees.
            best_grasp = grasp_symmetry.rank_by_desired_orientation(
                grasp_symmetry.equivalent_orientations(base_T_grasp),
                pick_point_axis=0,
                target_direction=(1, 0, 0),
            )[0]
            tree.add(source_name=f"part_{i}", target_name=f"pick_{i}", transform=np.linalg.inv(base_T_part) @ best_grasp)

            # Show the frames in Rerun.
            tree.visualize_rerun(axis_len=0.05, recording_stream=recording)

            # The robot is about to move, so the masks no longer match the live image: remove them.
            rr.log("/wrist_camera/image/masks", rr.Clear(recursive=False), recording=recording)

            # =========================== Pick and Place =========================
            # Read the pick and place poses from the TF tree, in the robot base frame.
            pick = tree.lookup_transform(source_name="robot_base", target_name=f"pick_{i}", rot_type="deg")
            place = tree.lookup_transform(source_name="robot_base", target_name=f"place_{i}", rot_type="deg")

            # Pick: open the gripper, move 0.1 m above the workpiece, go down, close the gripper,
            # lift. pick() always opens the gripper first.
            robot.pick(pick_pose=pick, approach_offset_z=0.1)

            # Place: move 0.1 m above the place pose, go down, open the gripper, lift.
            robot.place(place_pose=place, approach_offset_z=0.1)

            # Move the workpiece in the TF tree to where it was placed, so Rerun shows it there.
            base_T_placed_part = (
                tree.lookup_transform(source_name="robot_base", target_name=f"place_{i}")
                @ tree.lookup_transform(source_name=f"pick_{i}", target_name=f"part_{i}")
            )
            tree.update(source_name=f"part_{i}", transform=base_T_placed_part, rot_type="mat")
            tree.visualize_rerun(axis_len=0.05, recording_stream=recording)

        robot.set_joint_positions(joint_positions=[-180, -90, 90, -90, -90, 0])  # home
    finally:
        # Always disconnect and shut down, even if a step above fails. Disconnecting the camera
        # also stops its stream and the live view.
        camera.disconnect()
        gripper.disconnect()
        robot.disconnect()
        robot.shutdown()
        gripper.shutdown()
        camera.shutdown()


if __name__ == "__main__":
    main()
