"""
Vision-based pick and place in Isaac Sim: connectors in a bin, with your own Iris model,
FoundationPose and antipodal grasp sampling.

A Universal Robots UR10e with an OnRobot RG2 gripper and a wrist-mounted Intel RealSense D405
picks black cable glands out of a bin of mixed connectors and places them in a row. Before each
pick, the camera captures new images:

1. The wrist camera captures a color image and a depth image of the bin.
2. Your Iris model (RF-DETR instance segmentation, trained on these connectors) segments every
   part, and the most confident black cable gland is picked next.
3. `vitreous.estimate_6dof_grasp_pose_using_custom_model_foundation_pose_and_antipodal_sampling`
   estimates the 6D pose of that gland with FoundationPose and samples antipodal grasps on its
   CAD model. It returns the best collision-free grasp.
4. The robot picks it and places it at its place pose.

Rerun shows the robot cell in 3D and the live wrist camera.

Poses are [x, y, z, rx, ry, rz] in meters and degrees. Joint angles are in degrees.

Needs the Iris package and onnxruntime: pip install telekinesis-iris onnxruntime

Before you run: start Isaac Sim with the Telekinesis extension, open
connector_bin_picking_scene.usda and press Play.

Run:
    python vision_based_pick_and_place_isaacsim_using_custom_model_foundation_pose_and_antipodal_sampling.py
"""

import urllib.request
from pathlib import Path

import numpy as np
import rerun as rr
import rerun.blueprint as rrb

from telekinesis import datatypes, vitreous
from telekinesis.iris.deploy import Model
from telekinesis.medulla.cameras import realsense
from telekinesis.synapse.robots.manipulators import universal_robots
from telekinesis.synapse.tools.parallel_grippers import onrobot
from telekinesis.tf import tftree, tfutils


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
    # The Iris model for the connectors. The ONNX file is downloaded once and cached.
    model_path = Path.home() / ".cache/telekinesis/rfdetr_seg_medium_connector.onnx"
    if not model_path.exists():
        model_path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(
            "https://assets.telekinesis.ai/examples/v1/models/rfdetr_seg_medium_connector.onnx",
            f"{model_path}.part",
        )
        Path(f"{model_path}.part").replace(model_path)
    iris_model = Model(model_path)

    # The CAD model of the black cable gland, in meters, used by FoundationPose and the grasp sampler.
    part = datatypes.Mesh3D.from_url(url="https://assets.telekinesis.ai/examples/v1/meshes/black_cable_gland.ply")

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
        for i in range(1, 3):  # the bin holds two black cable glands
            # =========================== Capture Image =========================
            # Move to the scan pose and capture a color image and a depth image.
            robot.set_cartesian_pose(scan_pose)
            rgb_image = camera.capture_image()
            depth_image = camera.capture_depth()

            # Where the camera is: the robot's current default TCP pose, then the hand-eye calibration.
            base_T_camera = robot.get_link_transforms()[robot.default_tcp] @ default_tcp_T_camera

            # =========================== Detect Workpieces ==================
            # Your Iris model segments every part in the bin and names each one. Keep the black cable glands.
            prediction = iris_model.predict(rgb_image.data, confidence_threshold=0.3)
            glands = [k for k, name in enumerate(prediction.class_names) if name == "black_cable_gland"]
            if not glands:
                print(f"No black cable glands left in the bin after {i - 1} picks.")
                break
            # Pick the most confident gland next.
            best = max(glands, key=lambda k: prediction.scores[k])
            next_mask = prediction.masks[best].astype(np.uint8)

            # Draw the masks over the live camera image: the next gland green, the other glands blue.
            labels = np.zeros(next_mask.shape, dtype=np.uint8)
            for k in glands:
                labels[prediction.masks[k]] = 2
            labels[next_mask > 0] = 1
            rr.log("/wrist_camera/image/masks", rr.SegmentationImage(labels), recording=recording)

            # =========================== Estimate Grasp Pose =================
            # Grasps should approach the bin from above. The skill takes the preferred approach axis
            # in the camera frame, so express "straight down" in the camera frame.
            down_in_camera = base_T_camera[:3, :3].T @ np.array([0.0, 0.0, -1.0])

            # FoundationPose gives the pose of the gland, and the antipodal sampler returns grasps
            # on its CAD model. grasp_pose is the best grasp, camera_T_tcp, with TCP +Z the
            # approach direction.
            grasp_pose, _, _, _, fit_score = vitreous.estimate_6dof_grasp_pose_using_custom_model_foundation_pose_and_antipodal_sampling(
                rgb_image=rgb_image,
                depth_image=depth_image,
                camera_calibration=camera_calibration,
                mesh=part,
                mask=datatypes.SegmentationImage(next_mask),
                num_grasps=300,
                alignment_axis_W=down_in_camera.tolist(),
                max_approach_angle_deg=45.0,
                min_fit_score=0.5,
            )
            base_T_grasp = base_T_camera @ grasp_pose.data
            print(f"Pick {i}: fit score {float(fit_score.data):.2f}")

            # The pick pose is the grasp itself, in the robot base frame.
            tree.add(source_name="robot_base", target_name=f"pick_{i}", transform=base_T_grasp, rot_type="mat")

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
