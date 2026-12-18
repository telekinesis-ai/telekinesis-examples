"""
6-DoF grasp pose estimation in Isaac Sim, with your own Iris model, ICP and antipodal sampling.

A Universal Robots UR10e with an OnRobot RG2 gripper and a wrist-mounted Intel RealSense D405
detects three workpieces on a Vention table and places them in a row. Before each pick, the
camera captures new images:

1. The wrist camera captures a color image and a depth image of the workpieces.
2. `vitreous.estimate_grasp_pose_using_custom_detector_icp_antipodal` runs your Iris
   model (RF-DETR instance segmentation, trained on simulation renders of the workpiece) on the
   color image. Point-to-plane ICP fits the CAD model of the workpiece to its masked depth points,
   and an antipodal sampler places grasps on opposite surfaces of the CAD model that the fingers
   can squeeze.
3. The best grasp comes back in the camera frame. The robot picks the workpiece with it and
   places it at its place pose.

Rerun shows the robot cell in 3D and the live wrist camera.

Poses are [x, y, z, rx, ry, rz] in meters and degrees. Joint angles are in degrees.

WARNING: This example does not run without the Iris RF-DETR support: pip install "telekinesis-ai[iris-rfdetr]"

Before you run: start Isaac Sim with the Telekinesis extension and open
vision_based_pick_and_place_scene.usda.

Run:
    python vision_based_pick_and_place_isaacsim_using_icp_and_antipodal_sampling.py
"""

import urllib.request
from pathlib import Path

import numpy as np
import rerun as rr
import rerun.blueprint as rrb

from telekinesis import datatypes, vitreous
from telekinesis.medulla.cameras import realsense
from telekinesis.synapse import grasps
from telekinesis.synapse.robots.manipulators import universal_robots
from telekinesis.synapse.tools.parallel_grippers import onrobot
from telekinesis.tf import tftree, tfutils


def main():
    """Find the workpieces with the wrist camera, then pick and place each one in Isaac Sim."""

    # =========================== Open Rerun =====================================
    # Two views: the robot cell in 3D, and the live wrist camera.
    rr.init(application_id="grasp_pose_estimation_6dof", spawn=True)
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

    # The Tool Center Point (TCP) is the point between the closed fingertips, 0.23 m from the flange.
    tcp_offset = [0.0, 0.0, 0.23, 0, 0, 0]

    # The hand-eye calibration: the camera pose relative to the robot's default TCP (the flange),
    # calibrated with the default TCP active. Replace with your camera's pose from the calibration.
    # The scene comes with a calibrated camera, so this pose is read from the scene.
    default_tcp_T_camera = tfutils.pose_to_transformation_matrix([-0.0093, -0.0844, 0.0425, -19.73, -0.90, -1.66], rot_type="deg")

    # Every image is captured from the same scan pose. The camera sits tilted on the wrist, so the
    # scan pose is the TCP pose that puts the camera 0.4 m above the workpieces, looking straight
    # down. Every workpiece is then seen from above, and none is cut off by the gripper.
    base_T_scan_camera = tfutils.pose_to_transformation_matrix([0.72, -0.16, 0.40, 180, 0, -90], rot_type="deg")
    scan_pose = tfutils.transformation_matrix_to_pose(
        base_T_scan_camera @ tfutils.invert_transformation_matrix(default_tcp_T_camera) @ tfutils.pose_to_transformation_matrix(tcp_offset, rot_type="deg"),
        rot_type="deg",
    )

    # =========================== Show Table in Rerun ============================
    # Only for Rerun: in Isaac Sim the table is already part of the scene.
    table = datatypes.Mesh3D.from_url(url="https://assets.telekinesis.ai/usd/props/tables/telekinesis_office_vention_table_1.usdz")
    datatypes.visualize(table, entity_path="table/mesh", recording=recording)

    # =========================== Connect Robot ==================================
    # Replace with your robot's prim path in the Stage tree.
    robot = universal_robots.UniversalRobotsUR10E(name="ur10e")
    robot.connect(simulation_prim_path="/World/telekinesis_office_vention_table_1/vention_table/UR_mounting_plate/robot_mount/UR10e_assembly/UR10e")
    robot.set_joint_positions(joint_positions=[-180, -90, 90, -90, -90, 0])  # home, above the table

    # =========================== Attach Gripper =================================
    # The gripper sits 17.5 mm out from the robot flange. Replace with your gripper's prim path in the Stage tree.
    gripper = onrobot.OnRobotRG2()
    gripper.connect(simulation_prim_path="/World/telekinesis_office_vention_table_1/vention_table/UR_mounting_plate/robot_mount/UR10e_assembly/RG2")
    robot.attach_tool(tool=gripper, transform=[0.0, 0.0, 0.0175, 0, 0, 0])

    # =========================== Add TCP ========================================
    # From now on, every pose the robot moves to is a pose of the TCP.
    robot.add_tcp(name="gripper_tcp", transform=tcp_offset, set_active=True)

    # Show the robot and gripper in Rerun. They follow the robot in Isaac Sim.
    robot.visualize_rerun(
        recording_stream=recording,
        transform_in_world=tree.lookup_transform(source_name="world", target_name="robot_base"),
        rot_type="mat",
    )

    # =========================== Connect Camera =================================
    # An Intel RealSense D405 mounted on the robot wrist. Ask for 1280x720 color images before
    # connecting, so the image size is known before the first capture. Replace with your camera's
    # prim path in the Stage tree.
    camera = realsense.RealSenseD405(name="camera")
    camera.set_parameter("stream_profile", realsense.StreamProfile.from_strings("color", 1280, 720, "rgb8", 0))
    camera.connect(simulation_prim_path="/World/telekinesis_office_vention_table_1/vention_table/UR_mounting_plate/robot_mount/UR10e_assembly/wrist_camera/D405")

    # The camera calibration, needed to turn pixels and depth into 3D. The simulated camera has
    # no lens distortion.
    color_profile = next(p for p in camera.get_parameter("stream_profile") if p.stream_type.name == "color")
    intrinsic_matrix, _ = camera.get_parameter("intrinsics")
    camera_calibration = datatypes.CameraCalibration.from_intrinsic_matrix(intrinsic_matrix, width=color_profile.width, height=color_profile.height)

    # Stream the camera image and show it live in Rerun while the robot works. The stream runs in
    # the background; the single captures below still work while it runs.
    camera.start_image_stream(max_rate_hz=5.0)
    camera.visualize_rerun("image", recording_stream=recording, entity_path="/wrist_camera")

    # =========================== Prepare ========================================
    # Your Iris model, trained on simulation renders of the workpiece. The ONNX file is downloaded
    # once and cached. The skill runs it on your machine.
    model_path = Path.home() / ".cache/telekinesis/models/rfdetr_seg_small_vention_mo_gr_011_0090.onnx"
    if not model_path.exists():
        model_path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(
            "https://assets.telekinesis.ai/examples/v1/models/rfdetr_seg_small_vention_mo_gr_011_0090.onnx",
            f"{model_path}.part",
        )
        Path(f"{model_path}.part").replace(model_path)

    # The CAD model of the workpiece, in meters, used by ICP and the grasp sampler.
    part = datatypes.Mesh3D.from_url(url="https://assets.telekinesis.ai/usd/props/vention_parts/MO-GR-011-0090.usd")

    # The center of the CAD model, in the workpiece frame.
    part_center = np.asarray(part.vertex_positions).mean(axis=0)

    # The TCP closes this far above the grasp point, in meters, along the approach axis.
    grasp_lift = 0.006

    # A parallel gripper grips the same way when turned 180 degrees, so every grasp has a twin.
    grasp_symmetry = grasps.SymmetricGrasp(symmetry_axis=(0, 0, 1), fold=2)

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

            # =========================== Estimate Grasp Pose =================
            # Grasps should approach the workpiece from above. The skill takes the preferred
            # approach axis in the camera frame, so express "straight down" in the camera frame.
            down_in_camera = base_T_camera[:3, :3].T @ np.array([0.0, 0.0, -1.0])

            # One request does it all. Your Iris model finds the workpieces and the most confident
            # one is used. ICP fits the CAD model to its depth points, and the antipodal sampler
            # returns grasps on the CAD model, best first. grasp_poses are camera_T_tcp, with TCP +Z
            # the approach direction. object_pose is the pose of the workpiece, camera_T_object, and
            # fit_score is the share of its depth points that lie on the posed CAD model.
            _, grasp_poses, _, object_pose, fit_score = vitreous.estimate_grasp_pose_using_custom_detector_icp_antipodal(
                rgb_image=rgb_image,
                depth_image=depth_image,
                camera_calibration=camera_calibration,
                mesh=part,
                model_path=model_path,
                class_name="MO-GR-011-0090",
                icp_num_rotation_samples=360,
                icp_max_correspondence_distance=0.005,
                num_grasps=300,
                alignment_axis_W=down_in_camera.tolist(),
                max_approach_angle_deg=45.0,
                min_fit_score=0.5,
            )
            print(f"Pick {i}: fit score {float(fit_score.data):.2f}")

            # The skill ranks the grasps by their contacts alone. For a stable lift, take the grasp
            # nearest the center of the CAD model instead: its distance in the workpiece frame is
            # the distance from the center, because the grasps are in the camera frame.
            part_T_grasps = tfutils.invert_transformation_matrix(object_pose.data) @ grasp_poses.data
            distance_to_center = np.linalg.norm(part_T_grasps[:, :3, 3] - part_center, axis=1)
            camera_T_grasp = grasp_poses.data[np.argmin(distance_to_center)]

            # The workpiece and the grasp in the robot base frame. The sampler closes the fingers
            # along the Y axis of its grasp, but the RG2 closes along the X axis of its TCP: turn
            # the grasp by 90 degrees about Z. The fingertips reach below the TCP, so raise the
            # grasp by grasp_lift along its approach axis, to keep them off the table.
            base_T_part = base_T_camera @ object_pose.data
            base_T_grasp = (
                base_T_camera
                @ camera_T_grasp
                @ tfutils.pose_to_transformation_matrix([0, 0, -grasp_lift, 0, 0, 90], rot_type="deg")
            )

            # Of the grasp and its twin, use the one whose X axis points along +X of the robot
            # base, so the wrist never turns more than 90 degrees.
            best_grasp = grasp_symmetry.rank_by_desired_orientation(
                grasp_symmetry.equivalent_orientations(base_T_grasp),
                pick_point_axis=0,
                target_direction=(1, 0, 0),
            )[0]
            tree.add(source_name="robot_base", target_name=f"part_{i}", transform=base_T_part, rot_type="mat")
            tree.add(source_name=f"part_{i}", target_name=f"pick_{i}", transform=tfutils.invert_transformation_matrix(base_T_part) @ best_grasp)

            # Show the frames and the workpiece in Rerun.
            tree.visualize_rerun(axis_len=0.05, recording_stream=recording)
            datatypes.visualize(part, entity_path=f"part_{i}/mesh", recording=recording)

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
