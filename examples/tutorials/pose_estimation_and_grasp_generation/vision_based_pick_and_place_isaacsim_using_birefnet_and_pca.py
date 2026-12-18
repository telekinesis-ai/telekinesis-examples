"""
Planar pose estimation in Isaac Sim, with BiRefNet and PCA.

A Universal Robots UR10e with an OnRobot RG2 gripper and a wrist-mounted Intel RealSense D405
detects three workpieces on a Vention table and places them in a row. Before each pick, the
camera captures new images:

1. The camera looks straight down at the table and captures a color image and a depth image.
2. `vitreous.estimate_planar_pose_using_birefnet_pca` runs the whole pipeline in one
   request: BiRefNet segments everything that stands out from the table, contours split it into
   workpieces, a selection policy picks one of them, and PCA of its mask gives its yaw.
3. The result is a planar pose, a position and a yaw, in the camera frame. The robot picks the
   workpiece at that pose and places it at its place pose.

Rerun shows the robot cell in 3D and the live wrist camera.

Poses are [x, y, z, rx, ry, rz] in meters and degrees. Joint angles are in degrees.

Before you run: start Isaac Sim with the Telekinesis extension and open
vision_based_pick_and_place_scene.usda.

Run:
    python vision_based_pick_and_place_isaacsim_using_birefnet_and_pca.py
"""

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
    rr.init(application_id="planar_pose_estimation", spawn=True)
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

    # Every image is captured from the same scan pose. The planar pose assumes that the camera looks
    # straight down at the table, but the camera sits tilted on the wrist. So the scan pose is the
    # TCP pose that puts the camera 0.4 m above the workpieces, looking straight down.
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

    # The gripper is in the lower part of every image, and BiRefNet would take it for the largest
    # object. So the skill gets only the rows above it. Cropping rows from the top leaves the
    # intrinsics unchanged.
    crop_rows = 380
    camera_calibration = datatypes.CameraCalibration.from_intrinsic_matrix(intrinsic_matrix, width=color_profile.width, height=crop_rows)

    # Stream the camera image and show it live in Rerun while the robot works. The stream runs in
    # the background; the single captures below still work while it runs.
    camera.start_image_stream(max_rate_hz=5.0)
    camera.visualize_rerun("image", recording_stream=recording, entity_path="/wrist_camera")

    # =========================== Prepare ========================================
    # The TCP closes this far above the top surface of the workpiece, in meters. The fingertips
    # reach below the TCP, so this puts them on the workpiece and keeps them off the table.
    grasp_height = 0.006

    # A parallel gripper grips the same way when turned 180 degrees, so every grasp has a twin.
    grasp_symmetry = grasps.SymmetricGrasp(symmetry_axis=(0, 0, 1), fold=2)

    # Mask color on the live camera image: the workpiece picked next.
    rr.log(
        "/wrist_camera/image/masks",
        rr.AnnotationContext([(0, "background", (0, 0, 0, 0)), (1, "next part", (0, 200, 0))]),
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

            # =========================== Estimate Workpiece Pose =================
            # One request does it all. BiRefNet segments the foreground, contours split it into
            # workpieces and drop everything smaller than contour_min_area pixels, and the
            # selection policy picks the workpiece nearest the image center. PCA of its mask gives
            # the yaw, and the depth image gives the position. The pose is camera_T_part.
            _, camera_T_part, mask, _, num_parts = vitreous.estimate_planar_pose_using_birefnet_pca(
                rgb_image=datatypes.Image(rgb_image.data[:crop_rows]),
                depth_image=datatypes.DepthImage(depth_image.depth[:crop_rows]),
                camera_calibration=camera_calibration,
                contour_min_area=3000,
                selection_policy="nearest_center",
            )
            print(f"Pick {i}: {int(num_parts.data)} workpieces in view")
            base_T_part = base_T_camera @ camera_T_part.data

            # Draw the mask of the next workpiece over the live camera image.
            labels = np.zeros((color_profile.height, color_profile.width), dtype=np.uint8)
            labels[:crop_rows] = mask.data > 0
            rr.log("/wrist_camera/image/masks", rr.SegmentationImage(labels), recording=recording)

            # Keep the position and the rotation about Z (yaw) in the robot base frame. z is the
            # top surface of the workpiece.
            yaw = np.degrees(np.arctan2(base_T_part[1, 0], base_T_part[0, 0]))
            x, y, z = base_T_part[:3, 3]
            tree.add(source_name="robot_base", target_name=f"part_{i}", transform=[x, y, z, 0, 0, yaw], rot_type="deg")

            # The grasp: the gripper points down onto the workpiece, `grasp_height` above its top surface.
            # The yaw is the long axis of the workpiece, and the gripper closes across its other axis:
            # turn the grasp by 90 degrees about Z, so the fingers close on the narrow side.
            base_T_part = tree.lookup_transform(source_name="robot_base", target_name=f"part_{i}")
            base_T_grasp = (
                base_T_part
                @ tfutils.pose_to_transformation_matrix([0, 0, grasp_height, 0, 0, 90], rot_type="deg")
                @ tfutils.pose_to_transformation_matrix([0, 0, 0, 180, 0, 0], rot_type="deg")
            )

            # Of the grasp and its twin, use the one whose X axis points along +X of the robot
            # base, so the wrist never turns more than 90 degrees.
            best_grasp = grasp_symmetry.rank_by_desired_orientation(
                grasp_symmetry.equivalent_orientations(base_T_grasp),
                pick_point_axis=0,
                target_direction=(1, 0, 0),
            )[0]
            tree.add(source_name=f"part_{i}", target_name=f"pick_{i}", transform=tfutils.invert_transformation_matrix(base_T_part) @ best_grasp)

            # Show the frames in Rerun.
            tree.visualize_rerun(axis_len=0.05, recording_stream=recording)

            # The robot is about to move, so the mask no longer matches the live image: remove it.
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
