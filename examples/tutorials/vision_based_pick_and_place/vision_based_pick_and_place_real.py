"""
Vision-based pick and place on a real robot.

A Universal Robots UR10e with an OnRobot RG2 gripper and a wrist-mounted Intel RealSense D405
detects three workpieces on a Vention table and places them in a row. Before each pick, the
camera captures new images:

1. The wrist camera captures a color image and a depth image of the workpieces.
2. SAM3 segments the workpieces in the color image, and the leftmost one is picked next.
3. FoundationPose estimates the 6D pose of that workpiece.
4. The robot picks it and places it at its place pose.

Rerun shows the robot cell in 3D and the live wrist camera.

Poses are [x, y, z, rx, ry, rz] in meters and degrees. Joint angles are in degrees.

Before you run:
- Set the robot, gripper and camera addresses below.
- Put the robot in remote control mode and keep the emergency stop within reach.
- Check the scan, place and home poses on your cell at low speed first.

Run:
    python vision_based_pick_and_place_real.py
"""

import numpy as np
import rerun as rr
import rerun.blueprint as rrb

from telekinesis import cornea, datatypes, vitreous
from telekinesis.medulla.cameras import realsense
from telekinesis.synapse import grasps
from telekinesis.synapse.robots.manipulators import universal_robots
from telekinesis.synapse.tools.parallel_grippers import onrobot
from telekinesis.tf import tftree, tfutils


def main():
    """Find the workpieces with the wrist camera, then pick and place each one on the real robot."""

    # =========================== Open Rerun =====================================
    # Two views: the robot cell in 3D, and the live wrist camera.
    rr.init(application_id="vision_pick_and_place_real", spawn=True)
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
    scan_pose = [0.58, 0.0, 0.194, 180, 0, -90]

    # The hand-eye calibration of this robot: the camera pose relative to the robot's default TCP
    # (the flange), calibrated with the default TCP active.
    default_tcp_T_camera = tfutils.pose_to_transformation_matrix([-0.0093, -0.0844, 0.0425, -19.73, -0.90, -1.66], rot_type="deg")

    # =========================== Show Table in Rerun ============================
    # Only for Rerun: a 3D model of the table, so the robot cell looks complete.
    table = datatypes.Mesh3D.from_url(url="https://assets.telekinesis.ai/usd/props/tables/telekinesis_office_vention_table_1.usdz")
    datatypes.visualize(table, entity_path="table/mesh", recording=recording)

    # =========================== Connect Robot ==================================
    # Replace with your robot's IP address.
    robot = universal_robots.UniversalRobotsUR10E(name="ur10e")
    robot.connect(ip="192.168.1.10")

    # =========================== Set Speed ======================================
    # Slow enough to stop in time on a real robot. Joint in deg/s and deg/s^2, Cartesian in
    # m/s and m/s^2.
    robot.set_joint_speed(speed=20.0)
    robot.set_joint_acceleration(acceleration=20.0)
    robot.set_cartesian_speed(speed=0.2)
    robot.set_cartesian_acceleration(acceleration=0.2)
    robot.set_joint_positions(joint_positions=[-180, -90, 90, -90, -90, 0])  # home, above the table

    # =========================== Attach Gripper =================================
    # Replace with your gripper's IP address. The gripper sits 17.5 mm out from the robot flange.
    gripper = onrobot.OnRobotRG2()
    gripper.connect(ip="192.168.1.20")
    robot.attach_tool(tool=gripper, transform=[0.0, 0.0, 0.0175, 0, 0, 0])

    # =========================== Add TCP ========================================
    # The Tool Center Point (TCP) is the point between the closed fingertips, 0.23 m from the
    # flange. From now on, every pose the robot moves to is a pose of this point.
    # Measure it on your gripper: a wrong TCP makes the gripper grasp too high or too low.
    robot.add_tcp(name="gripper_tcp", transform=[0.0, 0.0, 0.23, 0, 0, 0], set_active=True)

    # Show the robot and gripper in Rerun. They follow the real robot.
    robot.visualize_rerun(
        recording_stream=recording,
        transform_in_world=tree.lookup_transform(source_name="world", target_name="robot_base"),
        rot_type="mat",
    )

    # =========================== Connect Camera =================================
    # An Intel RealSense D405 mounted on the robot wrist. Replace with your camera's serial number.
    # Get the image size.
    camera = realsense.RealSenseD405(name="camera")
    camera.set_parameter("stream_profile", realsense.StreamProfile.from_strings("color", 1280, 720, "rgb8", 0))
    camera.connect(serial_number="123456789012")

    # The camera calibration, needed by FoundationPose: the image size, and the intrinsics (focal
    # length, image center and lens distortion) for that size, both read from the camera.
    color_profile = next(p for p in camera.get_parameter("stream_profile") if p.stream_type.name == "color")
    intrinsic_matrix, distortion = camera.get_parameter("intrinsics")
    camera_calibration = datatypes.CameraCalibration(
        width=color_profile.width,
        height=color_profile.height,
        distortion_model="plumb_bob",
        distortion_parameters=[float(d) for d in distortion],
        intrinsic_matrix=intrinsic_matrix.flatten().tolist(),
    )

    # Stream the camera image and show it live in Rerun while the robot works. The stream runs in
    # the background; the single captures below are still safe while it runs.
    camera.start_image_stream(max_rate_hz=5.0)
    camera.visualize_rerun("image", recording_stream=recording, entity_path="/wrist_camera")

    # =========================== Prepare ========================================
    # The 3D model of the workpiece, used by FoundationPose and shown in Rerun.
    part = datatypes.Mesh3D.from_url(url="https://assets.telekinesis.ai/usd/props/vention_parts/MO-GR-011-0090.usd")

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
            # SAM3 segments every object that matches the text prompt and returns one mask per object.
            segmentation = cornea.segment_image_using_sam3(
                image=rgb_image,
                objects=["black bracket"],
                threshold=0.5,
                mask_threshold=0.5,
            )
            masks = [mask for mask in segmentation.as_masks()["segmentations"] if mask is not None]
            if not masks:
                print(f"No workpieces left on the table after {i - 1} picks.")
                break
            # Pick the leftmost workpiece next, so the workpieces are always picked in the same order.
            next_mask = min(masks, key=lambda mask: np.where(mask)[1].mean())

            # =========================== Estimate Workpiece Pose =================
            # FoundationPose gives the pose of the workpiece in the camera frame.
            pose, _ = vitreous.estimate_pose_using_foundation_pose(
                rgb_image=rgb_image,
                depth_image=depth_image,
                mesh=part,
                camera_calibration=camera_calibration,
                mask=next_mask,
            )
            base_T_part = base_T_camera @ pose

            # Draw the masks over the live camera image: the next workpiece green, the others blue.
            labels = np.zeros(next_mask.shape, dtype=np.uint8)
            for mask in masks:
                labels[mask > 0] = 2
            labels[next_mask > 0] = 1
            rr.log("/wrist_camera/image/masks", rr.SegmentationImage(labels), recording=recording)

            # The workpieces lie flat, so keep only the position and the rotation about Z (yaw).
            yaw = np.degrees(np.arctan2(base_T_part[1, 0], base_T_part[0, 0]))
            x, y, z = base_T_part[:3, 3]
            tree.add(source_name="robot_base", target_name=f"part_{i}", transform=[x, y, z, 0, 0, yaw], rot_type="deg")

            # The grasp: the gripper points down onto the workpiece, 8 mm above its center.
            base_T_part = tree.lookup_transform(source_name="robot_base", target_name=f"part_{i}")
            base_T_grasp = base_T_part @ tfutils.pose_to_transformation_matrix([0, 0, 0.008, 180, 0, 0], rot_type="deg")

            # Of the grasp and its twin, use the one whose X axis points along +X of the robot
            # base, so the wrist never turns more than 90 degrees.
            best_grasp = grasp_symmetry.rank_by_desired_orientation(
                grasp_symmetry.equivalent_orientations(base_T_grasp),
                pick_point_axis=0,
                target_direction=(1, 0, 0),
            )[0]
            tree.add(source_name=f"part_{i}", target_name=f"pick_{i}", transform=np.linalg.inv(base_T_part) @ best_grasp)

            # Show the frames and the workpiece in Rerun.
            tree.visualize_rerun(axis_len=0.05, recording_stream=recording)
            datatypes.visualize(part, entity_path=f"part_{i}/mesh", recording=recording)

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
