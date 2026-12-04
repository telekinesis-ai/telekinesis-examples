"""
Vision-based pick and place on a real robot.

A UR10e robot with an OnRobot RG2 gripper and a wrist camera finds three workpieces on a
Vention table and places them in a row:

For each workpiece, the robot looks again before it picks:

1. The wrist camera takes a picture of the workpieces still on the table.
2. SAM3 finds them in the picture, and the leftmost one is picked next.
3. FoundationPose estimates where that workpiece lies.
4. The robot picks it and places it at its place pose.

Looking again before every pick finds each workpiece where it lies now, even if an earlier pick
nudged it.

A TF tree stores every pose (robot base, camera, workpieces, pick and place targets), and
Rerun shows them next to the robot and the camera picture.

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

# The same hardware setup as Pick and Place on a Real Robot.
TCP_Z = 0.225  # TCP offset from the flange in meters, as set on the teach pendant
HOME_JOINTS = [0, -90, -90, -90, 90, 0]  # degrees

# Pose of the wrist camera's optical frame in the flange frame, [x, y, z, rx, ry, rz] in meters
# and Euler XYZ degrees, from the eye-in-hand calibration of this robot.
FLANGE_T_CAMERA = [-0.00931, -0.08443, 0.04254, -19.73202, -0.8956, -1.65851]


def main():
    """Find the workpieces with the wrist camera, then pick and place each one on the real robot."""

    # =========================== Open Rerun =====================================
    # Two views: the robot cell in 3D on the left, the camera picture on the right.
    rr.init(application_id="vision_pick_and_place_real", spawn=True)
    recording = rr.get_global_data_recording()
    rr.send_blueprint(
        rrb.Horizontal(
            rrb.Spatial3DView(name="Robot cell", origin="/", contents=["+ /**", "- /perception/**"]),
            rrb.Spatial2DView(name="Wrist camera", origin="/perception/image"),
        ),
        recording=recording,
    )

    # =========================== Create the TF Tree =============================
    # The tree holds every pose. Its root, "world", is the table:
    #   world -> robot_base -> place_i                      (where to put each workpiece)
    #                       -> part_i -> pick_i             (added after the camera finds it)
    #                       -> scan_tcp_i -> flange_i -> camera_i   (where each picture was taken)
    tree = tftree.TransformTree(root_name="world")

    # The robot base on the table. The robot is turned 180 degrees to face the table.
    tree.add(source_name="world", target_name="robot_base", transform=[-0.0852, 0.0178, 0.3765, 0, 0, 180], rot_type="deg")

    # Place poses of the gripper, in the robot base frame: a row on the table.
    tree.add(source_name="robot_base", target_name="place_1", transform=[0.25, 0.4, 0, 180, 0, 0], rot_type="deg")
    tree.add(source_name="robot_base", target_name="place_2", transform=[0.34, 0.4, 0, 180, 0, 0], rot_type="deg")
    tree.add(source_name="robot_base", target_name="place_3", transform=[0.42, 0.4, 0, 180, 0, 0], rot_type="deg")

    # =========================== Show the Table in Rerun ========================
    table = datatypes.Mesh3D.from_url(url="https://assets.telekinesis.ai/usd/props/tables/telekinesis_office_vention_table_1.usdz")
    datatypes.visualize(table, entity_path="table/mesh", recording=recording)

    robot = universal_robots.UniversalRobotsUR10E(name="ur10e")
    gripper = onrobot.OnRobotRG2()
    camera = realsense.RealSenseD405(name="camera")

    try:
        # =========================== Connect the Robot ==========================
        # Replace with your robot's IP address.
        robot.connect(ip="192.168.1.100")

        # =========================== Attach the Gripper =========================
        # Replace with your OnRobot Compute Box IP address. Same as Pick and Place on a Real Robot.
        gripper.connect(ip="192.168.1.1")
        robot.attach_tool(tool=gripper, transform=[0, 0, 0, 0, 0, 0])

        # =========================== Add the TCP ================================
        # The Tool Center Point (TCP) is the point between the closed fingertips, 0.225 m from
        # the flange, as set on the teach pendant. From now on, every pose the robot moves to is
        # a pose of this point. A wrong TCP makes the gripper grasp too high or too low.
        robot.add_tcp(name="gripper_tcp", transform=[0, 0, TCP_Z, 0, 0, 0], set_active=True)

        # Show the robot and gripper in Rerun. They follow the real robot.
        robot.visualize_rerun(
            recording_stream=recording,
            transform_in_world=tree.lookup_transform(source_name="world", target_name="robot_base"),
            rot_type="mat",
        )

        # =========================== Set Speed ==================================
        # Slow enough to stop in time on a real robot. Joint in deg/s and deg/s^2, Cartesian in
        # m/s and m/s^2.
        robot.set_joint_speed(speed=20.0)
        robot.set_joint_acceleration(acceleration=20.0)
        robot.set_cartesian_speed(speed=0.2)
        robot.set_cartesian_acceleration(acceleration=0.2)

        # =========================== Connect the Camera =========================
        # A RealSense D405 mounted on the robot wrist. Replace with your camera's serial number.
        camera.connect(serial_number="260322270258")

        robot.set_joint_positions(joint_positions=HOME_JOINTS)  # home: replace with your home joint angles

        # The 3D model of the workpiece, used by FoundationPose and shown in Rerun.
        part = datatypes.Mesh3D.from_url(url="https://assets.telekinesis.ai/usd/props/vention_parts/MO-GR-011-0090.usd")

        # A parallel gripper grips the same way when turned 180 degrees about its own Z axis, so
        # every grasp has a twin.
        grasp_symmetry = grasps.SymmetricGrasp(symmetry_axis=(0, 0, 1), fold=2)

        # Mask colors in the camera view: the workpiece picked next, and the others.
        rr.log(
            "/perception/image/masks",
            rr.AnnotationContext([(0, "background", (0, 0, 0, 0)), (1, "next part", (0, 200, 0)), (2, "other parts", (0, 120, 255))]),
            static=True,
            recording=recording,
        )

        camera_calibration = None
        for i in range(1, 4):
            # =========================== Capture Image ==========================
            # Move the camera 0.4 m above the workpieces, with the tool pointing down, and take a
            # color image and a depth image. The robot comes back here before every pick.
            robot.set_cartesian_pose([0.78, -0.15, 0.194, 180, 0, -90])
            rgb_image = camera.capture_image().to_numpy()
            depth_image = camera.capture_depth().to_numpy()
            rr.log("/perception/image", rr.Image(rgb_image), recording=recording)

            # Where the camera was when it took this picture: TCP -> flange -> camera.
            tree.add(source_name="robot_base", target_name=f"scan_tcp_{i}", transform=robot.get_cartesian_pose(), rot_type="deg")
            # The flange is TCP_Z behind the TCP, the same offset as in add_tcp above.
            tree.add(source_name=f"scan_tcp_{i}", target_name=f"flange_{i}", transform=[0, 0, -TCP_Z, 0, 0, 0], rot_type="deg")
            # flange_T_camera from the eye-in-hand calibration of this robot (2026-12-03, flange as
            # the TCP, 26 views, board consistency 0.29 mm). Recalibrate if the camera is remounted.
            tree.add(source_name=f"flange_{i}", target_name=f"camera_{i}", transform=FLANGE_T_CAMERA, rot_type="deg")

            # The camera intrinsics (focal length, image center and lens distortion), needed by
            # FoundationPose. They do not change, so read them once.
            if camera_calibration is None:
                intrinsic_matrix, distortion = camera.get_parameter("intrinsics")
                camera_calibration = datatypes.CameraCalibration(
                    width=rgb_image.shape[1],
                    height=rgb_image.shape[0],
                    distortion_model="plumb_bob",
                    distortion_parameters=[float(d) for d in distortion],
                    intrinsic_matrix=intrinsic_matrix.flatten().tolist(),
                )

            # =========================== Find the Next Workpiece ================
            # SAM3 finds every object that matches the text prompt and returns one mask per object.
            segmentation = cornea.segment_image_using_sam3(
                image=rgb_image, objects=["black metal link with a long slot"], threshold=0.5, mask_threshold=0.3
            )
            masks = [mask for mask in segmentation.as_masks()["segmentations"] if mask is not None]
            if not masks:
                print(f"No workpieces left on the table after {i - 1} picks.")
                break
            # Sort the masks left to right and pick the leftmost one, so the order is always the same.
            masks = sorted(masks, key=lambda mask: np.where(mask)[1].mean())
            mask = masks[0]

            # Show the masks on the camera picture: the next workpiece green, the others blue.
            labels = np.zeros(mask.shape, dtype=np.uint8)
            for other in masks[1:]:
                labels[other > 0] = 2
            labels[mask > 0] = 1
            rr.log("/perception/image/masks", rr.SegmentationImage(labels), recording=recording)

            # =========================== Estimate the Workpiece Pose ============
            # FoundationPose gives the pose of the workpiece in the camera frame. The TF tree turns
            # it into the robot base frame.
            pose, _ = vitreous.estimate_pose_using_foundation_pose(
                rgb_image=rgb_image,
                depth_image=depth_image,
                mesh=part,
                camera_calibration=camera_calibration,
                mask=mask,
            )
            base_T_part = tree.lookup_transform(source_name="robot_base", target_name=f"camera_{i}") @ pose.to_numpy()

            # The workpieces lie flat, so keep only the position and the rotation about Z (yaw).
            yaw = np.degrees(np.arctan2(base_T_part[1, 0], base_T_part[0, 0]))
            x, y, z = base_T_part[:3, 3]
            tree.add(source_name="robot_base", target_name=f"part_{i}", transform=[x, y, z, 0, 0, yaw], rot_type="deg")

            # The grasp: the gripper points down onto the workpiece, 8 mm above its center.
            base_T_part = tree.lookup_transform(source_name="robot_base", target_name=f"part_{i}")
            base_T_grasp = base_T_part @ tfutils.pose_to_transformation_matrix([0, 0, 0.008, 180, 0, 0], rot_type="deg")

            # Of the grasp and its twin, pick the one whose X axis is closest to the X axis of the
            # TCP at the scan pose. The wrist then turns at most 90 degrees from the scan pose.
            scan_x_axis = tree.lookup_transform(source_name="robot_base", target_name=f"scan_tcp_{i}")[:3, 0]
            best_grasp = grasp_symmetry.rank_by_desired_orientation(
                grasp_symmetry.equivalent_orientations(base_T_grasp),
                pick_point_axis=0,
                target_direction=scan_x_axis,
            )[0]
            tree.add(source_name=f"part_{i}", target_name=f"pick_{i}", transform=np.linalg.inv(base_T_part) @ best_grasp)

            # Show the frames and the workpiece in Rerun. Check them before the robot moves on.
            tree.visualize_rerun(axis_len=0.05, recording_stream=recording)
            datatypes.visualize(part, entity_path=f"part_{i}/mesh", recording=recording)

            # =========================== Pick and Place =========================
            # Read the pick and place poses from the TF tree, in the robot base frame.
            pick = tree.lookup_transform(source_name="robot_base", target_name=f"pick_{i}", rot_type="deg")
            place = tree.lookup_transform(source_name="robot_base", target_name=f"place_{i}", rot_type="deg")

            # Pick: move 0.1 m above the workpiece, go down, close the gripper, lift.
            robot.pick(pick_pose=pick, approach_offset_z=0.1)

            # Place: move 0.1 m above the place pose, go down, open the gripper, lift.
            robot.place(place_pose=place, approach_offset_z=0.1)

            # Move the workpiece in the TF tree to where it was placed, so Rerun keeps showing it
            # there when the tree is drawn again for the next workpiece.
            base_T_placed_part = (
                tree.lookup_transform(source_name="robot_base", target_name=f"place_{i}")
                @ tree.lookup_transform(source_name=f"pick_{i}", target_name=f"part_{i}")
            )
            tree.update(source_name=f"part_{i}", transform=base_T_placed_part, rot_type="mat")
            tree.visualize_rerun(axis_len=0.05, recording_stream=recording)

        robot.set_joint_positions(joint_positions=HOME_JOINTS)  # home: replace with your home joint angles
    finally:
        # Always disconnect and shut down, even if a step above fails.
        robot.disconnect()
        gripper.disconnect()
        camera.disconnect()
        camera.shutdown()
        gripper.shutdown()
        robot.shutdown()


if __name__ == "__main__":
    main()
