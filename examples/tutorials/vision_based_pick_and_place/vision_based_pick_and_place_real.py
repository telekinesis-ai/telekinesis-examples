"""
Vision-based pick and place on a real robot.

A UR10e robot with an OnRobot RG2 gripper and a wrist camera finds three workpieces on a
Vention table and places them in a row. For each workpiece, the robot looks again before it picks:

1. The wrist camera takes a picture of the workpieces.
2. SAM3 finds the workpieces in the picture, and the leftmost one not yet placed is picked next.
3. FoundationPose estimates where that workpiece lies.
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

import threading
import time

import numpy as np
import rerun as rr
import rerun.blueprint as rrb

from telekinesis import cornea, datatypes, vitreous
from telekinesis.medulla.cameras import realsense
from telekinesis.synapse import grasps
from telekinesis.synapse.robots.manipulators import universal_robots
from telekinesis.synapse.tools.parallel_grippers import onrobot
from telekinesis.tf import tftree, tfutils


def stream_camera_to_rerun(camera, recording, stop, camera_lock, rate_hz=5.0):
    """Show the camera image live in Rerun until `stop` is set. Runs in a background thread.

    Args:
        camera: The connected camera.
        recording: The Rerun recording to show the images in.
        stop: An event that ends the stream when set.
        camera_lock: A lock held while capturing, so two captures never run at the same time.
        rate_hz: Images per second.
    """
    while not stop.is_set():
        with camera_lock:
            image = camera.capture_image()
        if image is not None:
            rr.log("/wrist_camera/image", rr.Image(image.to_numpy()), recording=recording)
        stop.wait(1.0 / rate_hz)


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

    # =========================== Create the TF Tree =============================
    # The TF tree stores every pose. Its root, "world", is the table:
    #   world -> robot_base -> place_i            where to put each workpiece
    #                       -> part_i -> pick_i   added when the camera finds the workpieces
    #                       -> scan_tcp -> flange -> camera
    tree = tftree.TransformTree(root_name="world")

    # The robot base on the table. The robot is turned 180 degrees to face the table.
    tree.add(source_name="world", target_name="robot_base", transform=[-0.0852, 0.0178, 0.3765, 0, 0, 180], rot_type="deg")

    # Where the gripper places each workpiece, in the robot base frame: a row on the table.
    tree.add(source_name="robot_base", target_name="place_1", transform=[0.25, 0.4, 0, 180, 0, 0], rot_type="deg")
    tree.add(source_name="robot_base", target_name="place_2", transform=[0.34, 0.4, 0, 180, 0, 0], rot_type="deg")
    tree.add(source_name="robot_base", target_name="place_3", transform=[0.42, 0.4, 0, 180, 0, 0], rot_type="deg")

    # =========================== Show the Table in Rerun ========================
    # Only for Rerun: a 3D model of the table, so the robot cell looks complete.
    table = datatypes.Mesh3D.from_url(url="https://assets.telekinesis.ai/usd/props/tables/telekinesis_office_vention_table_1.usdz")
    datatypes.visualize(table, entity_path="table/mesh", recording=recording)

    # =========================== Connect the Robot ==============================
    # Replace with your robot's IP address.
    robot = universal_robots.UniversalRobotsUR10E(name="ur10e")
    robot.connect(ip="192.168.1.10")

    # =========================== Set the Speed ==================================
    # Slow enough to stop in time on a real robot. Joint in deg/s and deg/s^2, Cartesian in
    # m/s and m/s^2.
    robot.set_joint_speed(speed=20.0)
    robot.set_joint_acceleration(acceleration=20.0)
    robot.set_cartesian_speed(speed=0.2)
    robot.set_cartesian_acceleration(acceleration=0.2)
    robot.set_joint_positions(joint_positions=[-180, -90, 90, -90, -90, 0])  # home, above the table

    # =========================== Attach the Gripper =============================
    # Replace with your gripper's IP address. The gripper sits 17.5 mm out from the robot flange.
    gripper = onrobot.OnRobotRG2()
    gripper.connect(ip="192.168.1.20")
    robot.attach_tool(tool=gripper, transform=[0.0, 0.0, 0.0175, 0, 0, 0])

    # =========================== Add the TCP ====================================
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

    # =========================== Connect the Camera =============================
    # A RealSense D405 mounted on the robot wrist. Replace with your camera's serial number.
    camera = realsense.RealSenseD405(name="camera")
    camera.connect(serial_number="123456789012")

    # Show the camera image live in Rerun while the robot works.
    camera_lock = threading.Lock()
    stop_stream = threading.Event()
    live_stream = threading.Thread(
        target=stream_camera_to_rerun, args=(camera, recording, stop_stream, camera_lock), daemon=True
    )
    live_stream.start()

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
        # Look again before every pick: the robot finds each workpiece where it lies now, even if
        # an earlier pick nudged it. One workpiece per round, one place pose each.
        for i in range(1, 4):
            # =========================== Take a Picture =========================
            # Move the camera 0.4 m above the workpieces, with the tool pointing down, and take a
            # color image and a depth image.
            robot.set_cartesian_pose([0.58, 0.0, 0.194, 180, 0, -90])
            with camera_lock:
                rgb_image = camera.capture_image().to_numpy()
                depth_image = camera.capture_depth().to_numpy()

            if i == 1:
                # Where the camera is when it takes a picture: TCP -> flange -> camera. The scan
                # pose is the same every round, so add these frames once.
                # The flange -> camera pose comes from the hand-eye calibration of this robot.
                # TCP -> flange is the TCP offset, reversed.
                tree.add(source_name="robot_base", target_name="scan_tcp", transform=robot.get_cartesian_pose(), rot_type="deg")
                tree.add(source_name="scan_tcp", target_name="flange", transform=[0.0, 0.0, -0.23, 0, 0, 0], rot_type="deg")
                tree.add(source_name="flange", target_name="camera", transform=[-0.0093, -0.0844, 0.0425, -19.73, -0.90, -1.66], rot_type="deg")

                # The camera intrinsics (focal length, image center and lens distortion), needed
                # by FoundationPose.
                intrinsic_matrix, distortion = camera.get_parameter("intrinsics")
                camera_calibration = datatypes.CameraCalibration(
                    width=rgb_image.shape[1],
                    height=rgb_image.shape[0],
                    distortion_model="plumb_bob",
                    distortion_parameters=[float(d) for d in distortion],
                    intrinsic_matrix=intrinsic_matrix.flatten().tolist(),
                )
            base_T_camera = tree.lookup_transform(source_name="robot_base", target_name="camera")

            # =========================== Detect the Workpieces ==================
            # SAM3 finds every object that matches the text prompt and returns one mask per object.
            segmentation = cornea.segment_image_using_sam3(
                image=rgb_image, objects=["black bracket"], threshold=0.5, mask_threshold=0.5
            )
            masks = [mask for mask in segmentation.as_masks()["segmentations"] if mask is not None]
            # Sort the masks left to right, so the workpieces are always picked in the same order.
            masks = sorted(masks, key=lambda mask: np.where(mask)[1].mean())

            # =========================== Estimate the Workpiece Pose ============
            # FoundationPose gives the pose of a workpiece in the camera frame. The TF tree turns
            # it into the robot base frame. Workpieces already placed are in the picture too:
            # skip any found within 6 cm of a place pose, and take the first one left.
            next_mask, base_T_part = None, None
            for mask in masks:
                pose, _ = vitreous.estimate_pose_using_foundation_pose(
                    rgb_image=rgb_image,
                    depth_image=depth_image,
                    mesh=part,
                    camera_calibration=camera_calibration,
                    mask=mask,
                )
                candidate = base_T_camera @ pose.to_numpy()
                distance_to_place = min(
                    np.linalg.norm(candidate[:2, 3] - tree.lookup_transform(source_name="robot_base", target_name=f"place_{k}")[:2, 3])
                    for k in range(1, 4)
                )
                if distance_to_place > 0.06:
                    next_mask, base_T_part = mask, candidate
                    break
            if next_mask is None:
                print(f"No workpieces left on the table after {i - 1} picks.")
                break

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

            # Show the frames and the workpiece in Rerun. Check them before the robot moves on.
            tree.visualize_rerun(axis_len=0.05, recording_stream=recording)
            datatypes.visualize(part, entity_path=f"part_{i}/mesh", recording=recording)

            # Keep the masks on screen for a moment: the robot is still at the scan pose, so they
            # match the live image.
            time.sleep(2.0)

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
        # Always stop the live view, disconnect and shut down, even if a step above fails.
        stop_stream.set()
        live_stream.join(timeout=5.0)
        camera.disconnect()
        gripper.disconnect()
        robot.disconnect()
        robot.shutdown()
        gripper.shutdown()


if __name__ == "__main__":
    main()
