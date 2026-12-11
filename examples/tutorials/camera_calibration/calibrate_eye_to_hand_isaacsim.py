"""
Telekinesis eye-to-hand calibration in Isaac Sim: a UR10e moves a Zivid calibration board on its
flange under an overhead RealSense D405, Axon solves base_T_camera from the views, and the
result is compared with the true value from the simulator.

All poses are [x, y, z, rx, ry, rz] in meters and Euler XYZ degrees; joint angles are in
degrees. The TCP is the flange.

Isaac Sim must be running with the Telekinesis Isaac Sim extension and the scene of this
tutorial, eye_to_hand_calibration_scene.usda, open.

Run:
    python calibrate_eye_to_hand_isaacsim.py
"""

import numpy as np
import requests
from telekinesis.axon import calibration, runtime, targets
from telekinesis.medulla.cameras import realsense
from telekinesis.synapse.robots.manipulators import universal_robots
from telekinesis.tf import tftree


def main():
    """Collect board views in Isaac Sim, solve base_T_camera and compare it with the simulator."""

    # The board faces the camera from 0.5 m below it: the flange points straight up.
    home_pose = [0.50, 0.0, 0.40, 0, 0, -90]

    robot = universal_robots.UniversalRobotsUR10E(name="ur10e")
    camera = realsense.RealSenseD405(name="d405")

    try:
        # =========================== Connect Robot ==================================
        # Replace with your robot's prim path in the Stage tree.
        robot.connect(simulation_prim_path="/World/telekinesis_office_vention_table_1/vention_table/UR_mounting_plate/robot_mount/UR10e_assembly/UR10e")

        # =========================== Connect Camera =================================
        # Replace with your camera's prim path in the Stage tree.
        camera.connect(simulation_prim_path="/World/camera_gantry/D405")

        # =========================== Move Home ======================================
        robot.set_joint_positions(joint_positions=[160, -66, 120, 37, -90, 20])
        robot.set_cartesian_pose(cartesian_pose=home_pose)

        # =========================== Collect Views ==================================
        # Zivid calibration board ZVDA-CB01: 7 x 8 squares of 30 mm and one ArUco marker with
        # id 1. With the id given, no other pattern in the image is taken for the marker.
        target = targets.ZividTarget(marker_id=1)

        # Poses around the home pose: rotations, translations and combinations.
        sampler = runtime.PerturbationSampler(
            home_poses_deg=home_pose,
            rotation_deg=20.0,  # largest rotation about each axis
            translation_m=0.10,  # largest shift along each axis
        )
        dataset_collector = runtime.DatasetCollector(robot=robot, cameras=[camera], target=target, sampler=sampler)
        # Show the annotated frames, the corner counts and the TCP poses live in Rerun.
        dataset_collector.visualize_rerun()
        dataset = dataset_collector.collect(data_dir="data/eye_to_hand_sim", wipe=True)
    finally:
        robot.disconnect()
        camera.disconnect()
        camera.shutdown()
        robot.shutdown()

    if not dataset["ok"]:
        raise SystemExit("Fewer than 4 valid views were collected. Check that the board is visible.")

    # =========================== Calibrate ======================================
    # Solve base_T_camera and write calibrations/eye_to_hand_sim/eye_to_hand.json.
    calibrator = calibration.EyeToHandCalibrator(target)
    result = calibrator.calibrate(
        poses=dataset["poses"],
        images=dataset["images"][0],
        method="TSAI",
        output_path="calibrations/eye_to_hand_sim",
    )
    if not result.ok:
        raise SystemExit("Calibration failed: not enough valid views.")

    # =========================== Print Result ===================================
    print(f"Views used: {len(result.camera_T_target_list)} of {len(dataset['poses'])}")
    print(f"Intrinsic reprojection RMS: {result.reprojection_error:.3f} px")
    if result.has_refinement:
        print(f"Robot-chain reprojection RMS: {result.refinement.rms_after_px:.3f} px")
    if result.has_consistency:
        print(
            f"Board consistency: {result.consistency.mean_translation_m * 1000:.2f} mm, "
            f"{result.consistency.mean_rotation_deg:.3f} deg"
        )
    print("base_T_camera:\n", np.round(result.base_T_camera, 4))
    print("tcp_T_target:\n", np.round(result.tcp_T_target, 4))

    # =========================== Compare with Simulator =========================
    # Isaac Sim only: the simulator knows the true camera pose.
    # Pose of the D405's color sensor in the robot base frame, as [x, y, z, qw, qx, qy, qz].
    response = requests.get(
        url="http://127.0.0.1:8766/prims/poses/relative",
        params={
            "prim_path_1": "/World/telekinesis_office_vention_table_1/vention_table/UR_mounting_plate/robot_mount/UR10e_assembly/UR10e",
            "prim_path_2": "/World/camera_gantry/D405/Left_RGB_Depth_Reference",
            "rotation_type": "quaternions",
        },
        timeout=30,
    )
    response.raise_for_status()

    tree = tftree.TransformTree(root_name="robot_base")
    tree.add(source_name="robot_base", target_name="usd_camera", transform=response.json()["pose"], rot_type="quat")
    # A USD camera looks along -z with y up. The calibration uses the OpenCV convention,
    # which looks along +z with y down: half a turn about x.
    tree.add(source_name="usd_camera", target_name="camera", transform=[0, 0, 0, 180, 0, 0], rot_type="deg")

    tree.add(source_name="robot_base", target_name="estimated_camera", transform=result.base_T_camera)
    error = tree.lookup_transform(source_name="camera", target_name="estimated_camera")
    translation_mm = np.linalg.norm(error[:3, 3]) * 1000
    rotation_deg = np.degrees(np.arccos(np.clip((np.trace(error[:3, :3]) - 1) / 2, -1, 1)))

    print("Simulator base_T_camera:\n", np.round(tree.lookup_transform(source_name="robot_base", target_name="camera"), 4))
    print(f"Error against the simulator: {translation_mm:.2f} mm, {rotation_deg:.3f} deg")


if __name__ == "__main__":
    main()
