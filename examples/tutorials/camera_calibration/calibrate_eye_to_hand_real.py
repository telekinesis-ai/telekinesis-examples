"""
Telekinesis eye-to-hand calibration on a real robot: a UR10e moves a Zivid calibration board on
its flange under an overhead RealSense D405, and Axon solves base_T_camera from the views.

All poses are [x, y, z, rx, ry, rz] in meters and Euler XYZ degrees. The TCP is the flange. The
views are saved to data/eye_to_hand and the result to calibrations/eye_to_hand.json.

Run:
    python calibrate_eye_to_hand_real.py
"""

import numpy as np
from telekinesis.axon import calibration, runtime, targets
from telekinesis.medulla.cameras import realsense
from telekinesis.synapse.robots.manipulators import universal_robots


def main():
    """Collect board views, solve base_T_camera and save eye_to_hand.json."""

    # The flange pose where the board faces the camera. Replace with your home pose.
    home_pose = [0.5, 0.0, 0.4, 0, 0, -90]

    robot = universal_robots.UniversalRobotsUR10E(name="ur10e")
    camera = realsense.RealSenseD405(name="d405")

    try:
        # =========================== Connect Robot ==================================
        robot.connect(ip="192.168.1.100")  # Replace with your UR controller IP.
        # Calibrate against the flange: the default TCP, with zero offset. Synapse also sets
        # the controller's TCP to it and restores the pendant's TCP on disconnect.
        robot.active_tcp = robot.default_tcp

        # =========================== Connect Camera =================================
        camera.connect(serial_number="YOUR_CAMERA_SERIAL_NUMBER")  # Replace with your serial number.

        # =========================== Set Speed ======================================
        # Low speed for the first run: Cartesian in m/s and m/s^2.
        robot.set_cartesian_speed(speed=0.05)
        robot.set_cartesian_acceleration(acceleration=0.5)

        # =========================== Move Home ======================================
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
        dataset = dataset_collector.collect(data_dir="data/eye_to_hand", wipe=True)
    finally:
        robot.disconnect()
        camera.disconnect()
        camera.shutdown()
        robot.shutdown()

    if not dataset["ok"]:
        raise SystemExit("Fewer than 4 valid views were collected. Check that the board is visible.")

    # =========================== Calibrate ======================================
    # Solve base_T_camera and write calibrations/eye_to_hand.json.
    calibrator = calibration.EyeToHandCalibrator(target)
    result = calibrator.calibrate(
        poses=dataset["poses"],
        images=dataset["images"][0],
        method="TSAI",
        output_path="calibrations",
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


if __name__ == "__main__":
    main()
