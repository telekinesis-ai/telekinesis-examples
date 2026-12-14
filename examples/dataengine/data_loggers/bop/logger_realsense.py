"""
Capture RGB-D frames from an Intel RealSense camera into a BOP dataset.

Streams color and color-aligned depth from a RealSense (D405, D435/D435i and
similar) through Telekinesis Medulla, shows a live preview, and logs the frames
you keep to a BOP dataset with ``BOPDatasetLogger``. No object poses are
recorded: every image has an empty entry in ``scene_gt.json``, as for BOP test
images whose ground truth is not known. Run a pose estimator on the dataset
later, or annotate it.

Per image the dataset holds:
    rgb/<im_id>.png      color image, undistorted
    depth/<im_id>.png    depth aligned to the color image, undistorted
    scene_camera.json    the pinhole intrinsics of the undistorted image

BOP assumes undistorted pinhole images. The RealSense color lens is distorted,
so color and depth are undistorted with the same map before logging. The
RealSense "inverse Brown-Conrady" color model uses the OpenCV coefficient
order and equations (checked against the SDK's projection to 0.02 px), so
Medulla's warning about the model can be ignored here.

Depth is stored in the camera's own depth unit (BOP ``depth_scale`` 0.1 for a
D405, 1.0 for a D435), so no precision is lost.

Controls in the preview window:
    SPACE / ENTER   save the current frame
    N               start a new scene (for example after moving the objects)
    Q / ESC         finish and write the dataset

Usage:
    python logger_realsense.py
    python logger_realsense.py --serial 260322270258 --output results/realsense_bop
    python logger_realsense.py --count 50 --interval 0.5      # timed capture
    python logger_realsense.py --mode resume                   # add new scenes
    python logger_realsense.py --models-dir path/to/models     # obj_000001.ply ... in mm

Requires ``telekinesis-medulla`` and ``pyrealsense2``.
"""

import argparse
import re
import time
from pathlib import Path

import cv2
import numpy as np
import pyrealsense2 as rs
from loguru import logger

from telekinesis import datatypes
from telekinesis.dataengine import data_loggers
from telekinesis.medulla.cameras import realsense

PREVIEW_WINDOW = "RealSense -> BOP  (SPACE save | N new scene | Q quit)"
PREVIEW_MAX_DEPTH_M = 1.5  # depth colormap range in the preview
# Distortion models whose coefficients follow OpenCV's [k1, k2, p1, p2, k3].
OPENCV_LIKE_MODELS = {"none", "brown_conrady", "modified_brown_conrady", "inverse_brown_conrady"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--serial", help="Camera serial number. Default: the only connected camera.")
    parser.add_argument("--output", type=Path, default=Path("results/realsense_bop"))
    parser.add_argument(
        "--mode",
        choices=["create", "overwrite", "resume"],
        default="create",
        help="create a new dataset, overwrite one, or add new scenes to one",
    )
    parser.add_argument("--split", default="test", help="BOP split of the images (default: test)")
    parser.add_argument("--images-per-scene", type=int, default=1000)
    parser.add_argument("--width", type=int, default=0, help="Stream width; 0 = camera default")
    parser.add_argument("--height", type=int, default=0, help="Stream height; 0 = camera default")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument(
        "--count", type=int, default=0, help="Capture this many frames automatically, then stop"
    )
    parser.add_argument(
        "--interval", type=float, default=1.0, help="Seconds between automatic captures"
    )
    parser.add_argument(
        "--models-dir", type=Path, help="Folder of BOP object models obj_<id>.ply in millimetres"
    )
    parser.add_argument("--no-preview", action="store_true", help="No preview window")
    parser.add_argument(
        "--no-undistort",
        action="store_true",
        help="Log the raw images; their lens distortion is then not described in the dataset",
    )
    return parser.parse_args()


def find_device(serial: str | None) -> rs.device:
    """Return the RealSense device with this serial, or the only one connected."""
    devices = list(rs.context().devices)
    if serial is not None:
        devices = [d for d in devices if d.get_info(rs.camera_info.serial_number) == serial]
    if not devices:
        raise RuntimeError(f"No RealSense camera found{f' with serial {serial}' if serial else ''}.")
    if len(devices) > 1:
        serials = [d.get_info(rs.camera_info.serial_number) for d in devices]
        raise RuntimeError(f"Several RealSense cameras are connected {serials}; pass --serial.")
    return devices[0]


def color_distortion_model(device: rs.device, width: int, height: int) -> str:
    """Return the name of the color stream's distortion model at this resolution."""
    for sensor in device.query_sensors():
        for profile in sensor.get_stream_profiles():
            if profile.stream_type() != rs.stream.color or not profile.is_video_stream_profile():
                continue
            video = profile.as_video_stream_profile()
            if (video.width(), video.height()) == (width, height):
                return str(video.get_intrinsics().model).split(".")[-1]
    return "unknown"


def load_models(models_dir: Path | None) -> dict[int, Path]:
    """Map object IDs to the obj_<id>.ply files in models_dir."""
    if models_dir is None:
        return {}
    models = {}
    for path in sorted(models_dir.glob("obj_*.ply")):
        match = re.fullmatch(r"obj_(\d+)\.ply", path.name)
        if match:
            models[int(match.group(1))] = path
    if not models:
        raise FileNotFoundError(f"No obj_<id>.ply models in {models_dir}")
    logger.info(f"Adding {len(models)} object models from {models_dir}: {sorted(models)}")
    return models


class Undistorter:
    """Undistort color and aligned depth with one map, keeping only valid pixels."""

    def __init__(self, intrinsic_matrix: np.ndarray, distortion: np.ndarray, size: tuple[int, int]):
        width, height = size
        # alpha=0: crop to pixels that are valid everywhere, so no black border.
        self.intrinsic_matrix, _ = cv2.getOptimalNewCameraMatrix(
            intrinsic_matrix, distortion, (width, height), 0, (width, height)
        )
        self.map_x, self.map_y = cv2.initUndistortRectifyMap(
            intrinsic_matrix, distortion, None, self.intrinsic_matrix, (width, height), cv2.CV_32FC1
        )

    def __call__(self, rgb: np.ndarray, depth: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rgb = cv2.remap(rgb, self.map_x, self.map_y, cv2.INTER_LINEAR)
        # Nearest neighbour, so depth is never blended across object edges.
        depth = cv2.remap(depth, self.map_x, self.map_y, cv2.INTER_NEAREST)
        return rgb, depth


def preview(rgb: np.ndarray, depth: np.ndarray, status: str) -> int:
    """Show color and depth side by side; return the key pressed, or -1."""
    depth_u8 = np.clip(depth / PREVIEW_MAX_DEPTH_M * 255, 0, 255).astype(np.uint8)
    depth_vis = cv2.applyColorMap(depth_u8, cv2.COLORMAP_TURBO)
    depth_vis[depth <= 0] = 0
    view = np.hstack([cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), depth_vis])
    cv2.putText(view, status, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
    cv2.putText(view, status, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.imshow(PREVIEW_WINDOW, view)
    return cv2.waitKey(1) & 0xFF


def main() -> None:
    args = parse_args()
    device = find_device(args.serial)
    serial = device.get_info(rs.camera_info.serial_number)
    name = device.get_info(rs.camera_info.name)
    # BOP depth_scale is millimetres per stored unit: keep the camera's native unit.
    depth_scale = round(device.first_depth_sensor().get_depth_scale() * 1000.0, 6)
    camera_class = realsense.RealSenseD405 if "D405" in name else realsense.RealSenseD435I
    logger.info(f"Using {name} (serial {serial}), depth unit {depth_scale} mm")

    camera = camera_class(name="bop_capture")
    dataset_logger = None
    try:
        camera.connect(serial_number=serial)
        if args.width or args.height:
            camera.configure_streams(
                [
                    realsense.StreamProfile.from_strings("color", args.width, args.height, "rgb8", args.fps),
                    realsense.StreamProfile.from_strings("depth", args.width, args.height, "z16", args.fps),
                ]
            )

        # The first capture starts the streams; its size fixes the intrinsics.
        rgbd = camera.capture_rgbd()
        height, width = rgbd.colors.shape[:2]
        intrinsic_matrix, distortion = camera.get_parameter("intrinsics", stream="color")
        model = color_distortion_model(device, width, height)

        undistort = None
        if not args.no_undistort and np.any(distortion != 0):
            if model not in OPENCV_LIKE_MODELS:
                raise RuntimeError(
                    f"The color stream uses the '{model}' distortion model, which OpenCV cannot "
                    "undistort. Rerun with --no-undistort."
                )
            undistort = Undistorter(intrinsic_matrix, distortion, (width, height))
            intrinsic_matrix = undistort.intrinsic_matrix
            logger.info(f"Undistorting color and depth ({model}, coefficients {np.round(distortion, 4)})")
        elif np.any(distortion != 0):
            logger.warning("Logging distorted images: BOP stores no distortion coefficients.")

        calibration = datatypes.CameraCalibration.from_intrinsic_matrix(
            intrinsic_matrix, width=width, height=height
        )
        logger.info(f"{width}x{height}, intrinsics:\n{np.round(intrinsic_matrix, 3)}")

        dataset_logger = data_loggers.BOPDatasetLogger(
            args.output,
            mode=args.mode,
            models=load_models(args.models_dir),
            camera=calibration,
            split_ratios={args.split: 1.0},
            images_per_scene=args.images_per_scene,
            image_ext=".png",  # lossless, like most real BOP datasets
            depth_scale=depth_scale,
        )

        saved = in_scene = 0
        next_auto = time.monotonic()
        while True:
            rgbd = camera.capture_rgbd()
            rgb, depth = rgbd.colors, np.asarray(rgbd.depth, dtype=np.float32)
            if undistort is not None:
                rgb, depth = undistort(rgb, depth)

            key = -1
            if not args.no_preview:
                scene = dataset_logger.current_scene
                status = f"saved {saved}  |  scene {scene[1] if scene else '-'}"
                key = preview(rgb, depth, status)

            save = key in (ord(" "), 13)
            if args.count and time.monotonic() >= next_auto:
                save = True
                next_auto = time.monotonic() + args.interval
            if save:
                # No annotations: the image gets an empty scene_gt entry.
                dataset_logger.log(datatypes.Image(rgb), depth=depth)
                saved += 1
                in_scene += 1
                logger.info(f"Saved frame {saved} to scene {dataset_logger.current_scene}")
            if key in (ord("n"), ord("N")) and in_scene:
                dataset_logger.new_scene()
                in_scene = 0
                logger.info(f"Started scene {dataset_logger.current_scene}")
            if key in (ord("q"), ord("Q"), 27) or (args.count and saved >= args.count):
                break
    except KeyboardInterrupt:
        logger.info("Stopped by Ctrl+C")
    finally:
        if dataset_logger is not None:
            # Writes scene_camera.json, scene_gt.json and camera.json.
            dataset_logger.close()
            logger.success(
                f"BOP dataset at {args.output}: images {dataset_logger.split_counts}, "
                f"scenes {dataset_logger.scene_counts}"
            )
        camera.disconnect()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
