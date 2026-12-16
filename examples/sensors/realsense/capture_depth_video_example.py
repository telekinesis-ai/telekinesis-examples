"""
Stream live depth video from a RealSense camera with a turbo colour map.

Run from a terminal to avoid issues with Rerun's spawn mode.
"""
import time
from loguru import logger

import rerun as rr

from telekinesis.medulla.cameras import realsense
from telekinesis.medulla.cameras.realsense import StreamProfile


def main():
    camera = realsense.RealSenseD435I(name="my_realsense_camera")
    try:
        rr.init("RealSense_Video_Example", spawn=True)
        camera.connect(serial_number="123456789012")  # Replace with your camera's serial number
        camera.set_parameter(
            "stream_profile",
            StreamProfile.from_strings("depth", 1280, 720, "z16", 30),
        )

        end_time = time.time() + 10
        while time.time() < end_time:
            depth_image = camera.capture_depth()
            rr.log(
                "Continuous_Depth_Image_Capture",
                rr.DepthImage(
                    depth_image.depth,
                    meter=1.0,                # values are already in metres
                    colormap="turbo",
                    depth_range=(0.0, 3.0),   # 0–3 metres
                ),
            )
    except Exception as e:
        logger.error(f"Unable to stream video. {type(e).__name__}: {e}")
    finally:
        rr.disconnect()
        camera.disconnect()


if __name__ == "__main__":
    main()
