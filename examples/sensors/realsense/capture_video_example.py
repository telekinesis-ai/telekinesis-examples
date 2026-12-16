"""
Stream live color video from a RealSense camera, logging each frame to Rerun.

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
            StreamProfile.from_strings("color", 1280, 720, "bgr8", 30),
        )

        end_time = time.time() + 10
        while time.time() < end_time:
            image = camera.capture_image()
            if image is None:
                logger.warning("Image is none")
                continue
            rr.log("Continuous_Image_Capture", rr.Image(image.to_rgb().to_numpy()))
    except Exception as e:
        logger.error(f"Unable to stream video. {type(e).__name__}: {e}")
    finally:
        rr.disconnect()
        camera.disconnect()


if __name__ == "__main__":
    main()
