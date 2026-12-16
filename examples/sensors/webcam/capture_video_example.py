"""
Stream live color video from a webcam, logging each frame to Rerun.

Run from a terminal to avoid issues with Rerun's spawn mode.
"""
import time
from loguru import logger

import rerun as rr

from telekinesis.medulla.cameras import webcam


def main():
    camera = webcam.Webcam(name="my_webcam_camera")
    try:
        rr.init("Webcam_Example", spawn=True)
        camera.connect(camera_id=0)

        end_time = time.time() + 10
        while time.time() < end_time:
            image = camera.capture_image()
            rr.log("Continuous_Image_Capture", rr.Image(image.to_numpy()))
    except Exception as e:
        logger.error(f"Unable to stream video. {type(e).__name__}: {e}")
    finally:
        rr.disconnect()
        camera.disconnect()


if __name__ == "__main__":
    main()
