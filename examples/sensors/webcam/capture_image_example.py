"""
Connect to a webcam, capture a color image, and disconnect.

Run from a terminal to avoid issues with Rerun's spawn mode.
"""
from loguru import logger
import rerun as rr

from telekinesis.medulla.cameras import webcam

def main():
    camera = webcam.Webcam(name="my_webcam_camera")
    try:
        rr.init("Webcam_Color_Image_Example", spawn=True)
        camera.connect(camera_id=0)

        image = camera.capture_image()
        rgb_image = image.to_numpy()

        rr.log("Color_Image_Capture", rr.Image(rgb_image))
    except Exception as e:
        logger.error(
            f"Unable to capture color image. Caught exception: {type(e).__name__}: {e}"
        )
    finally:
        rr.disconnect()
        camera.disconnect()

if __name__ == "__main__":
    main()
