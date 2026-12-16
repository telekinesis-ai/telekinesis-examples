"""
Connect to a RealSense camera, capture a color image, and disconnect.

Run from a terminal to avoid issues with Rerun's spawn mode.
"""
from loguru import logger
import rerun as rr

from telekinesis.medulla.cameras import realsense
from telekinesis.medulla.cameras.realsense import StreamProfile

def main():
    camera = realsense.RealSenseD435I(name="my_realsense_camera")
    try:
        rr.init("RealSense_Color_Image_Example", spawn=True)
        camera.connect(serial_number="244222074143")  # Replace with your camera's serial number
        camera.set_parameter(
            "stream_profile",
            StreamProfile.from_strings("color", 848, 480, "bgra8", 30),
        )

        image = camera.capture_image()
        rgb_image = image.to_rgb().to_numpy()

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
