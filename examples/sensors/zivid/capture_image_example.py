"""
Connect to a Zivid camera, capture a color image, and disconnect.

Run from a terminal to avoid issues with Rerun's spawn mode.
"""
from loguru import logger
import rerun as rr

from telekinesis.medulla.cameras import zivid

def main():
    camera = zivid.Zivid2M70(name="my_zivid_camera")

    try:
        rr.init("Zivid_Color_Image_Example", spawn=True)
        camera.connect()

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
