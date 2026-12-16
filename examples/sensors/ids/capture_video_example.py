"""
Stream live color video from an IDS camera, with parameter tuning before
logging each frame to Rerun.

Run from a terminal to avoid issues with Rerun's spawn mode.

Camera parameters can be set in two ways:
1) In IDS peak Cockpit: connect to the camera, adjust the parameters, then close
   Cockpit, because only one program can use the camera at a time. The values stay
   until the camera is disconnected or the PC restarts.
2) In code: get_parameter() reads a value and set_parameter() changes it. The
   supported names are the keys of ids.IDS.parameter_name_to_type_map, plus
   "OutputPixelFormat".
"""
import time
from loguru import logger

import rerun as rr

from telekinesis.medulla.cameras import ids


def main():
    camera = ids.IDSU336L0CX(name="my_ids_camera")
    try:
        rr.init("IDS_Video_Example", spawn=True)
        camera.connect(serial_number="4108615854")  # Replace with your camera's serial number

        camera.set_parameter("OutputPixelFormat", "RGB_8")
        camera.set_parameter("ExposureAuto", "Off")
        camera.set_parameter("ExposureTime", 30000.0)
        camera.set_parameter("AcquisitionFrameRate", 20.0)

        end_time = time.time() + 10
        while time.time() < end_time:
            image = camera.capture_image()
            if image is None:
                logger.warning("Image is none")
                continue
            rr.log("Continuous_Image_Capture", rr.Image(image.to_numpy()))
    except Exception as e:
        logger.error(f"Unable to stream video. {type(e).__name__}: {e}")
    finally:
        rr.disconnect()
        camera.disconnect()


if __name__ == "__main__":
    main()
