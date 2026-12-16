"""
Connect to an IDS camera, set parameters, capture a color image, and disconnect.

Run from a terminal to avoid issues with Rerun's spawn mode.

Camera parameters can be set in two ways:
1) In IDS peak Cockpit: connect to the camera, adjust the parameters, then close
   Cockpit, because only one program can use the camera at a time. The values stay
   until the camera is disconnected or the PC restarts.
2) In code: get_parameter() reads a value and set_parameter() changes it. The
   supported names are the keys of ids.IDS.parameter_name_to_type_map, plus
   "OutputPixelFormat".
"""
from loguru import logger
import rerun as rr

from telekinesis.medulla.cameras import ids

def main():
    camera = ids.IDSU336L0CX(name="my_ids_camera")
    try:
        rr.init("IDS_Color_Image_Example", spawn=True)
        camera.connect(serial_number="4108615854")  # Replace with your camera's serial number

        logger.info(f"ExposureTime: {camera.get_parameter('ExposureTime')}")
        camera.set_parameter("OutputPixelFormat", "RGB_8")
        camera.set_parameter("ExposureAuto", "Off")
        camera.set_parameter("ExposureTime", 30000.0)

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
