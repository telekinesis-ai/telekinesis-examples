"""
Camera loop for the IDS camera.
"""
import time

from loguru import logger

from babyros import node
from telekinesis.medulla.cameras import ids


def main():
    camera = None
    try:
        camera = ids.IDSU336L0CX(name="my_ids_camera")
        camera.connect(serial_number="4108615854")  # Replace with your camera's serial number
        camera.set_parameter("OutputPixelFormat", "RGB_8")
        camera.set_parameter("ExposureAuto", "Off")
        camera.set_parameter("ExposureTime", 30000.0)
        camera.set_parameter("AcquisitionFrameRate", 20.0)
        logger.info("Camera Server is running... Press Ctrl+C to stop.")
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        logger.info("Shutting down server...")
    finally:
        if camera is not None:
            camera.disconnect()
            node.SessionManager.delete()
        logger.info("Completed cleanup.")


if __name__ == "__main__":
    main()
