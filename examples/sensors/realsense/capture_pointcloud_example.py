"""
Capture a colour-mapped point cloud from a RealSense camera and
visualise it in Rerun.

Run from a terminal to avoid issues with Rerun's spawn mode.
"""
from loguru import logger

import rerun as rr

from telekinesis.medulla.cameras import realsense
from telekinesis.medulla.cameras.realsense import StreamProfile

def main():
    camera = realsense.RealSenseD435I(name="my_realsense_camera")
    try:
        rr.init("RealSense_Pointcloud_Example", spawn=True)
        rr.log("/", rr.ViewCoordinates.RDF, static=True)
        camera.connect(serial_number="244222074143")  # Replace with your camera's serial number
        camera.set_parameter(
            "stream_profile",
            StreamProfile.from_strings("color", 1280, 720, "rgb8", 30),
        )

        point_cloud = camera.capture_pointcloud()
        rr.log(
            "Pointcloud_Capture",
            rr.Points3D(
                positions=point_cloud.positions, 
                colors=point_cloud.colors
            )
        )
    except Exception as e:
        logger.error(
            f"Unable to capture point cloud. Caught exception: {type(e).__name__}: {e}"
        )
    finally:
        rr.disconnect()
        camera.disconnect()

if __name__ == "__main__":
    main()
