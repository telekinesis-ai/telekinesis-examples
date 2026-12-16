"""
Capture a colour-mapped point cloud from a Zivid camera and
visualise it in Rerun.

Run from a terminal to avoid issues with Rerun's spawn mode.
"""
from loguru import logger

import rerun as rr

from telekinesis.medulla.cameras import zivid

def main():
    camera = zivid.Zivid2M70(name="my_zivid_camera")
    try:
        rr.init("Zivid_Pointcloud_Example", spawn=True)
        rr.log("/", rr.ViewCoordinates.RDF, static=True)
        camera.connect()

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
