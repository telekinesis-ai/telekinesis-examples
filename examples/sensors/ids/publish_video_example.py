"""
Stream live video from an IDS camera over BabyROS.

Start camera_loop.py in another terminal first. It connects to the camera and stays
running to answer the requests from this script.

Run from a terminal to avoid issues with Rerun's spawn mode.
"""
import time

from loguru import logger
import rerun as rr

from babyros import node
from telekinesis import datatypes


def log_video(image: datatypes.Image) -> None:
    """Log one video frame to the Rerun viewer."""
    rr.log("Continuous_Image_Capture", rr.Image(image.to_numpy(copy=False)))


def main():
    rr.init("IDS_Example", spawn=True)

    name = "my_ids_camera"
    base_topic = f"medulla/camera/IDSU336L0CX/{name}"

    stream_client = node.Client(topic=f"{base_topic}/stream_control")
    video_subscriber = node.Subscriber(topic=f"{base_topic}/stream/image", callback=log_video)

    try:
        stream_client.request(
            data={
                "stream_type": datatypes.String("image"),
                "stream_command": datatypes.String("start"),
            }
        )
        time.sleep(10)
        stream_client.request(data={"stream_command": datatypes.String("stop")})
    except KeyboardInterrupt:
        logger.info("Shutting down.")
    finally:
        rr.disconnect()
        stream_client.delete()
        video_subscriber.delete()
        node.SessionManager.delete()
        logger.info("Completed cleanup.")


if __name__ == "__main__":
    main()
