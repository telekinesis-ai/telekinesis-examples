"""
Stream live video from a webcam over BabyROS.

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
    rr.log("Continuous_Image_Capture", rr.Image(image.to_numpy()))


def main():
    rr.init("Webcam_Example", spawn=True)

    name = "my_webcam_camera"
    base_topic = f"medulla/camera/Webcam/{name}"

    start_video_stream_publisher = node.Publisher(topic=f"{base_topic}/start_stream")
    stop_video_stream_publisher = node.Publisher(topic=f"{base_topic}/stop_stream")
    video_subscriber = node.Subscriber(topic=f"{base_topic}/stream/image", callback=log_video)

    try:
        start_video_stream_publisher.publish(data={})
        time.sleep(10)
        stop_video_stream_publisher.publish(data={})
    except KeyboardInterrupt:
        logger.info("Shutting down.")
    finally:
        rr.disconnect()
        start_video_stream_publisher.delete()
        stop_video_stream_publisher.delete()
        video_subscriber.delete()
        node.SessionManager.delete()
        logger.info("Completed cleanup.")


if __name__ == "__main__":
    main()
