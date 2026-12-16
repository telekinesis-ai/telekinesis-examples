"""
Capture a single image and stream live video over BabyROS via a client helper.

Start camera_loop.py in another terminal first. It connects to the camera and stays
running to answer the requests from this script.

Run from a terminal to avoid issues with Rerun's spawn mode.
"""
import time

from loguru import logger
import rerun as rr
import numpy as np

from babyros import node
from telekinesis import datatypes


class IDSClient:
    """Helper class for communicating with the IDS camera over BabyROS."""

    def __init__(self, name: str) -> None:
        """
        Create the clients for the camera's capture and stream_control servers.

        Args:
            name (str): Name of the camera, the same as in camera_loop.py.
        """
        self._name = name
        self._base_topic = f"medulla/camera/IDSU336L0CX/{self._name}"

        self._capture_client = node.Client(topic=f"{self._base_topic}/capture")
        self._stream_client = node.Client(topic=f"{self._base_topic}/stream_control")

    def capture(self) -> np.ndarray:
        """
        Ask the camera server to capture a single image.

        Returns:
            np.ndarray: The captured image.

        Raises:
            IndexError: If the camera server does not answer or reports an error.
        """
        response = self._capture_client.request(
            data={"capture_type": datatypes.String("image")}
        )
        return response[0]["capture"].to_numpy()

    def start_stream(self) -> None:
        """Ask the camera server to start publishing video frames."""
        self._stream_client.request(
            data={
                "stream_type": datatypes.String("image"),
                "stream_command": datatypes.String("start"),
            }
        )

    def stop_stream(self) -> None:
        """Ask the camera server to stop publishing video frames."""
        self._stream_client.request(data={"stream_command": datatypes.String("stop")})

    def delete(self) -> None:
        """Release the BabyROS clients."""
        self._capture_client.delete()
        self._stream_client.delete()


def log_image(image: np.ndarray) -> None:
    """Log the captured image to the Rerun viewer."""
    rr.log("Single_Image_Capture", rr.Image(image))


def log_video(image: datatypes.Image) -> None:
    """Log one video frame to the Rerun viewer."""
    rr.log("Continuous_Image_Capture", rr.Image(image.to_numpy(copy=False)))


def main():
    rr.init("IDS_Example", spawn=True)

    camera = None
    video_subscriber = None
    try:
        name = "my_ids_camera"
        camera = IDSClient(name=name)
        base_topic = f"medulla/camera/IDSU336L0CX/{name}"

        video_subscriber = node.Subscriber(topic=f"{base_topic}/stream/image", callback=log_video)

        log_image(camera.capture())

        camera.start_stream()
        time.sleep(5)
        camera.stop_stream()
    except KeyboardInterrupt:
        logger.info("Shutting down.")
    finally:
        rr.disconnect()
        if camera is not None:
            camera.delete()
        if video_subscriber is not None:
            video_subscriber.delete()
        node.SessionManager.delete()
        logger.info("Cleanup complete.")


if __name__ == "__main__":
    main()
