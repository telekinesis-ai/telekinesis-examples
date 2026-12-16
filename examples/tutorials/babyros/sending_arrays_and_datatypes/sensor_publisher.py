"""
BabyROS sensor publisher: send a plain dictionary, a dictionary with a NumPy array and
Telekinesis datatypes, each on its own topic, once a second.

Run:
    python sensor_publisher.py
"""

import time

import numpy as np
from telekinesis import datatypes

import babyros


def main():
    """Publish one message of each kind every second until Ctrl+C."""

    # =========================== Create the Publishers ==========================
    status_pub = babyros.node.Publisher(topic="robot/status")
    depth_pub = babyros.node.Publisher(topic="camera/depth")
    color_pub = babyros.node.Publisher(topic="camera/color")

    seq = 0
    try:
        while True:
            # =========================== Publish a Plain Dictionary =====================
            # Sent as JSON.
            status_pub.publish(data={"seq": seq, "mode": "running", "battery": 0.87})

            # =========================== Publish a NumPy Array ==========================
            # Each array is sent as its raw bytes, with its shape and dtype; the rest as JSON.
            depth = np.full((480, 640), 0.5, dtype=np.float32)  # depth in meters
            depth_pub.publish(data={"seq": seq, "depth": depth})

            # =========================== Publish Telekinesis Datatypes ==================
            # Sent in the Apache Arrow format, LZ4-compressed. Every value must be a datatype.
            color = np.zeros((480, 640, 3), dtype=np.uint8)
            points = np.random.rand(1000, 3).astype(np.float32)
            color_pub.publish(data={"image": datatypes.Image(color), "points": datatypes.Points3D(points)})

            print(f"Published seq {seq}")
            seq += 1
            time.sleep(1.0)
    except KeyboardInterrupt:
        pass
    finally:
        # =========================== Delete the Publishers ==========================
        # Release the topic, even after Ctrl+C or an error.
        status_pub.delete()
        depth_pub.delete()
        color_pub.delete()


if __name__ == "__main__":
    main()
