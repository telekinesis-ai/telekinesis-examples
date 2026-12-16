"""
BabyROS sensor subscriber: receive the three kinds of message from sensor_publisher.py
and print what arrives.

Run:
    python sensor_subscriber.py
"""

import time

import babyros


def on_status(msg: dict):
    """A plain dictionary arrives as a plain dictionary."""
    print(f"robot/status  seq {msg['seq']}: mode {msg['mode']}, battery {msg['battery']}")


def on_depth(msg: dict):
    """A NumPy array arrives as a read-only NumPy array, with the same shape and dtype."""
    depth = msg["depth"]  # Call depth.copy() before you change it.
    print(f"camera/depth  seq {msg['seq']}: {depth.shape} {depth.dtype}, mean {depth.mean():.2f} m")


def on_color(msg: dict):
    """Telekinesis datatypes arrive as the same datatypes."""
    print(f"camera/color  {msg['image']}, {msg['points'].to_numpy().shape[0]} points")


def main():
    """Subscribe to all three topics and print each message until Ctrl+C."""

    # =========================== Create the Subscribers =========================
    subs = [
        babyros.node.Subscriber(topic="robot/status", callback=on_status),
        babyros.node.Subscriber(topic="camera/depth", callback=on_depth),
        babyros.node.Subscriber(topic="camera/color", callback=on_color),
    ]

    try:
        # =========================== Keep the Script Running ========================
        # The nodes work in the background; sleep until Ctrl+C.
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        # =========================== Delete the Subscribers =========================
        # Release the topic, even after Ctrl+C or an error.
        for sub in subs:
            sub.delete()


if __name__ == "__main__":
    main()
