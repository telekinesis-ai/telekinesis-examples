"""
BabyROS map subscriber: receive the map, even if map_publisher.py published it before this
script started.

Run:
    python map_subscriber.py
"""

import time

import numpy as np

import babyros


def on_map(msg: dict):
    """Print the size of the map and how many of its cells are occupied."""
    grid = msg["grid"]
    occupied = int(np.count_nonzero(grid == 100))
    print(f"Received map: {grid.shape[1]} x {grid.shape[0]} cells at {msg['resolution']} m/cell, {occupied} occupied")


def main():
    """Subscribe to the latched "map" topic and print the map until Ctrl+C."""

    # =========================== Create a Latched Subscriber ====================
    # Must also be TRANSIENT_LOCAL: a default subscriber misses messages sent before it started.
    map_sub = babyros.node.Subscriber(
        topic="map", callback=on_map, durability=babyros.node.Durability.TRANSIENT_LOCAL, depth=1
    )
    print("Waiting for the map...")

    try:
        # =========================== Keep the Script Running ========================
        # The nodes work in the background; sleep until Ctrl+C.
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        # =========================== Delete the Subscriber ==========================
        # Release the topic, even after Ctrl+C or an error.
        map_sub.delete()


if __name__ == "__main__":
    main()
