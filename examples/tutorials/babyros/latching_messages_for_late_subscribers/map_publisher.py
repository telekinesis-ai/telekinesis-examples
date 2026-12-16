"""
BabyROS map publisher: publish a map once and keep it for subscribers that start later.

Run:
    python map_publisher.py
"""

import time

import numpy as np

import babyros


def build_map() -> dict:
    """Build a 20 x 20 occupancy grid: 0 is free, 100 is occupied."""
    grid = np.zeros((20, 20), dtype=np.int8)
    grid[0, :] = grid[-1, :] = grid[:, 0] = grid[:, -1] = 100  # walls
    grid[5:8, 10:15] = 100  # an obstacle
    return {"resolution": 0.05, "origin": [0.0, 0.0, 0.0], "grid": grid}


def main():
    """Publish the map once, then stay alive so late subscribers still receive it."""

    # =========================== Create a Latched Publisher =====================
    # Keeps the last depth messages for late subscribers, as long as this script runs.
    map_pub = babyros.node.Publisher(topic="map", durability=babyros.node.Durability.TRANSIENT_LOCAL, depth=1)

    # =========================== Publish Once ===================================
    # To change the map, publish it again: late subscribers then receive the new one.
    map_pub.publish(data=build_map())
    print("Published the map once. Start map_subscriber.py at any time.")

    try:
        # =========================== Keep the Script Running ========================
        # The nodes work in the background; sleep until Ctrl+C.
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        # =========================== Delete the Publisher ===========================
        # Release the topic, even after Ctrl+C or an error.
        map_pub.delete()


if __name__ == "__main__":
    main()
