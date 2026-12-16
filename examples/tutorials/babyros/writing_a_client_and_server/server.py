"""
BabyROS server: a simulated OnRobot RG2 gripper that moves its fingers to the opening width a
client asks for on the "gripper/set_width" topic, and replies with where they stopped.

Run:
    python server.py
"""

import time

import babyros

MAX_WIDTH_MM = 110.0  # The OnRobot RG2 opens up to 110 mm.
PART_WIDTH_MM = 50.0  # The simulated part between the fingers is 50 mm wide.


def set_width(request: dict) -> dict:
    """Move the fingers to the requested width. BabyROS calls this for every request."""
    # If this raises, for example on a width out of range, the client receives the error instead.
    width = float(request["width_mm"])
    if not 0.0 <= width <= MAX_WIDTH_MM:
        raise ValueError(f"width_mm must be between 0 and {MAX_WIDTH_MM:.0f}, got {width:.0f}")

    # Closing on the part stops the fingers at the part's width.
    holding = width < PART_WIDTH_MM
    reached = PART_WIDTH_MM if holding else width
    time.sleep(0.5)  # The time the fingers take to move.

    print(f"Request: {width:.0f} mm, stopped at {reached:.0f} mm, holding a part: {holding}")
    return {"width_mm": reached, "holding": holding}


def main():
    """Serve "gripper/set_width" requests until Ctrl+C."""

    # =========================== Create the Server ==============================
    server = babyros.node.Server(topic="gripper/set_width", callback=set_width)
    print("Gripper ready.")

    try:
        # =========================== Keep the Script Running ========================
        # The nodes work in the background; sleep until Ctrl+C.
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        # =========================== Delete the Server ==============================
        # Release the topic, even after Ctrl+C or an error.
        server.delete()


if __name__ == "__main__":
    main()
