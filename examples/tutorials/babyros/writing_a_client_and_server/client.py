"""
BabyROS client: ask the gripper server to move its fingers to an opening width, in millimeters,
and print where they stopped.

Run:
    python client.py 20
"""

import sys

import babyros


def main():
    """Send the width from the command line to the gripper server and print the reply."""
    width = float(sys.argv[1])

    # =========================== Wait for Discovery =============================
    # Find the other nodes before sending anything, so the first message or request is not lost.
    babyros.configure(open_return_conditions_connect_scouted=True)

    # =========================== Create the Client ==============================
    # timeout is how many seconds each request waits for a reply.
    client = babyros.node.Client(topic="gripper/set_width", timeout=3.0)

    try:
        # =========================== Send the Request and Read the Reply ============
        # A list of replies, empty if no server answered in time or the server sent an error.
        replies = client.request(data={"width_mm": width})
        if replies:
            reply = replies[0]
            state = "holding a part" if reply["holding"] else "empty"
            print(f"Gripper stopped at {reply['width_mm']:.0f} mm, {state}.")
        else:
            print("No reply from the gripper.")
    finally:
        # =========================== Delete the Client ==============================
        # Release the topic, even after Ctrl+C or an error.
        client.delete()


if __name__ == "__main__":
    main()
