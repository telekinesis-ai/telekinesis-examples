"""
BabyROS topic monitor: list the topics that live BabyROS nodes use, then report the "imu"
nodes as they come and go.

Run:
    python topic_monitor.py
"""

import babyros
from babyros.node import list_topics


def main():
    """Print the live topics once, then watch the "imu" topic until Ctrl+C."""

    # =========================== Wait for Discovery =============================
    # Find the other nodes before sending anything, so the first message or request is not lost.
    babyros.configure(open_return_conditions_connect_scouted=True)

    # =========================== List the Live Topics ===========================
    # Each key is babyros/<kind>/<topic>, where the kind is publisher, subscriber, server or client.
    # timeout is how long to wait for answers; raise it on a slow network.
    print("Live topics:")
    for _, key in list_topics(timeout=3.0):
        print(f"  {key}")

    # =========================== Watch Nodes Come and Go ========================
    # "*" matches one level of the key and "**" any number: "*/imu" is every node on "imu".
    print("Watching for changes (Ctrl+C to stop)")
    try:
        for online, key in list_topics(key_expr="*/imu", watch=True):
            print(f"  {'ONLINE ' if online else 'OFFLINE'}  {key}")
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
