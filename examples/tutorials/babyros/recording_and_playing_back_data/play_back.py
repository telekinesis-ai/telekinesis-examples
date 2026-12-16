"""
BabyROS player: play back an MCAP recording and publish every recorded message on its topic again, at 10 Hz.

Run:
    python play_back.py
"""

import time

from telekinesis.dataengine import MCAPLogger

import babyros


def main():
    """Read imu.mcap and publish each message on the topic it was recorded from."""

    # =========================== Wait for Discovery =============================
    # Find the other nodes before sending anything, so the first message or request is not lost.
    babyros.configure(open_return_conditions_connect_scouted=True)

    publishers = {}
    try:
        # =========================== Publish Each Recorded Message ==================
        # read() yields (topic, msg) in recording order, decoded as a subscriber receives it.
        for topic, msg in MCAPLogger.read("imu.mcap"):
            if topic not in publishers:
                publishers[topic] = babyros.node.Publisher(topic=topic)
            publishers[topic].publish(data=msg)
            print(f"Played back seq {msg['seq']} on {topic}")
            time.sleep(0.1)  # read() has no timestamps, so play back at the 10 Hz of publisher.py.
    finally:
        # =========================== Delete the Publishers ==========================
        # Release the topic, even after Ctrl+C or an error.
        for pub in publishers.values():
            pub.delete()


if __name__ == "__main__":
    main()
