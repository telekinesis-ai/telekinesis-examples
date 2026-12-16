"""
BabyROS recorder: record the "imu" topic to an MCAP file for ten seconds.

Run:
    python record.py
"""

import time

from telekinesis.dataengine import MCAPLogger


def main():
    """Record every message on the "imu" topic to imu.mcap."""

    # =========================== Record the Topic ===============================
    # topics takes a topic, a list or a wildcard: "camera/**" records every topic under camera,
    # and the default "**" every topic. The file is written as imu.mcap.partial until it closes.
    with MCAPLogger("imu.mcap", topics="imu") as recorder:
        print("Recording for 10 seconds...")
        time.sleep(10)

    # =========================== Check the Recording ============================
    print(f"Recorded {recorder.num_messages} messages on {recorder.topics} to {recorder.path}")


if __name__ == "__main__":
    main()
