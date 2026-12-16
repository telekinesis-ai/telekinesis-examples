"""
BabyROS publisher: send a simulated IMU reading on the "imu" topic ten times a second,
through a Zenoh router.

Run:
    python publisher.py
"""

import time

import babyros


def main():
    """Publish an IMU reading on the "imu" topic at 10 Hz until Ctrl+C."""

    # =========================== Connect to the Router ==========================
    # Call before creating any node. Multicast discovery stays on as well.
    babyros.configure(connect_endpoints=["tcp/192.168.1.50:7447"])  # Replace with your router's IP address.

    # =========================== Create the Publisher ===========================
    # The first node of a script opens its connection to the network; there is no master to start.
    imu_pub = babyros.node.Publisher(topic="imu")

    seq = 0
    try:
        # =========================== Publish in a Loop ==============================
        while True:
            # A dictionary of numbers, strings, booleans and lists is sent as JSON.
            msg = {"seq": seq, "acceleration": [0.1, 0.0, 9.8], "gyro": [0.0, 0.01, 0.0]}
            imu_pub.publish(data=msg)
            print(f"Published seq {seq}")
            seq += 1
            time.sleep(0.1)  # 10 Hz
    except KeyboardInterrupt:
        pass
    finally:
        # =========================== Delete the Publisher ===========================
        # Release the topic, even after Ctrl+C or an error.
        imu_pub.delete()


if __name__ == "__main__":
    main()
