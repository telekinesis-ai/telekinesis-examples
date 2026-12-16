"""
BabyROS subscriber: print every IMU reading received on the "imu" topic, through a Zenoh router.

Run:
    python subscriber.py
"""

import time

import babyros


def on_imu(msg: dict):
    """Print one IMU reading. BabyROS calls this on a background thread for every message."""
    print(f"Received seq {msg['seq']}: acceleration {msg['acceleration']}")


def main():
    """Subscribe to the "imu" topic and print each message until Ctrl+C."""

    # =========================== Connect to the Router ==========================
    # Call before creating any node. Multicast discovery stays on as well.
    babyros.configure(connect_endpoints=["tcp/192.168.1.50:7447"])  # Replace with your router's IP address.

    # =========================== Create the Subscriber ==========================
    # Keeps only the latest message if on_imu() falls behind. To queue them instead,
    # pass history="keep_all", depth=100.
    imu_sub = babyros.node.Subscriber(topic="imu", callback=on_imu)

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
        imu_sub.delete()


if __name__ == "__main__":
    main()
