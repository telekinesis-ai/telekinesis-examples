"""
Print the current flange pose of the UR10e, to use as the home pose of the calibration.

Run:
    python read_home_pose.py
"""

from telekinesis.synapse.robots.manipulators import universal_robots


def main():
    """Connect to the robot and print its flange pose."""

    robot = universal_robots.UniversalRobotsUR10E(name="ur10e")
    try:
        # =========================== Connect Robot ==================================
        robot.connect(ip="192.168.1.100")  # Replace with your UR controller IP.
        # Read the flange pose: the default TCP, with zero offset.
        robot.active_tcp = robot.default_tcp

        # =========================== Read Pose ======================================
        # [x, y, z, rx, ry, rz] in meters and Euler XYZ degrees, in the robot base frame.
        print(robot.get_cartesian_pose())
    finally:
        robot.disconnect()
        robot.shutdown()


if __name__ == "__main__":
    main()
