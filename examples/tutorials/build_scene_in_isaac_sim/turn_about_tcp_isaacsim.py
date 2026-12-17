"""
Checks in Isaac Sim that the TCP you added sits between the fingertips: a UR10e tilts its
gripper to both sides while the TCP stays at the same point.

Poses are [x, y, z, rx, ry, rz] in meters and Euler XYZ degrees; joint angles are in degrees.

Isaac Sim must be running with the Telekinesis Isaac Sim extension and your scene open.

Run:
    python turn_about_tcp_isaacsim.py
"""

from loguru import logger

from telekinesis.synapse.robots.manipulators import universal_robots


def main():
    """Tilt the gripper about its TCP in Isaac Sim."""

    robot = universal_robots.UniversalRobotsUR10E(name="ur10e")

    try:
        # =========================== Connect Robot ==================================
        # Replace with your robot's prim path in the Stage tree.
        robot.connect(simulation_prim_path="/World/vention_table/robot_mount/UR10e_assembly/UR10e")

        # =========================== Add TCP ========================================
        # The point between the fingertips, 0.21 m from the flange.
        # Replace with the values of the TCP you added in Isaac Sim.
        robot.add_tcp(name="gripper_tcp", transform=[0, 0, 0.21, 0, 0, 0], set_active=True)

        # =========================== Set Speed ======================================
        # Joint in deg/s and deg/s^2, Cartesian in m/s and m/s^2.
        robot.set_joint_speed(speed=20.0)
        robot.set_joint_acceleration(acceleration=20.0)
        robot.set_cartesian_speed(speed=0.2)
        robot.set_cartesian_acceleration(acceleration=0.2)

        # =========================== Turn About TCP =================================
        robot.set_joint_positions(joint_positions=[0, -90, -90, -90, 90, 0])  # home
        x, y, z, rx, ry, rz = robot.get_cartesian_pose()

        for tilt in (20, -20, 0):
            robot.set_cartesian_pose(cartesian_pose=[x, y, z, rx, ry + tilt, rz])
            logger.success(f"TCP position at {tilt} degrees: {[round(value, 3) for value in robot.get_cartesian_pose()[:3]]}")
    finally:
        robot.disconnect()
        robot.shutdown()


if __name__ == "__main__":
    main()
