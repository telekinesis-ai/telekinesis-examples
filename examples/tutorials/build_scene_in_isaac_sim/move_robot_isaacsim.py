"""
Checks in Isaac Sim that Synapse can connect to the robot you added and move it: a UR10e
moves to its home position.

Joint angles are in degrees.

Isaac Sim must be running with the Telekinesis Isaac Sim extension and your scene open.

Run:
    python move_robot_isaacsim.py
"""

from loguru import logger

from telekinesis.synapse.robots.manipulators import universal_robots


def main():
    """Move the robot in Isaac Sim to its home position."""

    robot = universal_robots.UniversalRobotsUR10E(name="ur10e")

    try:
        # =========================== Connect Robot ==================================
        # Replace with your robot's prim path in the Stage tree.
        robot.connect(simulation_prim_path="/World/vention_table/robot_mount/UR10e_assembly/UR10e")

        # =========================== Set Speed ======================================
        # Joint in deg/s and deg/s^2.
        robot.set_joint_speed(speed=20.0)
        robot.set_joint_acceleration(acceleration=20.0)

        # =========================== Move Robot =====================================
        robot.set_joint_positions(joint_positions=[0, -90, -90, -90, 90, 0])  # home
        logger.success(f"Joint positions: {[round(angle, 1) for angle in robot.get_joint_positions()]}")
    finally:
        robot.disconnect()
        robot.shutdown()


if __name__ == "__main__":
    main()
