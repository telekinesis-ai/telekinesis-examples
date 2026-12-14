"""
Telekinesis: add your own suction gripper to a UR10e in Isaac Sim.

The gripper is a class of your own. In Isaac Sim it is a Surface Gripper, which Add Tool already
loaded into the scene and mounted on the robot's flange. The script connects to the robot and the
gripper, moves the robot and grips and releases.

Run:
    python add_custom_suction_gripper_in_isaacsim.py
"""

from telekinesis.synapse.robots.manipulators import universal_robots
from telekinesis.synapse.tools.suction_grippers import abstract_gripper


class MySuctionGripper(abstract_gripper.AbstractSuctionGripper):
    """Your gripper. Every command comes from the base class."""


def main():
    """Connect to a robot and your suction gripper in Isaac Sim, move the robot and grip."""

    gripper = MySuctionGripper()
    robot = universal_robots.UniversalRobotsUR10E(name="ur10e")

    try:
        # =========================== Connect ========================================
        # Replace with the prim paths of the robot and of your gripper in the Stage tree.
        robot.connect(simulation_prim_path="/World/vention_table/robot_mount/UR10e_assembly/UR10e")
        gripper.connect(
            simulation_prim_path="/World/vention_table/robot_mount/UR10e_assembly/my_suction_gripper"
        )

        # =========================== Move Robot =====================================
        robot.set_joint_positions(joint_positions=[0, -90, -90, -90, 90, 0])  # home

        # =========================== Grip ===========================================
        # Isaac Sim does not simulate vacuum: the level is stored, so the same call sets up your
        # real gripper later, but it does not change the grip.
        gripper.set_vacuum_level(60)
        gripper.grasp()
        print(f"Part held: {gripper.get_part_present()}")
        gripper.release()
        print(f"Part held: {gripper.get_part_present()}")
    finally:
        robot.disconnect()
        gripper.disconnect()
        gripper.shutdown()
        robot.shutdown()


if __name__ == "__main__":
    main()
