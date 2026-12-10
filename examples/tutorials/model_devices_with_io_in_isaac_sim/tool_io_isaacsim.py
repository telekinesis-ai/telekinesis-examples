"""
Telekinesis digital IO in Isaac Sim: a UR10e switches its digital output DO1, and the
tool on its flange switches on and off.

The scene's Action Graph watches DO1 with an On IO Change node and drives the tool's
joint: DO1 high switches the tool on, DO1 low switches it off.

Isaac Sim must be running with the Telekinesis Isaac Sim extension and the scene of this
tutorial open.

Run:
    python tool_io_isaacsim.py
"""

import time

from telekinesis.synapse.robots.manipulators import universal_robots


def main():
    """Switch the tool on and off by switching the robot's digital output DO1."""

    robot = universal_robots.UniversalRobotsUR10E(name="ur10e")

    try:
        # =========================== Connect Robot ==================================
        # Replace with your robot's prim path in the Stage tree.
        robot.connect(simulation_prim_path="/World/UR10e_assembly/UR10e")

        # ======================== Switch the Tool On and Off ========================
        robot.io.write("DO1", True)  # switch the tool on
        print(f"DO1 = {robot.io.read('DO1')}: tool on")
        time.sleep(3)

        robot.io.write("DO1", False)  # switch the tool off
        print(f"DO1 = {robot.io.read('DO1')}: tool off")
        time.sleep(3)
    finally:
        robot.disconnect()
        robot.shutdown()


if __name__ == "__main__":
    main()
