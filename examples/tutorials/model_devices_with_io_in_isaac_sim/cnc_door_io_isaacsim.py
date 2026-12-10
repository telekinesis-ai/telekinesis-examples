"""
Telekinesis digital IO in Isaac Sim: a UR10e switches its digital output DO0, and the
CNC machine's door slides open and closed.

The scene's Action Graph watches DO0 with an On IO Change node and drives the door's
sliding joint: DO0 high opens the door, DO0 low closes it.

Isaac Sim must be running with the Telekinesis Isaac Sim extension and the scene of this
tutorial open.

Run:
    python cnc_door_io_isaacsim.py
"""

import time

from telekinesis.synapse.robots.manipulators import universal_robots


def main():
    """Open and close the CNC machine door by switching the robot's digital output DO0."""

    robot = universal_robots.UniversalRobotsUR10E(name="ur10e")

    try:
        # =========================== Connect Robot ==================================
        # Replace with your robot's prim path in the Stage tree.
        robot.connect(simulation_prim_path="/World/UR10e_assembly/UR10e")

        # ======================== Open and Close the Door ===========================
        robot.io.write("DO0", True)  # open the door
        print(f"DO0 = {robot.io.read('DO0')}: door opening")
        time.sleep(3)

        robot.io.write("DO0", False)  # close the door
        print(f"DO0 = {robot.io.read('DO0')}: door closing")
        time.sleep(3)
    finally:
        robot.disconnect()
        robot.shutdown()


if __name__ == "__main__":
    main()
