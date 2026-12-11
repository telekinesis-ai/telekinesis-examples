"""
Open and close the CNC machine door in Isaac Sim by switching the UR10e's digital output DO0.

The scene's Action Graph opens the door when DO0 goes high and closes it when DO0 goes low.
Isaac Sim must be running with the Telekinesis Isaac Sim extension and this tutorial's scene open.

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
