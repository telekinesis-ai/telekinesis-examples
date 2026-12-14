"""
Run and stop the conveyor in Isaac Sim by switching the UR10e's digital output DO0.

The scene's Action Graph runs the conveyor when DO0 goes high and stops it when DO0 goes low.
Isaac Sim must be running with the Telekinesis Isaac Sim extension and this tutorial's scene open.

Run:
    python conveyor_io_isaacsim.py
"""

import time

from telekinesis.synapse.robots.manipulators import universal_robots


def main():
    """Run and stop the conveyor by switching the robot's digital output DO0."""

    robot = universal_robots.UniversalRobotsUR10E(name="ur10e")

    try:
        # =========================== Connect Robot ==================================
        # Replace with your robot's prim path in the Stage tree.
        robot.connect(simulation_prim_path="/World/UR10e_assembly/UR10e")

        # ======================== Run and Stop the Conveyor =========================
        robot.io.write("DO0", True)  # run the conveyor
        print(f"DO0 = {robot.io.read('DO0')}: conveyor running")
        time.sleep(3)

        robot.io.write("DO0", False)  # stop the conveyor
        print(f"DO0 = {robot.io.read('DO0')}: conveyor stopped")
        time.sleep(3)
    finally:
        robot.disconnect()
        robot.shutdown()


if __name__ == "__main__":
    main()
