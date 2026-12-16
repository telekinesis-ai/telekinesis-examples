"""
Run the conveyors in Isaac Sim by switching the UR10e's digital output DO0 on, and switch it off
once a box at the light beam sets its digital input DI0.

The scene's Action Graph sets DI0 while a box breaks the light beam, and runs the conveyors while
DO0 is high. Isaac Sim must be running with the Telekinesis Isaac Sim extension and this
tutorial's scene open.

Run:
    python conveyor_io_isaacsim.py
"""

import time

from telekinesis.synapse.robots.manipulators import universal_robots


def main():
    """Run the conveyors with DO0 until a box breaks the light beam and sets DI0, then stop them."""

    robot = universal_robots.UniversalRobotsUR10E(name="ur10e")

    # Control-box IOs the cell is wired to.
    box_at_light_beam = "DI0"  # high while a box breaks the light beam
    conveyors_run = "DO0"  # the conveyors run while it is high
    robot_connected = False

    try:
        # =========================== Connect Robot ==================================
        # Replace with your robot's prim path in the Stage tree.
        robot.connect(simulation_prim_path="/World/UR10e_assembly/UR10e")
        robot_connected = True

        # ========================== Run the Conveyors ===============================
        robot.io.write(conveyors_run, True)
        print(f"{conveyors_run} = {robot.io.read(conveyors_run)}: conveyors running")

        # Wait for the next box to stand at the light beam.
        while not robot.io.read(box_at_light_beam):
            time.sleep(0.05)
        print(f"{box_at_light_beam} = {robot.io.read(box_at_light_beam)}: box at the light beam")

        # ========================== Stop the Conveyors ==============================
        robot.io.write(conveyors_run, False)
        print(f"{conveyors_run} = {robot.io.read(conveyors_run)}: conveyors stopped")
    finally:
        # Leave the conveyors stopped, whether the run finished or failed.
        if robot_connected:
            robot.io.write(conveyors_run, False)
        robot.disconnect()
        robot.shutdown()


if __name__ == "__main__":
    main()
