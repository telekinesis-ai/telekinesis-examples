"""
Switches a digital output of the robot controller high and low, reading it
back each time, then reads a digital input.

Supports Universal Robots (UR) and Isaac Sim.

Usage:
    python read_and_write_io.py --ip <ROBOT_IP>
    python read_and_write_io.py --prim_path <PRIM_PATH>
"""

import argparse
import time

from loguru import logger

from telekinesis.synapse.robots.manipulators import universal_robots


def main(ip: str | None, prim_path: str | None) -> None:
    """Switch DO0 high, then low, reading it back each time, and read DI0."""

    #===================== Create Robot ==========================================
    robot = universal_robots.UniversalRobotsUR10E(name='UR10e')

    try:
        #===================== Connect Robot ==========================================
        # IO belongs to a controller, so it needs a real robot or one in Isaac Sim.
        if ip:
            robot.connect(ip=ip)
        else:
            robot.connect(simulation_prim_path=prim_path)

        # ==================== Run Skill ============================================
        # On real hardware, check what is wired to DO0 first: it goes high for
        # one second. It ends low: an output keeps its last level after disconnect().
        for value in (True, False):
            robot.io.write("DO0", value)
            # Hold the level so the change shows on the pendant's I/O tab
            # before it is read back.
            time.sleep(1.0)
            logger.success(f"DO0 after writing {value}: {robot.io.read('DO0')}")

        # Inputs are driven by the wiring, or by the stage in Isaac Sim,
        # so they can only be read.
        logger.success(f"DI0: {robot.io.read('DI0')}")
    except (ConnectionError, OSError, RuntimeError) as e:
        logger.error(f"Error occurred: {e}")
    finally:
        robot.disconnect()
        robot.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Read and write IO Synapse example")
    connection = parser.add_mutually_exclusive_group(required=True)
    connection.add_argument("--ip", type=str, default=None,
                            help="UR robot IP address for real hardware, e.g. 192.168.1.100")
    connection.add_argument("--prim_path", type=str, default=None,
                            help='Isaac Sim articulation prim path, e.g. "/World/ur10e"')
    args = parser.parse_args()

    main(ip=args.ip, prim_path=args.prim_path)
