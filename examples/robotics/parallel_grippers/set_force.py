"""
Demonstrates setting the default grip force of a parallel gripper.

Supports OnRobot and Robotiq grippers, offline, and Isaac Sim.

Usage:
    python set_force.py [--ip <GRIPPER_IP>] [--prim_path <PRIM_PATH>]

Note:
    The force belongs to the gripper, not to one connection: a force set before
    connect() is the one the device uses after it, and it is kept across a disconnect
    and reconnect.

    In Isaac Sim, a force in Newtons is scaled by the model's rated maximum to the
    asset's actuator effort limit; it is not a calibrated fingertip force.

    Without --ip or --prim_path the gripper runs offline: the force is stored, but the
    mock gripper in memory moves the fingers the same at any force.

    Experimental gripper support for Isaac Sim: OnRobot RG2, RG6; Robotiq 2F140, HandE,
    2F85 (USD-based simulation only); Schunk EGU50, EGU60, PZV64. Schunk EGP and PZN+ are not
    currently working.
"""

import argparse
from loguru import logger

from telekinesis.synapse.tools.parallel_grippers import onrobot


def main(ip: str | None,
         protocol: str,
         prim_path: str | None) -> None:
    """Sets the default grip force of an OnRobot gripper to 50 N."""

    #===================== Create Gripper ======================================
    gripper = onrobot.OnRobotRG6()

    try:
        #===================== Connect Gripper =================================
        if ip:
            gripper.connect(ip=ip, protocol=protocol)
        elif prim_path:
            gripper.connect(simulation_prim_path=prim_path)

        # ==================== Run Skill ====================================
        actual = gripper.set_force(force=50.0)
        logger.success(f"Default force set; effective: {actual}")
    except (ConnectionError, OSError) as e:
        logger.error(f"Error occurred: {e}")
    finally:
        gripper.disconnect()
        gripper.shutdown()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="OnRobot gripper set force")
    p.add_argument("--protocol",
                   choices=["MODBUS_TCP"],
                   default="MODBUS_TCP")
    p.add_argument("--ip", default=None, help="IP for OnRobot Gripper")
    p.add_argument("--prim_path", type=str, default=None,
                   help='Isaac Sim gripper prim path, e.g. "/World/onrobot_rg6"')
    args = p.parse_args()

    main(ip=args.ip,
         protocol=args.protocol,
         prim_path=args.prim_path)
