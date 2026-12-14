"""
Demonstrates opening a parallel gripper, and shows the gripper in Rerun.

Supports OnRobot and Robotiq grippers, offline, and Isaac Sim.

Usage:
    python open.py [--ip <GRIPPER_IP>] [--prim_path <PRIM_PATH>] [--save-rrd open.rrd]

Note:
    Without --ip or --prim_path the gripper runs offline: a mock gripper in memory moves
    the fingers at the model's datasheet speed, and Rerun shows them. The mock starts
    fully open, so the example closes the gripper first, in every mode, so that open()
    has something to show. On real hardware, keep the fingers clear.

    Experimental gripper support for Isaac Sim: OnRobot RG2, RG6; Robotiq 2F140, HandE,
    2F85 (USD-based simulation only); Schunk EGU50, EGU60, PZV64. Schunk EGP and PZN+ are not
    currently working.
"""

import argparse

import rerun as rr
from loguru import logger

from telekinesis.synapse.tools.parallel_grippers import onrobot


def init_rerun(app_id: str, save_rrd: str | None) -> "rr.RecordingStream":
    """Start a Rerun recording, live in the viewer or saved to an .rrd file."""
    rr.init(app_id, spawn=save_rrd is None)
    recording = rr.get_global_data_recording()
    if save_rrd:
        recording.save(save_rrd)
    return recording


def main(ip: str | None,
         protocol: str,
         prim_path: str | None,
         save_rrd: str | None) -> None:
    """Opens an OnRobot gripper fully at 50 N force."""

    #===================== Start Rerun ==========================================
    recording = init_rerun("telekinesis_synapse_gripper_open", save_rrd)

    #===================== Create Gripper ======================================
    gripper = onrobot.OnRobotRG6()

    try:
        #===================== Connect Gripper =================================
        if ip:
            gripper.connect(ip=ip, protocol=protocol)
        elif prim_path:
            gripper.connect(simulation_prim_path=prim_path)

        # Start closed, so the open below moves the fingers.
        gripper.close(force=50.0)

        # ==================== Visualization (Optional) =========================
        # Scrub the "step" timeline in the viewer to compare before and after.
        rr.set_time("step", sequence=0)
        gripper.visualize_rerun(recording_stream=recording)

        # ==================== Run Skill ====================================
        status = gripper.open(force=50.0,
                              asynchronous=False)
        logger.success(f"open() status: {status}, "
                       f"position: {gripper.get_current_position():.2f}")

        # ==================== Visualization (Optional) =========================
        rr.set_time("step", sequence=1)
        gripper.visualize_rerun(recording_stream=recording)
    except (ConnectionError, OSError) as e:
        logger.error(f"Error occurred: {e}")
    finally:
        gripper.disconnect()
        gripper.shutdown()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="OnRobot gripper open")
    p.add_argument("--protocol",
                   choices=["MODBUS_TCP"],
                   default="MODBUS_TCP")
    p.add_argument("--ip", default=None, help="IP for OnRobot Gripper")
    p.add_argument("--prim_path", type=str, default=None,
                   help='Isaac Sim gripper prim path, e.g. "/World/onrobot_rg6"')
    p.add_argument("--save-rrd", type=str, default=None,
                   help="Save the Rerun recording to this .rrd file instead of opening the viewer")
    args = p.parse_args()

    main(ip=args.ip,
         protocol=args.protocol,
         prim_path=args.prim_path,
         save_rrd=args.save_rrd)
