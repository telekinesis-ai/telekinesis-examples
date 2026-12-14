"""
Solve inverse kinematics without a seed: the solution is the one nearest the robot's current
joint positions, so a wrist is never sent a full turn round.

Supports Universal Robots (UR), Epson, virtual, and Isaac Sim.

Usage:
    python inverse_kinematics_from_current_joint_positions.py [--ip <ROBOT_IP>] [--prim_path <PRIM_PATH>]
    python inverse_kinematics_from_current_joint_positions.py --save-rrd inverse_kinematics_from_current_joint_positions.rrd
"""

import argparse

import rerun as rr
from loguru import logger

from telekinesis.synapse.robots.manipulators import universal_robots

def main(ip: str | None, prim_path: str | None, save_rrd: str | None) -> None:
    """Solve one TCP pose with the wrist at 0 and at 360 degrees, and with an explicit seed."""

    #===================== Start Rerun ==========================================
    # Live in the viewer, or saved to an .rrd file with --save-rrd
    rr.init("telekinesis_synapse_inverse_kinematics_from_current_joint_positions", spawn=save_rrd is None)
    recording = rr.get_global_data_recording()
    if save_rrd:
        recording.save(save_rrd)

    #===================== Create Robot ==========================================
    robot = universal_robots.UniversalRobotsUR10E(name='UR10e')

    # ==================== Visualization (Optional) =============================
    # Live: subscribes to the robot's state topic and redraws as it moves, so the wrist
    # turn is shown.
    robot.visualize_rerun(recording_stream=recording, live=True)

    try:
        #===================== Connect Robot ==========================================
        if ip:
            robot.connect(ip=ip)
        elif prim_path:
            robot.connect(simulation_prim_path=prim_path)

        #===================== Prepare Target ==========================================
        robot.set_joint_positions(joint_positions=[-90, -90, 90, -90, -90, 0])  # degrees
        target_pose = robot.get_cartesian_pose()

        # ==================== Run Skill ============================================
        # No q_inits: the solver starts from where the robot is, so the wrist stays near 0
        q = robot.inverse_kinematics(target_poses=[target_pose])[0]
        labels = [f"robot wrist {robot.get_joint_positions()[5]:.1f} deg: IK wrist {q[5]:.1f} deg"]

        # Turn the last wrist joint a full turn: the TCP pose is the same, and it now solves
        # near 360, so moving there does not unwind the wrist
        robot.set_joint_positions(joint_positions=[-90, -90, 90, -90, -90, 360])  # degrees
        q = robot.inverse_kinematics(target_poses=[target_pose])[0]
        labels.append(f"robot wrist {robot.get_joint_positions()[5]:.1f} deg: IK wrist {q[5]:.1f} deg")

        # q_inits overrides the robot's joint positions as the seed: here, the wrist at 0
        q = robot.inverse_kinematics(target_poses=[target_pose], q_inits=[[-90, -90, 90, -90, -90, 0]])[0]
        labels.append(f"seeded with the wrist at 0 deg: IK wrist {q[5]:.1f} deg")

        for label in labels:
            logger.success(label)

        # ==================== Visualization (Optional) =============================
        # The three results are listed beside the robot.
        label_positions = [[-0.5, 0.0, 1.1 - 0.1 * i] for i in range(len(labels))]
        rr.log("/inverse_kinematics/results", rr.Points3D(label_positions, labels=labels, radii=0.005))

        # Back home: the wrist turns back to 0
        robot.set_joint_positions(joint_positions=[-90, -90, 90, -90, -90, 0])  # degrees
    except (ConnectionError, OSError, RuntimeError, TypeError, ValueError) as e:
        logger.error(f"Error occurred: {type(e).__name__}: {e}")
    finally:
        robot.disconnect()
        robot.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inverse kinematics from current joint positions Synapse example")
    parser.add_argument("--ip", type=str, default=None,
                         help="UR robot IP address for real hardware, e.g. 192.168.1.100")
    parser.add_argument("--prim_path", type=str, default=None,
                         help='Isaac Sim articulation prim path, e.g. "/World/ur10e"')
    parser.add_argument("--save-rrd", type=str, default=None,
                         help="Save the Rerun recording to this .rrd file instead of opening the viewer")
    args = parser.parse_args()

    main(ip=args.ip, prim_path=args.prim_path, save_rrd=args.save_rrd)
