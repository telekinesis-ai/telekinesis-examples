"""
Test the JointTrajectoryController C++ binding without a control loop.

Verifies holding the current pose when no trajectory is set, linear
interpolation between waypoints as the internal clock advances, and holding
the final waypoint after the trajectory ends.

Usage:
    python joint_trajectory_controller.py
    python joint_trajectory_controller.py --save-rrd joint_trajectory_controller.rrd

Expected output:
    no trajectory -> holds state: [7. 7. 7. 7. 7. 7.]
    supported_command_types: ['position']
    t=0.5s (halfway): [5. 5. 5. 5. 5. 5.]
    t=1.0s (end):     [10. 10. 10. 10. 10. 10.]
    t=1.5s (after):   [10. 10. 10. 10. 10. 10.]
    OK
"""
import argparse

import numpy as np
import rerun as rr

from telekinesis.synapse import robot_state
from telekinesis.synapse.controllers import joint_trajectory_controller


def init_rerun(app_id: str, save_rrd: str | None) -> "rr.RecordingStream":
    """Start a Rerun recording, live in the viewer or saved to an .rrd file."""
    rr.init(app_id, spawn=save_rrd is None)
    recording = rr.get_global_data_recording()
    if save_rrd:
        recording.save(save_rrd)
    return recording


def main(save_rrd: str | None) -> None:
    #===================== Start Rerun ==========================================
    recording = init_rerun("telekinesis_synapse_joint_trajectory_controller", save_rrd)

    #===================== Create Controller ======================================
    controller = joint_trajectory_controller.JointTrajectoryController(hz=500)
    print("supported_command_types:", controller.supported_command_types)

    state = robot_state.RobotState()
    state.joint_positions = np.full(6, 7.0)

    # ==================== Run Skill ============================================
    # With no trajectory set, the controller holds the current joint positions.
    held = controller.compute_control_command(state, 0.01)
    commanded = [(0.0, held[0])]  # (time [s], joint 0 command), drawn in the Rerun block below
    print("no trajectory -> holds state:", held)
    assert np.allclose(held, np.full(6, 7.0))

    # Linear ramp from all-zeros to all-tens over one second.
    trajectory = [
        (np.zeros(6), 0.0),
        (np.full(6, 10.0), 1.0),
    ]
    controller.set_trajectory(trajectory)

    halfway = controller.compute_control_command(state, 0.5)
    print("t=0.5s (halfway):", halfway)
    commanded.append((0.5, halfway[0]))
    assert np.allclose(halfway, np.full(6, 5.0))

    end = controller.compute_control_command(state, 0.5)
    print("t=1.0s (end):    ", end)
    commanded.append((1.0, end[0]))
    assert np.allclose(end, np.full(6, 10.0))

    after = controller.compute_control_command(state, 0.5)
    print("t=1.5s (after):  ", after)
    assert np.allclose(after, np.full(6, 10.0))
    commanded.append((1.5, after[0]))

    print("OK")

    # ==================== Visualization (Optional) =============================
    # There is no robot here, so the commanded joint position is drawn against time. All six joints
    # receive the same command. In the 3D view x is time [s] and z is the joint position scaled by
    # 0.1 for display; the same samples are also logged as a scalar plot on a "time" timeline.
    waypoints = [(float(t), float(q[0])) for q, t in trajectory]
    rr.log("/axes", rr.LineStrips3D(
        [[[0, 0, 0], [1.7, 0, 0]], [[0, 0, 0], [0, 0, 1.2]]], colors=[200, 200, 200], radii=0.004), static=True)
    rr.log("/axes/labels", rr.Points3D(
        [[1.7, 0, 0], [0, 0, 1.2]], radii=0.01, colors=[200, 200, 200], show_labels=True,
        labels=["time [s]", "joint position (x0.1)"]), static=True)
    rr.log("/trajectory/waypoints", rr.LineStrips3D(
        [[[t, 0, 0.1 * q] for t, q in waypoints]], colors=[255, 200, 0], radii=0.008), static=True)
    rr.log("/trajectory/commands", rr.Points3D(
        [[t, 0, 0.1 * float(q)] for t, q in commanded], radii=0.03, colors=[0, 200, 255], show_labels=True,
        labels=[f"t={t:.1f} s: {float(q):.1f}" for t, q in commanded]), static=True)
    for t, q in commanded:
        rr.set_time("time", duration=t)
        rr.log("/command/joint_position", rr.Scalars(float(q)))
    recording.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Joint trajectory controller Synapse example")
    parser.add_argument("--save-rrd", type=str, default=None,
                        help="Save the Rerun recording to this .rrd file instead of opening the viewer")
    args = parser.parse_args()

    main(save_rrd=args.save_rrd)
