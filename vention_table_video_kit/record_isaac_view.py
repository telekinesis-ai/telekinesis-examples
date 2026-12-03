"""
Record a video of the open Isaac Sim stage from one fixed camera view.

The camera is placed at the view below, and frames are written to an MP4 until a file named
stop_recording appears in the folder the script runs from. Use it to film any script:
start this script, run your script in another terminal, then create stop_recording.

This script is a helper, not part of a tutorial. The camera is /World/views/recording in the
stage. Isaac Sim must be running with the Telekinesis Isaac Sim extension enabled and a scene
open.

Run:
    python record_isaac_view.py my_video.mp4
"""

import pathlib
import sys
import time

import cv2
import numpy as np
import requests
from pxr import Usd, UsdGeom
from telekinesis import isaacsim_client
from telekinesis.tf import tfutils


def bind_robots(client, bridge_url, articulations):
    """Press Play, bind every robot to physics and wait until each can be read and driven."""
    client.simulation.play()
    for articulation_id, articulation_prim_path in articulations.items():
        client.articulation.create(prim_path=articulation_prim_path)
        for _ in range(150):
            ready = requests.get(url=f"{bridge_url}/articulations/{articulation_id}/handles_initialized", timeout=30)
            if ready.ok and "true" in ready.text.lower():
                break
            time.sleep(0.2)


def main():
    """Place the camera at the view, then record until stop_recording appears."""

    # =========================== View ===========================================
    # Camera pose in the world frame as [x, y, z, rx, ry, rz], in meters and Euler XYZ
    # degrees. A USD camera looks along its -z axis with +y up. This is the standard view
    # of the Vention table cell (see STANDARD_CELL.md): from the far end of the table,
    # 10 degrees down. The focal length is in mm for
    # a 36 mm wide sensor.
    world_T_camera = [-1.896, 1.337, 1.571, 80.0, 0.0, -135.0]
    focal_length = 24.0
    resolution = [1920, 1080]
    video_path = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "recording.mp4").resolve()
    video_path.parent.mkdir(parents=True, exist_ok=True)
    stop_file = pathlib.Path("stop_recording")
    stop_file.unlink(missing_ok=True)

    # =========================== Connect to Isaac Sim ===========================
    bridge_url = "http://127.0.0.1:8766"
    client = isaacsim_client.IsaacSimClient(
        api_key="",
        base_url=bridge_url,
        websocket_base_url="ws://127.0.0.1:8766",
        timeout_ms=120000.0,
        max_retries=0,
    )

    # =========================== Add the Camera =================================
    prim_path = "/World/views/recording"
    camera_usd = video_path.parent / "view_camera.usda"
    if not camera_usd.exists():
        stage = Usd.Stage.CreateNew(str(camera_usd))
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        usd_camera = UsdGeom.Camera.Define(stage, "/view")
        stage.SetDefaultPrim(usd_camera.GetPrim())
        usd_camera.CreateHorizontalApertureAttr(36.0)
        usd_camera.CreateVerticalApertureAttr(36.0 * resolution[1] / resolution[0])
        usd_camera.CreateFocalLengthAttr(24.0)
        stage.GetRootLayer().Save()

    response = requests.get(
        url=f"{bridge_url}/prims/poses",
        params={"prim_path": prim_path, "coordinate_system": "world"},
        timeout=30,
    )
    if response.status_code == 404:
        # Adding a prim stops the timeline, which sends the robots back to their start
        # pose. Remember the joint positions and drive the robots back afterwards.
        articulations = requests.get(url=f"{bridge_url}/articulations", timeout=30).json()
        # A scene opened by hand has its robots registered but not yet bound to physics, so
        # bind them first; otherwise their joint positions cannot be read.
        bind_robots(client, bridge_url, articulations)
        joint_positions = {}
        for articulation_id in articulations:
            state = requests.get(url=f"{bridge_url}/articulations/{articulation_id}/joints_state", timeout=30)
            if not state.ok or "joint_positions" not in state.json():
                print(f"Cannot read the joints of {articulation_id}, so it is not moved back: {state.text}", flush=True)
                continue
            joint_positions[articulation_id] = state.json()["joint_positions"]

        client.stage.add_to_scene(uri=camera_usd.as_posix(), prim_path=prim_path)
        # Bind the robots again and wait until physics is ready, or they cannot be driven yet.
        bind_robots(client, bridge_url, articulations)

        for articulation_id, positions in joint_positions.items():
            requests.post(
                url=f"{bridge_url}/articulations/{articulation_id}/move_j",
                json={"joint_positions": positions},
                timeout=120,
            ).raise_for_status()

    # The bridge takes the rotation as a rotation vector.
    matrix = tfutils.pose_to_transformation_matrix(world_T_camera, rot_type="deg")
    rotation_vector = cv2.Rodrigues(matrix[:3, :3])[0].ravel()
    requests.put(
        url=f"{bridge_url}/prims/poses",
        json={"prim_path": prim_path, "input_pose": {"pose": [*world_T_camera[:3], *rotation_vector.tolist()]}},
        timeout=30,
    ).raise_for_status()

    camera = client.camera.create(prim_path=prim_path, resolution=resolution)
    # The bridge reports lengths in stage units, not mm. The aperture it reports is the
    # 36 mm sensor width, so the focal length is scaled by the same factor.
    requests.put(
        url=f"{bridge_url}/cameras/{camera['camera_id']}/focal_length",
        json={"value": focal_length * camera["horizontal_aperture"] / 36.0},
        timeout=30,
    ).raise_for_status()

    # =========================== Record =========================================
    # Time ten frames first, so the video plays back at real speed.
    start = time.monotonic()
    for _ in range(10):
        client.camera.capture(camera_id=camera["camera_id"], data_types=["rgb"])
    frames_per_second = 10.0 / (time.monotonic() - start)

    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), frames_per_second, tuple(resolution))
    print(f"Recording {video_path} at {frames_per_second:.1f} frames per second", flush=True)
    frame_count = 0
    while not stop_file.exists():
        frame = client.camera.capture(camera_id=camera["camera_id"], data_types=["rgb"])
        writer.write(cv2.cvtColor(np.asarray(frame["rgb"])[..., :3], cv2.COLOR_RGB2BGR))
        frame_count += 1

    writer.release()
    stop_file.unlink(missing_ok=True)
    client.camera.delete_(camera_id=camera["camera_id"])
    print(f"Saved {video_path}: {frame_count} frames", flush=True)


if __name__ == "__main__":
    main()
