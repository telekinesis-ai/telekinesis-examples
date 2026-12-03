"""
Fly a virtual camera around the open Isaac Sim stage with the keyboard and record a video.

A preview window shows what the camera sees. Move the camera until you like the view, press
Enter to start recording, and press Enter again to stop. The video is saved as an MP4 in
the views folder, and the view is printed so you can reuse it in capture_isaac_views.py.

Keys (click the preview window first):
    Left / Right    orbit around the point the camera looks at
    Up / Down       tilt up or down
    + / -           move closer or further away
    W / S / A / D   move the looked-at point forward, back, left, right
    R / F           move the looked-at point up, down
    Z / X           zoom in, out (focal length)
    Enter           start recording, press again to stop
    Esc             quit

This script is a helper, not part of a tutorial. The camera is /World/views/interactive in
the stage. Isaac Sim must be running with the Telekinesis Isaac Sim extension enabled and
a scene open.

Run:
    python interactive_isaac_camera.py
"""

import pathlib
import time

import cv2
import numpy as np
import requests
from pxr import Usd, UsdGeom
from telekinesis import isaacsim_client


def main():
    """Show a live camera preview, move it with the keyboard and record on Enter."""

    # =========================== Start View =====================================
    # The camera orbits the point it looks at. Lengths in meters, angles in degrees, in
    # the world frame. The focal length is in mm for a 36 mm wide sensor.
    looks_at = np.array([-0.55, -0.20, 1.05])
    distance = 3.0
    yaw = -45.0  # around the vertical axis; 0 puts the camera on the +x side
    pitch = 20.0  # above the horizon
    focal_length = 24.0
    resolution = [1920, 1080]
    output_dir = pathlib.Path("views").resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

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
    # A USD camera looks along its -z axis with +y up.
    prim_path = "/World/views/interactive"
    camera_usd = output_dir / "view_camera.usda"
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
        joint_positions = {}
        for articulation_id in articulations:
            state = requests.get(url=f"{bridge_url}/articulations/{articulation_id}/joints_state", timeout=30)
            joint_positions[articulation_id] = state.json()["joint_positions"]

        client.stage.add_to_scene(uri=camera_usd.as_posix(), prim_path=prim_path)
        client.simulation.play()
        # Bind the robots again and wait until physics is ready, or they cannot be driven yet.
        for articulation_id, articulation_prim_path in articulations.items():
            client.articulation.create(prim_path=articulation_prim_path)
            for _ in range(150):
                ready = requests.get(url=f"{bridge_url}/articulations/{articulation_id}/handles_initialized", timeout=30)
                if ready.ok and "true" in ready.text.lower():
                    break
                time.sleep(0.2)

        for articulation_id, positions in joint_positions.items():
            requests.post(
                url=f"{bridge_url}/articulations/{articulation_id}/move_j",
                json={"joint_positions": positions},
                timeout=120,
            ).raise_for_status()

    camera = client.camera.create(prim_path=prim_path, resolution=resolution)
    # The bridge reports lengths in stage units, not mm. The aperture it reports is the
    # 36 mm sensor width, so focal lengths are scaled by the same factor.
    stage_units_per_mm = camera["horizontal_aperture"] / 36.0

    # =========================== Preview Loop ===================================
    window = "Isaac Sim camera - arrows orbit, Enter records, Esc quits"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, 960, 540)

    writer = None
    video_path = None
    frame_seconds = 0.2  # running average of the time per frame, sets the video frame rate
    view_changed = True
    while True:
        frame_start = time.monotonic()

        # ---- Place the camera, only when the view changed ----
        if view_changed:
            direction = np.array(
                [
                    np.cos(np.radians(pitch)) * np.cos(np.radians(yaw)),
                    np.cos(np.radians(pitch)) * np.sin(np.radians(yaw)),
                    np.sin(np.radians(pitch)),
                ]
            )
            position = looks_at + distance * direction
            forward = -direction
            right = np.cross(forward, [0.0, 0.0, 1.0])
            right = right / np.linalg.norm(right)
            up = np.cross(right, forward)
            rotation_vector = cv2.Rodrigues(np.column_stack([right, up, -forward]))[0].ravel()
            requests.put(
                url=f"{bridge_url}/prims/poses",
                json={"prim_path": prim_path, "input_pose": {"pose": [*position.tolist(), *rotation_vector.tolist()]}},
                timeout=30,
            ).raise_for_status()
            requests.put(
                url=f"{bridge_url}/cameras/{camera['camera_id']}/focal_length",
                json={"value": focal_length * stage_units_per_mm},
                timeout=30,
            ).raise_for_status()
            view_changed = False

        # ---- Capture, record and show ----
        frame = client.camera.capture(camera_id=camera["camera_id"], data_types=["rgb"])
        image = cv2.cvtColor(np.asarray(frame["rgb"])[..., :3], cv2.COLOR_RGB2BGR)
        if writer is not None:
            writer.write(image)

        preview = cv2.resize(image, (960, 540))
        status = "REC  Enter stops" if writer is not None else "Enter records"
        color = (0, 0, 255) if writer is not None else (255, 255, 255)
        cv2.putText(preview, status, (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)
        cv2.imshow(window, preview)

        # ---- Keys ----
        key = cv2.waitKeyEx(1)
        if key == 27:  # Esc
            break
        if key == 13:  # Enter
            if writer is None:
                video_path = output_dir / f"recording_{time.strftime('%Y%m%d_%H%M%S')}.mp4"
                writer = cv2.VideoWriter(
                    str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 1.0 / frame_seconds, tuple(resolution)
                )
                print(f"Recording {video_path} at {1.0 / frame_seconds:.1f} frames per second")
                print(
                    f"View: position {np.round(position, 3).tolist()}, looks at {np.round(looks_at, 3).tolist()}, "
                    f"focal length {focal_length:.0f} mm"
                )
            else:
                writer.release()
                writer = None
                print(f"Saved {video_path}")

        # Directions on the ground, as seen from the camera.
        ahead = np.array([-np.cos(np.radians(yaw)), -np.sin(np.radians(yaw)), 0.0])
        sideways = np.array([-ahead[1], ahead[0], 0.0])
        previous = (looks_at.copy(), distance, yaw, pitch, focal_length)
        if key == 2424832:  # Left
            yaw -= 5.0
        if key == 2555904:  # Right
            yaw += 5.0
        if key == 2490368:  # Up
            pitch = min(pitch + 5.0, 85.0)
        if key == 2621440:  # Down
            pitch = max(pitch - 5.0, -85.0)
        if key in (ord("+"), ord("=")):
            distance = max(distance * 0.9, 0.1)
        if key in (ord("-"), ord("_")):
            distance = distance / 0.9
        if key in (ord("w"), ord("W")):
            looks_at = looks_at + 0.05 * ahead
        if key in (ord("s"), ord("S")):
            looks_at = looks_at - 0.05 * ahead
        if key in (ord("a"), ord("A")):
            looks_at = looks_at + 0.05 * sideways
        if key in (ord("d"), ord("D")):
            looks_at = looks_at - 0.05 * sideways
        if key in (ord("r"), ord("R")):
            looks_at = looks_at + np.array([0.0, 0.0, 0.05])
        if key in (ord("f"), ord("F")):
            looks_at = looks_at - np.array([0.0, 0.0, 0.05])
        if key in (ord("z"), ord("Z")):
            focal_length = min(focal_length * 1.1, 200.0)
        if key in (ord("x"), ord("X")):
            focal_length = max(focal_length / 1.1, 8.0)
        view_changed = (
            not np.array_equal(previous[0], looks_at) or previous[1:] != (distance, yaw, pitch, focal_length)
        )

        frame_seconds = 0.9 * frame_seconds + 0.1 * (time.monotonic() - frame_start)

    # =========================== Clean Up =======================================
    if writer is not None:
        writer.release()
        print(f"Saved {video_path}")
    client.camera.delete_(camera_id=camera["camera_id"])
    cv2.destroyAllWindows()
    print(
        f"Last view: position {np.round(position, 3).tolist()}, looks at {np.round(looks_at, 3).tolist()}, "
        f"focal length {focal_length:.0f} mm"
    )


if __name__ == "__main__":
    main()
