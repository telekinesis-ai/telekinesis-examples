"""
Place virtual cameras in the open Isaac Sim stage and save one picture per view.

Use it to find good camera angles for a recording: edit the views below, run the script,
look at the pictures in the views folder, and repeat. The cameras stay in the stage under
/World/views, so you can also select one in the viewport and record through it.

This script is a helper, not part of a tutorial. It does not change the scene's robot,
camera or board, and it puts the robot back at the joint positions it had.

Isaac Sim must be running with the Telekinesis Isaac Sim extension enabled and a scene open.

Run:
    python capture_isaac_views.py
"""

import pathlib
import time

import cv2
import numpy as np
import requests
from pxr import Usd, UsdGeom
from telekinesis import isaacsim_client


def main():
    """Add or move the view cameras in the open stage and save a picture from each."""

    # =========================== Views ==========================================
    # Edit these to tune the angles. Each view is: name, camera position, the point it
    # looks at, and the focal length. Positions are [x, y, z] in meters in the world
    # frame. The focal length is in mm for a 36 mm wide sensor: 18 is wide, 50 is close.
    views = [("standard_view", [-1.896, 1.337, 1.571], [-0.503, -0.056, 1.224], 24.0)]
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

    # =========================== Add Missing Cameras ============================
    # One small USD file holds a camera. It is referenced into the stage once per view.
    # A USD camera looks along its -z axis with +y up.
    camera_usd = output_dir / "view_camera.usda"
    if not camera_usd.exists():
        stage = Usd.Stage.CreateNew(str(camera_usd))
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        camera = UsdGeom.Camera.Define(stage, "/view")
        stage.SetDefaultPrim(camera.GetPrim())
        camera.CreateHorizontalApertureAttr(36.0)
        camera.CreateVerticalApertureAttr(36.0 * resolution[1] / resolution[0])
        camera.CreateFocalLengthAttr(24.0)
        stage.GetRootLayer().Save()

    missing = []
    for name, _, _, _ in views:
        response = requests.get(
            url=f"{bridge_url}/prims/poses",
            params={"prim_path": f"/World/views/{name}", "coordinate_system": "world"},
            timeout=30,
        )
        if response.status_code == 404:
            missing.append(name)

    if missing:
        # Adding a prim stops the timeline, which sends the robots back to their start
        # pose. Remember the joint positions and drive the robots back afterwards.
        articulations = requests.get(url=f"{bridge_url}/articulations", timeout=30).json()
        joint_positions = {}
        for articulation_id in articulations:
            state = requests.get(url=f"{bridge_url}/articulations/{articulation_id}/joints_state", timeout=30)
            joint_positions[articulation_id] = state.json()["joint_positions"]

        for name in missing:
            client.stage.add_to_scene(uri=camera_usd.as_posix(), prim_path=f"/World/views/{name}")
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
        time.sleep(1.0)

    # =========================== Place Cameras and Capture ======================
    for name, position, looks_at, focal_length in views:
        # Camera axes in the world frame: -z towards the target, +y up, +x to the right.
        forward = np.subtract(looks_at, position)
        forward = forward / np.linalg.norm(forward)
        # A view straight down or up has no "up" from world z, so use world x there.
        world_up = [0.0, 0.0, 1.0] if abs(forward[2]) < 0.99 else [1.0, 0.0, 0.0]
        right = np.cross(forward, world_up)
        right = right / np.linalg.norm(right)
        up = np.cross(right, forward)
        rotation_vector = cv2.Rodrigues(np.column_stack([right, up, -forward]))[0].ravel()

        requests.put(
            url=f"{bridge_url}/prims/poses",
            json={
                "prim_path": f"/World/views/{name}",
                "input_pose": {"pose": [*position, *rotation_vector.tolist()]},
            },
            timeout=30,
        ).raise_for_status()

        camera = client.camera.create(prim_path=f"/World/views/{name}", resolution=resolution)
        # The bridge reports lengths in stage units, not mm. The aperture it reports is the
        # 36 mm sensor width, so scale the focal length by the same factor.
        stage_units_per_mm = camera["horizontal_aperture"] / 36.0
        requests.put(
            url=f"{bridge_url}/cameras/{camera['camera_id']}/focal_length",
            json={"value": focal_length * stage_units_per_mm},
            timeout=30,
        ).raise_for_status()

        # The first frames after a change can still show the old view, so take the third.
        for _ in range(3):
            frame = client.camera.capture(camera_id=camera["camera_id"], data_types=["rgb"])
        client.camera.delete_(camera_id=camera["camera_id"])

        image_path = output_dir / f"{name}.png"
        cv2.imwrite(str(image_path), cv2.cvtColor(np.asarray(frame["rgb"])[..., :3], cv2.COLOR_RGB2BGR))
        print(f"{name}: /World/views/{name} -> {image_path}")


if __name__ == "__main__":
    main()
