# Vention Table Video Kit

Instructions for a coding agent (or a person) to film any Isaac Sim scene built on the Telekinesis Vention table cell, from the same camera view the Telekinesis tutorial videos use. If the table stands where `STANDARD_CELL.md` says, every video comes out framed the same way, whatever the robot does.

Hand this folder to your agent and say: "Follow README.md to record a video of <your script> running in Isaac Sim."

## What Is in This Kit

| File | What it does |
|---|---|
| `README.md` | These instructions. |
| `STANDARD_CELL.md` | Where the floor, table and robot must stand for the standard view to frame them, and the view itself. |
| `record_isaac_view.py` | Places a camera at the standard view and records an MP4 until a file named `stop_recording` appears. |
| `interactive_isaac_camera.py` | Optional. Fly a camera with the keyboard to find a different view. |
| `capture_isaac_views.py` | Optional. Save a still picture from a list of views, to check framing before recording. |

## Requirements

- **OS:** Windows 11 or Ubuntu (x86_64).
- **Isaac Sim:** 6.0, running, with the Telekinesis Isaac Sim extension enabled. Check: `curl http://127.0.0.1:8766/status` prints `{"status":"OK"}`.
- **GPU:** An NVIDIA GPU for Isaac Sim.
- **Python environment:** the Telekinesis SDK environment (Python 3.11 or 3.12) with `telekinesis-isaacsim-client`, `telekinesis-tf`, `usd-core`, `opencv-python`, `numpy` and `requests`.
- **ffmpeg** on the PATH, for the last step.
- **A scene laid out as in `STANDARD_CELL.md`,** open in Isaac Sim.

## Steps

Run every command from this folder, in the SDK environment, with Isaac Sim open.

### 1. Check the scene

Open your scene in Isaac Sim and check that the table and robot stand as in `STANDARD_CELL.md`. To see the framing before you record, save a still from the standard view:

```bash
python capture_isaac_views.py
```

Edit the `views` list at the top of its `main()` to hold only the standard view:

```python
views = [("standard_view", [-1.896, 1.337, 1.571], [-0.503, -0.056, 1.224], 24.0)]
```

The picture is saved to `views/standard_view.png`.

### 2. Start the recording

Start the recorder in the background and wait until it prints `Recording ... at N frames per second`:

```bash
python record_isaac_view.py videos/my_video_raw.mp4
```

Start the recording before the robot starts to move. Adding the recording camera stops the Isaac Sim timeline for a moment; the recorder drives the robots back to where they were, but a robot in the middle of a motion would be interrupted.

### 3. Run your script

In another terminal, run whatever should be filmed, for example a tutorial script.

### 4. Stop the recording

Create an empty file named `stop_recording` in this folder. The recorder prints `Saved ...` and exits.

### 5. Convert for the web

The recorder writes MPEG-4 Part 2 video, which most browsers do not play. Convert it to H.264 with the settings the Telekinesis docs use:

```bash
ffmpeg -i videos/my_video_raw.mp4 -c:v libx264 -crf 28 -preset slow -pix_fmt yuv420p -vf "scale='min(1920,iw)':-2" -movflags +faststart -an videos/my_video.mp4
```

If you have the documentation repository, `python scripts/optimize_videos.py <folder>` does the same.

## The Standard View

`record_isaac_view.py` uses this camera, set at the top of its `main()`:

- **Pose in the world:** `[-1.896, 1.337, 1.571, 80.0, 0.0, -135.0]` as `[x, y, z, rx, ry, rz]` in meters and Euler XYZ degrees, in the USD camera frame (looks along -z, +y up).
- **Looks towards:** about `[-0.50, -0.06, 1.22]`, 10 degrees down, from the far end of the table, so the whole table, the robot and the space above the table are in frame.
- **Lens:** 24 mm focal length on a 36 mm wide sensor, about 74 degrees horizontal field of view.
- **Resolution:** 1920 x 1080.

Keep these values unchanged to match the existing videos. To film from somewhere else, find a view with `interactive_isaac_camera.py`: it prints the position, the looked-at point and the focal length when you press Enter or Esc. Then change `world_T_camera` and `focal_length` in `record_isaac_view.py`.

## Things That Go Wrong

- **`curl` to port 8766 gets no answer:** the bridge is down. Switch the `telekinesis.isaacsim.bridge` extension off and on in **Window ▸ Extensions**, or restart Isaac Sim.
- **The table is not in frame, or is cut off:** the table is not where `STANDARD_CELL.md` says. Move it, rather than changing the view, so the video matches the others.
- **`KeyError: 'joint_positions'` when the recording starts:** the robots were not bound to physics yet, which happens when you open the scene by hand with **File ▸ Open**. The recorder now presses Play and binds them itself; use the `record_isaac_view.py` from the latest kit. If a robot still cannot be read, the recorder prints a message and records anyway, but that robot may jump back to its start pose when recording starts.
- **The robot jumps back to its start pose when recording starts:** the recorder adds its camera, which stops the timeline. Start the recording before the robot moves.
- **The video plays too fast:** the frame rate is measured before the robot starts and drops once your script also loads the simulation, so playback runs faster than real time, about 1.5 to 2 times in the calibration videos. To film at real speed, close other programs that read from the bridge, or record at a lower resolution by changing `resolution` in `record_isaac_view.py`.
- **The video shows another camera's view, or a black frame:** two recordings ran at once. Record one video at a time.
