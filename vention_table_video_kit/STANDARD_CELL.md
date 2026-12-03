# Standard Vention Table Cell

Where the floor, the table and the robot stand in the Telekinesis tutorial scenes, so that the standard camera view frames them the same way in every video. Build your scene on this layout, or check an existing scene against it.

## Conventions

- Lengths are in meters. Angles are in degrees.
- A pose is `[x, y, z, rx, ry, rz]`: a position and Euler XYZ angles, as used by `telekinesis.tf` with `rot_type="deg"`.
- The stage is Z up, 1 unit = 1 m.

## Assets

| What | Source |
|---|---|
| Floor | Isaac Sim Flat Grid: `https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.0/Isaac/Environments/Grid/default_environment.usd`, the same asset as **Create ▸ Environments ▸ Flat Grid** |
| Table | `https://assets.telekinesis.ai/usd/props/tables/vention_table.usd` |
| Robot | Universal Robots UR10e. Synapse adds it when you call `robot.connect(simulation_prim_path="/World/vention_table/robot_mount/ur10e")`. |

Download the table with `datatypes.Mesh3D.from_url(url=..., use_cache=False)`. The USD file lands in `telekinesis.datatypes.constants.MESH_CACHE_DIR`.

## Placement

| Frame | Parent | Pose in parent | Note |
|---|---|---|---|
| Floor | world | `[0, 0, 0, 0, 0, 0]` | Ground plane at z = 0. |
| Table | world | `[0, 0, 0.493, 0, 0, 0]` | Not turned. Lifted so its feet stand on the floor: 0.493 is minus the lowest z of the table mesh. |
| Robot base | table | `[-0.2407, -0.2501, 0.3903, 0, 0, 0]` | The table's own `robot_mount` prim. In the world: `[-0.2407, -0.2501, 0.8833]`. |

- The tabletop is at z = 0.367 in the table frame, z = 0.860 in the world.
- The table spans about x = -1.06 to 0.08 and y = -0.58 to 0.57 in the world.
- The robot at joint zero reaches towards -x of its base, over the table.

## Prim Paths

| Prim | Path |
|---|---|
| Floor | `/World/flat_grid` |
| Table | `/World/vention_table` |
| Robot | `/World/vention_table/robot_mount/ur10e` |
| Robot flange | `/World/vention_table/robot_mount/ur10e/wrist_3_link` |

Put the robot below `robot_mount`, as above, so it moves with the table if the table is ever moved.

## Reference Scenes

These ready-made scenes follow this layout. Open one to see the standard cell, or start a new scene from it:

- `https://assets.telekinesis.ai/usd/environments/tutorials/eye_in_hand_calibration_scene.zip`
- `https://assets.telekinesis.ai/usd/environments/tutorials/eye_to_hand_calibration_scene_2.zip`
- `https://assets.telekinesis.ai/usd/environments/tutorials/vision_based_pick_and_place_scene.zip`

Download one with `datatypes.USD.from_url(url=..., use_cache=False)` and open its `path` in Isaac Sim through the bridge.

## The Standard View

| Setting | Value |
|---|---|
| Camera pose in the world, USD camera frame | `[-1.896, 1.337, 1.571, 80.0, 0.0, -135.0]` |
| Looks towards | about `[-0.50, -0.06, 1.22]`, 10 degrees down, from the far end of the table |
| Focal length | 24 mm on a 36 mm wide sensor, about 74 degrees horizontal field of view |
| Resolution | 1920 x 1080 |
| Prim | `/World/views/recording`, added by `record_isaac_view.py` |

The view frames the whole table, the robot and about 0.8 m of space above the tabletop. Equipment that stands well off the table or high above it may be at the edge of the frame. The overhead camera gantry of the eye-to-hand scene, 1.8 m above the floor, is still in frame.
