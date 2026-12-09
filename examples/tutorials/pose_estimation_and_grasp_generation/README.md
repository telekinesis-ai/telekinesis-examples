# Pose estimation and grasp generation pipelines

There is one example per pipeline (nine in all). The four CAD examples call
the same skill, `estimate_grasp_pose_using_cad_model`, with a different
`pose_estimator` and `grasp_generator`.

Each pipeline below is a single Vitreous skill. Your code sends one request;
the server runs every step (calling Cornea, Retina and Pupil skills itself)
and returns the pose. Inputs and outputs are Telekinesis datatypes.

| Example | Pipeline (server side) | Output | Typical applications |
|---|---|---|---|
| `estimate_grasp_pose_using_sam3_and_graspgenx.py` | SAM3 → masked point cloud → GraspGenX, over the top 3 detections | the single best collision-free grasp and its score | bin picking without CAD, mixed-SKU bins, kitting |
| `estimate_grasp_pose_using_foundation_pose_and_antipodal_sampler.py` | your mask → FoundationPose → antipodal sampler | best grasp, object pose, CAD fit | bin picking of known parts, any parallel gripper |
| `estimate_grasp_pose_using_foundation_pose_and_hardcoded_grasps.py` | your mask → FoundationPose → taught grasps | best grasp, object pose, CAD fit | machine tending, assembly feeding with taught grasps |
| `estimate_grasp_pose_using_icp_and_antipodal_sampler.py` | your mask → point-to-plane ICP → antipodal sampler | best grasp, object pose, CAD fit | as above, with a depth-only sensor |
| `estimate_grasp_pose_using_icp_and_hardcoded_grasps.py` | your mask → point-to-plane ICP → taught grasps | best grasp, object pose, CAD fit | as above, with a depth-only sensor |
| `estimate_planar_pose_using_birefnet_and_pca.py` | BiRefNet → contours → PCA → planar pose | `[x, y, z, 0, 0, yaw]` | tray / table / conveyor picking of flat parts |
| `estimate_planar_pose_using_birefnet_and_hu_moments.py` | BiRefNet → contours → Hu-moment match → planar pose | `[x, y, z, 0, 0, yaw]` | conveyor picking of one part type by its outline |
| `estimate_planar_pose_using_sam3_and_pca.py` | SAM3 → PCA → planar pose | `[x, y, z, 0, 0, yaw]` | picking a named part among other objects |
| `estimate_planar_pose_using_mask_and_hu_moments.py` | your instance masks → contours → Hu-moment match → planar pose | `[x, y, z, 0, 0, yaw]` | picking with your own segmentation model |

In the "your mask" pipelines, the segmentation runs on the client (here a
custom Iris model trained on the parts); its output is the skill's input.

## Data

Real captures from industrial cells (`data/pose_estimation_and_grasp_generation`
and `assets.telekinesis.ai`):

- **Connector bin** – RealSense RGB-D frame of a bin of mixed connectors,
  the Centronics connector CAD, taught Robotiq Hand-E grasps, and the output
  of the custom Iris segmentation model.
- **Carrier ring** – top-down IDS image of a machined carrier ring on a
  conveyor, with its outline taken from a separate reference photo.
- **Cast housings** – the same IDS camera over a bin of cast aluminium
  housings.

The IDS scenes have no depth camera: parts lie on a surface at a known
working distance (0.25 m), so a constant depth map is used.

Each example is self-contained: it loads its own image, depth image, camera
calibration, mesh, masks and grasps as Telekinesis datatypes
(`datatypes.Image`, `DepthImage`, `CameraCalibration`, `Mesh3D`,
`SegmentationImage`, `Transforms3D`), and shows its results with
`datatypes.visualize`.

## Run

```bash
python examples/tutorials/pose_estimation_and_grasp_generation/estimate_planar_pose_using_birefnet_and_pca.py
python examples/tutorials/pose_estimation_and_grasp_generation/estimate_grasp_pose_using_icp_and_hardcoded_grasps.py
```

Add `--no-visualize` to skip the rerun viewer. The custom-model examples take
`--iris-model path/to/model.onnx` to run your own exported Iris model on the
client (needs `onnxruntime`); without it they use the saved model output.

Every skill returns its poses in the camera frame (`camera_T_object`,
`camera_T_tcp`). On a real cell, convert them with your hand-eye
calibration: `base_T_tcp = base_T_camera @ camera_T_tcp`.
