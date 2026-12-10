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
custom Iris RF-DETR instance-segmentation model trained on the slotted
bracket); the example loads that model's saved output, which is the skill's
input. To produce it for your own images, run the exported model with Iris
(`telekinesis.iris.deploy.Model("best.onnx").predict(image_path)`), write the
instance masks as a label image (0 = background, 1..N = parts, best score
first) and the per-label class and score as a JSON list.

## Data

Public images and files on `assets.telekinesis.ai`:

- **Bracket bin** – RealSense RGB-D frame (848x480, depth in 0.1 mm units)
  of a bin of four slotted brackets, the bracket CAD, its top-down outline,
  taught Robotiq Hand-E grasps, and the saved output of the custom Iris
  segmentation model. Used by the four CAD grasp examples and
  `estimate_planar_pose_using_mask_and_hu_moments.py`.
- **Connector bin** – RealSense RGB-D frame of a bin of mixed connectors, used
  by `estimate_grasp_pose_using_sam3_and_graspgenx.py`.
- **Parts on a conveyor** – top-down image of eye bolts and gears on a
  conveyor belt, with an eye-bolt outline as the template.
- **Flat metal bars** – top-down grayscale image of flat metal bars in a bin.

The conveyor and bin images have no depth camera: parts lie on a surface at a
known working distance, so a constant depth map is used.

Each example is self-contained: it loads its own image, depth image, camera
calibration, mesh, masks and grasps as Telekinesis datatypes
(`datatypes.Image`, `DepthImage`, `CameraCalibration`, `Mesh3D`,
`SegmentationImage`, `Transforms3D`), and shows its results in Rerun with
three views: the detection, the image with the detection and the pose, and the
3D scene.

## Run

```bash
python examples/tutorials/pose_estimation_and_grasp_generation/estimate_planar_pose_using_sam3_and_pca.py
python examples/tutorials/pose_estimation_and_grasp_generation/estimate_grasp_pose_using_icp_and_hardcoded_grasps.py
```

Every skill returns its poses in the camera frame (`camera_T_object`,
`camera_T_tcp`). On a real cell, convert them with your hand-eye
calibration: `base_T_tcp = base_T_camera @ camera_T_tcp`.
