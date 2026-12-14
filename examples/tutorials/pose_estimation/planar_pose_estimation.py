import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from loguru import logger
from telekinesis import cornea, datatypes, pupil, retina


IMAGE_URL = "https://assets.telekinesis.ai/examples/v1/images/parts-on-conveyor.png"

# The camera intrinsics: [[fx, 0, cx], [0, fy, cy], [0, 0, 1]].
INTRINSIC_MATRIX = np.array(  # Replace with the intrinsics of your camera
    [
        [603.0, 0.0, 424.0],
        [0.0, 603.0, 240.0],
        [0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)
# The distance from the camera to the conveyor, along the optical axis in meters.
CAMERA_TO_CONVEYOR_DISTANCE = 0.6  # Replace with the distance of your camera
# The thickness of the part, in meters. The pose is placed at its mid-height.
PART_THICKNESS = 0.01  # Replace with the thickness of your part

# Contours enclosing less than this, in pixels (holes included), are dropped:
# the gears (~1,000 px) and the small parts (~2,600 px). The large parts
# are ~9,200-10,100 px.
MIN_PART_AREA = 5000
MAX_PART_AREA = 100_000


def main():
    # ===================== Load the Image =====================================
    rgb_image = datatypes.Image.from_url(IMAGE_URL)
    height, width = rgb_image.to_numpy().shape[:2]

    camera_calibration = datatypes.CameraCalibration(
        width=width,
        height=height,
        distortion_model="plumb_bob",
        distortion_parameters=[0.0, 0.0, 0.0, 0.0, 0.0],
        intrinsic_matrix=INTRINSIC_MATRIX,
    )
    # The parts lie flat on the conveyor: the middle of each part is half its
    # thickness above the conveyor. At the conveyor distance itself, the pose
    # would be on the conveyor: too deep, and shifted outward along the ray.
    part_depth = CAMERA_TO_CONVEYOR_DISTANCE - PART_THICKNESS / 2
    depth_image = datatypes.DepthImage(
        depth=np.full((height, width), part_depth, dtype=np.float32)
    )

    # ===================== Segment the Foreground with BiRefNet ===============
    # One binary mask for every object on the conveyor: 1 = foreground.
    foreground = cornea.segment_image_foreground_using_birefnet(
        image=rgb_image, mask_threshold=128
    )

    # ===================== Detect the Outer Contours, Filter by Area ==========
    # One outer contour per object: the hole of the ring is ignored. Contours
    # too small to be a large part (the gears and the small parts) are dropped.
    contours = retina.detect_contours(
        image=foreground.to_numpy() * 255,
        retrieval_mode="retrieve_external",
        approx_method="chain_approximate_none",
        min_area=MIN_PART_AREA,
        max_area=MAX_PART_AREA,
    )
    logger.info(f"{len(contours)} parts kept after filtering by area")

    poses = []
    for contour in contours:
        # ===================== Fill the Contour ===============================
        # A solid mask of the part, without its holes: 1 inside the contour.
        filled_mask = pupil.crop_image_using_polygon(
            image=np.ones((height, width), dtype=np.uint8),
            polygon_vertices=contour.points,
        ).to_numpy()

        # ===================== Estimate the 6D Pose ===========================
        pose = pupil.estimate_planar_pose(
            mask=filled_mask,
            depth_image=depth_image,
            camera_calibration=camera_calibration,
        )
        x, y, z, roll, pitch, yaw = pose.data

        # ===================== Point the Axis Toward the Shaft ================
        # The 180° ambiguity of the estimated principal axis is resolved using
        # the third central moment of the projected foreground pixels. The
        # orientation is flipped by 180° if the third central moment is negative,
        # ensuring that the resulting axis points towards the positively skewed
        # side of the object. For the considered part geometry, this side is
        # assumed to correspond to the shaft.
        rows, cols = np.nonzero(filled_mask)
        pixels = np.column_stack([cols, rows]).astype(np.float64)
        angle = np.radians(yaw)
        projections = (pixels - pixels.mean(axis=0)) @ [np.cos(angle), np.sin(angle)]
        if np.mean(projections**3) < 0:
            # Flip the axis, and keep the yaw in (-180, 180] deg.
            yaw = yaw + 180.0 if yaw <= 0 else yaw - 180.0
            pose = datatypes.Pose3D(
                data=np.array([x, y, z, roll, pitch, yaw], dtype=np.float32)
            )
        logger.success(
            f"Part {len(poses) + 1}: "
            f"position ({x:.3f}, {y:.3f}, {z:.3f}) m, "
            f"rotation ({roll:.1f}, {pitch:.1f}, {yaw:.1f}) deg"
        )
        poses.append(pose.data)

    # ===================== Show the Result ====================================
    poses = datatypes.Poses3D(data=np.stack(poses))
    labels = [f"part {index}" for index in range(1, len(poses.data) + 1)]
    # The principal axes in the image: the position of each part projected
    # into the image, and its yaw. 40 px along the axis, 20 px across it.
    centroids, axes = [], []
    for x, y, z, _, _, yaw in poses.data:
        centroid = (INTRINSIC_MATRIX @ [x, y, z])[:2] / z
        angle = np.radians(yaw)
        centroids += [centroid, centroid]
        axes += [
            [40 * np.cos(angle), 40 * np.sin(angle)],
            [-20 * np.sin(angle), 20 * np.cos(angle)],
        ]

    rr.init(application_id="planar_6d_pose_estimation", spawn=True)
    rr.send_blueprint(
        rrb.Horizontal(
            rrb.Vertical(
                rrb.Spatial2DView(origin="/birefnet_mask", name="BiRefNet Mask"),
                rrb.Spatial2DView(origin="/image", name="Contours and Principal Axes"),
            ),
            rrb.Spatial3DView(origin="/poses", name="Poses in the Camera Frame"),
        )
    )
    datatypes.visualize(foreground, entity_path="/birefnet_mask")
    datatypes.visualize(rgb_image, contours, entity_path="/image")
    # visualize() draws 2D arrows only from the image origin, so log them directly.
    rr.log(
        "/image/axes",
        rr.Arrows2D(
            origins=centroids,
            vectors=axes,
            colors=[[255, 0, 0], [0, 128, 255]] * len(labels),
            labels=[text for label in labels for text in (label, "")],
        ),
    )
    datatypes.visualize(poses, entity_path="/poses", label=labels)


if __name__ == "__main__":
    main()
