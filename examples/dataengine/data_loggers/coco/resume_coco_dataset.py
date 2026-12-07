"""Example script demonstrating how to resume logging a COCO dataset using the Telekinesis Data Engine.

Reopens the dataset of record_coco_dataset.py with mode="resume" and appends labeled images.
Image IDs and file names continue past the existing ones. Run record_coco_dataset.py first;
if the dataset does not exist yet, the logger creates it.

Replace capture_labeled_frame() with your camera and your detector or labeling pipeline.

Usage:
    python resume_coco_dataset.py
"""

from pathlib import Path

import numpy as np
from loguru import logger

from telekinesis.dataengine import data_loggers

IMAGE_HEIGHT = 480
IMAGE_WIDTH = 640

CATEGORIES = [
    {"id": 1, "name": "wire"},
    {"id": 2, "name": "connector"},
]
COLORS = {"wire": (220, 60, 60), "connector": (60, 120, 220)}


def resume_coco_dataset_example():
    """Example function to resume recording a COCO dataset."""

    # ======================= Step 1: Identify the Existing Dataset =======================
    dataset_dir = Path("results") / "coco" / "my_record_example"

    # ======================= Step 2: Resume the Logger =======================
    # Pass the same categories as when the dataset was created.
    coco_logger = data_loggers.COCODatasetLogger(
        dataset_dir,
        mode="resume",
        categories=CATEGORIES,
    )
    logger.info(f"Existing images: {coco_logger.split_counts}")

    # ======================= Step 3: Log Additional Images =======================
    num_new_images = 20
    rng = np.random.default_rng(1)

    # ======================= Step 4: Finalize Recording =======================
    # The with block closes the logger, also after an exception.
    with coco_logger:
        for _ in range(num_new_images):
            image, annotations = capture_labeled_frame(rng)
            path = coco_logger.log(image, annotations)
            logger.info(f"Logged {path} with {len(annotations)} annotations.")

    logger.success(f"Logging complete: {coco_logger.split_counts}")


def capture_labeled_frame(rng: np.random.Generator) -> tuple[np.ndarray, list[dict]]:
    """Return one RGB camera image and its COCO annotations.

    Replace this with your camera and your detector or labeling pipeline. Here, it draws one
    colored rectangle per category on a gray image and labels it with a box and a polygon.

    Args:
        rng: Random number generator that places the rectangles.

    Returns:
        The image and its annotations.
    """
    image = np.full((IMAGE_HEIGHT, IMAGE_WIDTH, 3), 90, dtype=np.uint8)
    annotations = []
    for category in CATEGORIES:
        width, height = (int(v) for v in rng.integers(40, 160, size=2))
        x = int(rng.integers(0, IMAGE_WIDTH - width))
        y = int(rng.integers(0, IMAGE_HEIGHT - height))
        image[y : y + height, x : x + width] = COLORS[category["name"]]
        annotations.append(
            {
                "category_id": category["id"],
                "bbox": [float(x), float(y), float(width), float(height)],
                "segmentation": [
                    [float(x), float(y), float(x + width), float(y),
                     float(x + width), float(y + height), float(x), float(y + height)]
                ],
            }
        )
    return image, annotations


if __name__ == "__main__":
    resume_coco_dataset_example()
