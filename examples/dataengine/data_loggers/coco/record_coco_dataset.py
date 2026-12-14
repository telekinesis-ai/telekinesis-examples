"""Example script demonstrating how to log a COCO dataset using the Telekinesis Data Engine.

Logs labeled camera images into a COCO dataset with COCODatasetLogger. Each image is routed
to the train, valid or test split, 80/10/10. Closing the logger writes the annotation files.

Replace capture_labeled_frame() with your camera and your detector or labeling pipeline.

Usage:
    python record_coco_dataset.py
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


def record_coco_dataset_example():
    """Example function to record a COCO dataset."""

    # ======================= Step 1: Define Dataset =======================
    # 1. Define the dataset folder.
    dataset_dir = Path("results") / "coco" / "my_record_example"

    # 2. Define the split ratios. This is also the default.
    split_ratios = {"train": 0.8, "val": 0.1, "test": 0.1}

    # ======================= Step 2: Create the Logger =======================
    # "overwrite" replaces the dataset of an earlier run. Use "create" to fail instead.
    coco_logger = data_loggers.COCODatasetLogger(
        dataset_dir,
        mode="overwrite",
        categories=CATEGORIES,
        split_ratios=split_ratios,
    )

    # ======================= Step 3: Log Images =======================
    num_images = 20
    rng = np.random.default_rng(0)

    # ======================= Step 4: Finalize Recording =======================
    # The with block closes the logger, also after an exception. Closing writes the
    # <split>/_annotations.coco.json files.
    with coco_logger:
        for _ in range(num_images):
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
    record_coco_dataset_example()
