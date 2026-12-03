"""
Minimal COCO dataset logger example.

Generates synthetic RGB frames with hand-placed bounding-box annotations and
writes them to a COCO dataset with ``COCODatasetLogger``. Samples are routed
80/10/10 across train/valid/test. The dataset is then exported to the
Ultralytics YOLO layout.

No server or external data is required.

Usage:
    python logger_inline.py
"""

from pathlib import Path

import numpy as np
from loguru import logger

from telekinesis.dataengine import data_loggers

OUTPUT_PATH = Path("results/inline_dataset")
YOLO_OUTPUT_PATH = Path("results/inline_dataset_yolo")
MODE = "overwrite"
NUM_FRAMES = 20

IMAGE_HEIGHT = 480
IMAGE_WIDTH = 640

CATEGORIES = [
    {
        "id": 1,
        "name": "class_a",
        "supercategory": "object",
    },
    {
        "id": 2,
        "name": "class_b",
        "supercategory": "object",
    },
]


def make_sample(
    frame_index: int,
) -> tuple[np.ndarray, list[dict]]:
    """Create one synthetic image and its annotations.

    Args:
        frame_index: Index used to seed the random number generator.

    Returns:
        RGB image and COCO-style annotations.
    """
    random = np.random.default_rng(frame_index)

    image = random.integers(
        0,
        255,
        (IMAGE_HEIGHT, IMAGE_WIDTH, 3),
        dtype=np.uint8,
    )

    annotations = [
        {
            "category_id": 1,
            "bbox": [
                float(random.integers(0, IMAGE_WIDTH // 2)),
                float(random.integers(0, IMAGE_HEIGHT // 2)),
                120.0,
                90.0,
            ],
        },
        {
            "category_id": 2,
            "bbox": [
                float(random.integers(IMAGE_WIDTH // 2, IMAGE_WIDTH - 80)),
                float(random.integers(IMAGE_HEIGHT // 2, IMAGE_HEIGHT - 60)),
                60.0,
                50.0,
            ],
        },
    ]

    return image, annotations


def logger_inline_example() -> None:
    """Log synthetic samples into a COCO dataset and export it to YOLO."""

    # 1. Open the logger. mode="resume" would append to an existing dataset.
    dataset_logger = data_loggers.COCODatasetLogger(
        OUTPUT_PATH,
        mode=MODE,
        categories=CATEGORIES,
    )

    # 2. Log samples. Without an explicit split, each sample is routed to
    #    train / valid / test to keep an 80/10/10 distribution.
    for frame_index in range(NUM_FRAMES):
        image, annotations = make_sample(frame_index)
        dataset_logger.log(image, annotations)

    # 3. Close the logger to write the <split>/_annotations.coco.json files.
    dataset_logger.close()
    logger.success(f"COCO dataset written to {OUTPUT_PATH}: {dataset_logger.split_counts}")

    # 4. The logged dataset is a COCODataset; export it for Ultralytics YOLO.
    dataset_logger.dataset.to_yolo(YOLO_OUTPUT_PATH, overwrite=True)
    logger.success(f"YOLO dataset written to {YOLO_OUTPUT_PATH}")


if __name__ == "__main__":
    logger_inline_example()
