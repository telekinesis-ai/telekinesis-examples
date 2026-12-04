"""Example script demonstrating how to write to a COCO dataset using the Telekinesis Data Engine.

Creates a COCO dataset, adds images with their annotations to the train and valid splits,
adds a background image without annotations, and finalizes the dataset.

Replace capture_labeled_frame() with your camera and your labels.

Usage:
    python write_coco_dataset.py
"""

from pathlib import Path

import numpy as np
from loguru import logger

from telekinesis.dataengine import datasets

IMAGE_HEIGHT = 480
IMAGE_WIDTH = 640


def write_coco_dataset_example():
    """Write images and annotations to the splits of a COCO dataset."""

    # 1. Create a writable dataset.
    dataset = datasets.COCODataset.create(
        Path("results") / "coco" / "write_example",
        categories=[{"id": 1, "name": "part"}],
        overwrite=True,
    )

    # 2. Add samples to the train and valid splits.
    rng = np.random.default_rng(0)
    for index in range(10):
        image, annotations = capture_labeled_frame(rng)
        split = "valid" if index % 5 == 0 else "train"
        path = dataset.add_sample(image, annotations, split=split)
        logger.info("Wrote {}", path)

    # 3. Add a background image without annotations.
    background = np.full((IMAGE_HEIGHT, IMAGE_WIDTH, 3), 90, dtype=np.uint8)
    dataset.add_sample(background, None, split="train")

    # 4. Save the annotations and make the dataset read-only.
    dataset.finalize()

    logger.info("Split counts: {}", dataset.split_counts)
    logger.info("Annotations: {}", dataset.num_annotations)


def capture_labeled_frame(rng: np.random.Generator) -> tuple[np.ndarray, list[dict]]:
    """Return one RGB camera image and its COCO annotations.

    Replace this with your camera and your labels. Here, it draws one part as a rectangle on a
    gray image and labels it with a box.

    Args:
        rng: Random number generator that places the rectangle.

    Returns:
        The image and its annotations.
    """
    image = np.full((IMAGE_HEIGHT, IMAGE_WIDTH, 3), 90, dtype=np.uint8)
    width, height = (int(v) for v in rng.integers(40, 160, size=2))
    x = int(rng.integers(0, IMAGE_WIDTH - width))
    y = int(rng.integers(0, IMAGE_HEIGHT - height))
    image[y : y + height, x : x + width] = (60, 180, 75)
    return image, [{"category_id": 1, "bbox": [float(x), float(y), float(width), float(height)]}]


if __name__ == "__main__":
    write_coco_dataset_example()
