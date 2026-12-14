"""Example script demonstrating how to create a COCO dataset using the Telekinesis Data Engine.

Creates a new, writable COCO dataset with a fixed category table. With a fixed table, adding
an annotation with an unknown category_id raises KeyError.

Usage:
    python create_coco_dataset.py
"""

from pathlib import Path

from loguru import logger

from telekinesis.dataengine import datasets


def create_coco_dataset_example():
    """Create a writable COCO dataset with a fixed category table."""

    # 1. Define the dataset location.
    root = Path("results") / "coco" / "create_example"

    # 2. Define the category table.
    categories = [
        {"id": 1, "name": "wire"},
        {"id": 2, "name": "connector"},
    ]

    # 3. Create the dataset, replacing an earlier run.
    dataset = datasets.COCODataset.create(
        root,
        categories=categories,
        overwrite=True,
    )

    logger.info("COCO dataset created successfully.")
    logger.info(dataset)
    logger.info("Writable: {}", dataset.writable)
    logger.info("Categories: {}", dataset.category_names)

    # 4. Close the dataset. Without samples, no annotation file is written.
    dataset.finalize()


if __name__ == "__main__":
    create_coco_dataset_example()
