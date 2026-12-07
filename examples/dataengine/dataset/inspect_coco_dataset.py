"""Example script demonstrating how to inspect a COCO dataset using the Telekinesis Data Engine.

Prints the number of images per split and a table of annotations per class and split, warns
about classes missing from a split, and reads the category table.

Run data_loggers/coco/record_coco_dataset.py first, or pass your own dataset.

Usage:
    python inspect_coco_dataset.py
    python inspect_coco_dataset.py --dataset-dir path/to/dataset
"""

import argparse
from pathlib import Path

from loguru import logger

from telekinesis.dataengine import datasets


def inspect_coco_dataset_example(dataset_dir: Path):
    """Inspect the splits, classes, and categories of a COCO dataset.

    Args:
        dataset_dir: Root of the COCO dataset.
    """

    # 1. Load the dataset.
    dataset = datasets.COCODataset(dataset_dir)

    # 2. Print the image counts and the class table.
    dataset.print_stats()

    # 3. Check that every class appears in every split.
    stats = dataset.stats()
    for split in dataset.splits:
        missing = set(dataset.category_names) - set(stats[split])
        if missing:
            logger.warning("Split {} has no annotations of {}", split, sorted(missing))

    # 4. Read the category table.
    logger.info("Categories: {}", dataset.categories)
    categories = dataset.to_categories()
    logger.info("Category names: {}", list(categories.names))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inspect the splits and classes of a COCO dataset.")
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("results") / "coco" / "my_record_example",
        help="Root of the COCO dataset (default: results/coco/my_record_example).",
    )
    args = parser.parse_args()
    inspect_coco_dataset_example(args.dataset_dir)
