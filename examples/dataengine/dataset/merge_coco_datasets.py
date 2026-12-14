"""Example script demonstrating how to merge COCO datasets using the Telekinesis Data Engine.

Merges several datasets into one new COCO dataset. Each input can be a COCO dataset (split or
flat layout) or a YOLO dataset; the format of each is detected on its own. Categories are
matched by name, image file names get a d<index>_ prefix so they cannot collide, and image and
annotation IDs are reassigned. The inputs are not modified.

Run data_loggers/coco/record_coco_dataset.py and write_coco_dataset.py first, or pass your own
datasets.

Usage:
    python merge_coco_datasets.py
    python merge_coco_datasets.py --dataset-dirs path/to/a path/to/b
"""

import argparse
from pathlib import Path

from loguru import logger

from telekinesis.dataengine import datasets


def merge_coco_datasets_example(dataset_dirs: list[Path]):
    """Merge several datasets into one COCO dataset.

    Args:
        dataset_dirs: Roots of the datasets to merge.
    """
    output_dir = Path("results") / "coco" / "merged"

    # 1. Merge the datasets. Categories are matched by name.
    merged = datasets.COCODataset.merge(dataset_dirs, output_dir, overwrite=True)

    # 2. Check the result: one class per category, with no near-duplicate names.
    merged.print_stats()
    logger.info("Classes: {}", merged.category_names)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Merge several datasets into one COCO dataset.")
    parser.add_argument(
        "--dataset-dirs",
        type=Path,
        nargs="+",
        default=[
            Path("results") / "coco" / "my_record_example",
            Path("results") / "coco" / "write_example",
        ],
        help="Roots of the COCO or YOLO datasets to merge.",
    )
    args = parser.parse_args()
    merge_coco_datasets_example(args.dataset_dirs)
