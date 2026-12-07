"""Example script demonstrating how to rebalance the splits of a COCO dataset using the Telekinesis Data Engine.

Pools every image of every split, shuffles them with a fixed seed and writes a copy of the
dataset with new split ratios. Useful when a dataset was logged entirely into one split. The
source dataset is not modified.

Run data_loggers/coco/record_coco_dataset.py first, or pass your own dataset.

Usage:
    python rebalance_coco_dataset.py
    python rebalance_coco_dataset.py --dataset-dir path/to/dataset
"""

import argparse
from pathlib import Path

from loguru import logger

from telekinesis.dataengine import datasets


def rebalance_coco_dataset_example(dataset_dir: Path):
    """Write a copy of a COCO dataset with new split ratios.

    Args:
        dataset_dir: Root of the COCO dataset.
    """

    # 1. Load the dataset.
    dataset = datasets.COCODataset(dataset_dir)
    logger.info("Before: {}", dataset.split_counts)

    # 2. Re-split it 70/20/10. The same seed gives the same split every time.
    rebalanced = dataset.rebalance_splits(
        Path("results") / "coco" / "rebalanced",
        split_ratios={"train": 0.7, "val": 0.2, "test": 0.1},
        seed=0,
        overwrite=True,
    )
    logger.info("After: {}", rebalanced.split_counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Re-split a COCO dataset with new ratios.")
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("results") / "coco" / "my_record_example",
        help="Root of the COCO dataset (default: results/coco/my_record_example).",
    )
    args = parser.parse_args()
    rebalance_coco_dataset_example(args.dataset_dir)
