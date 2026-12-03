"""
Re-split a COCO dataset into new train / valid / test ratios.

Every image of every split is pooled, shuffled with a fixed seed, and written
to a new dataset with the target ratios. Useful when a dataset was logged
entirely into one split.

Run ``data_loggers/coco/logger_inline.py`` first to create the input dataset.

Usage:
    python rebalance_coco_dataset.py
"""

from pathlib import Path

from telekinesis.dataengine import datasets

INPUT_PATH = Path("results/inline_dataset")
OUTPUT_PATH = Path("results/rebalanced_dataset")
SPLIT_RATIOS = {"train": 0.7, "val": 0.2, "test": 0.1}
SEED = 0
OVERWRITE = True


def rebalance_coco_dataset_example() -> None:
    """Write a copy of the dataset with new split ratios."""
    dataset = datasets.COCODataset(INPUT_PATH)
    print(f"Before: {dataset.split_counts}")

    rebalanced = dataset.rebalance_splits(
        OUTPUT_PATH,
        split_ratios=SPLIT_RATIOS,
        seed=SEED,
        overwrite=OVERWRITE,
    )
    print(f"After : {rebalanced.split_counts}  ({OUTPUT_PATH})")


if __name__ == "__main__":
    rebalance_coco_dataset_example()
