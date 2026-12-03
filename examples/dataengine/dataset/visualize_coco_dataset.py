"""
Visualize a COCO dataset in FiftyOne.

Loads a COCO dataset (for example one written by ``COCODatasetLogger``),
prints per-split class statistics, and launches the interactive FiftyOne app.
``datasets.coco.visualize(path)`` does the same for a YOLO dataset path.

Update ``INPUT_PATH`` below to point to the dataset you want to visualize.

Usage:
    python visualize_coco_dataset.py
"""

from pathlib import Path

from telekinesis.dataengine import datasets

INPUT_PATH = Path("results/inline_dataset")
MAX_SAMPLES = 1000
LABEL_CONTAINS = None  # e.g. "class_a" to show only matching labels


def visualize_coco_dataset_example() -> None:
    """Visualize the configured COCO dataset in FiftyOne."""
    dataset = datasets.COCODataset(INPUT_PATH)
    dataset.visualize(
        max_samples=MAX_SAMPLES,
        label_contains=LABEL_CONTAINS,
    )


if __name__ == "__main__":
    visualize_coco_dataset_example()
