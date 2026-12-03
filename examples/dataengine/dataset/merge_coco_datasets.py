"""
Merge several detection datasets into a single COCO dataset.

Inputs can be COCO or YOLO datasets (detected per input) or ``COCODataset``
objects. Categories are unified by name, image file names are prefixed per
input so they cannot collide, and image / annotation ids are reassigned.

Run ``data_loggers/coco/logger_inline.py`` and ``convert_coco_dataset.py``
first to create the input datasets, or point ``INPUT_PATHS`` at your own.

Usage:
    python merge_coco_datasets.py
"""

from pathlib import Path

from telekinesis.dataengine.datasets import coco

INPUT_PATHS = [
    Path("results/inline_dataset"),
    Path("results/converted/coco_from_yolo"),
]
OUTPUT_PATH = Path("results/merged_dataset")
YOLO_OUTPUT_PATH = Path("results/merged_dataset_yolo")
OVERWRITE = True


def merge_coco_datasets_example() -> None:
    """Merge the configured datasets into one COCO dataset."""

    # 1. Merge the inputs into a new COCO dataset.
    merged = coco.merge_datasets(
        INPUT_PATHS,
        OUTPUT_PATH,
        overwrite=OVERWRITE,
    )

    print(f"Merged dataset written to {OUTPUT_PATH}")
    print(f"  classes: {merged.category_names}")
    print(f"  splits : {merged.split_counts}")

    # 2. Optionally export the merged dataset for YOLO training.
    merged.to_yolo(YOLO_OUTPUT_PATH, overwrite=OVERWRITE)
    print(f"YOLO copy written to {YOLO_OUTPUT_PATH}")


if __name__ == "__main__":
    merge_coco_datasets_example()
