"""Example script demonstrating how to load a COCO dataset using the Telekinesis Data Engine.

Opens a COCO dataset read-only and reads samples as NumPy arrays, as metadata without decoding
the image, and as Telekinesis datatypes. The dataset can be in the split layout
(<split>/_annotations.coco.json) or the flat layout (one COCO JSON at the root).

Run data_loggers/coco/record_coco_dataset.py first, or pass your own dataset.

Usage:
    python load_coco_dataset.py
    python load_coco_dataset.py --dataset-dir path/to/dataset
"""

import argparse
from pathlib import Path

from loguru import logger

from telekinesis.dataengine import datasets


def load_coco_dataset_example(dataset_dir: Path):
    """Load a COCO dataset and read its samples.

    Args:
        dataset_dir: Root of the COCO dataset.
    """

    # 1. Load the dataset. load_dataset(dataset_dir, dataset_format="coco") returns the same.
    dataset = datasets.COCODataset(dataset_dir)

    logger.info("COCO dataset loaded successfully.")
    logger.info(dataset)
    logger.info("Splits: {}", dataset.split_counts)

    # 2. Access the first sample with its decoded image.
    sample = dataset[0]
    logger.info(
        "{} ({}x{}) has {} annotations",
        sample["file_name"],
        sample["width"],
        sample["height"],
        len(sample["annotations"]),
    )

    # 3. Read the annotations of the first validation images without decoding the images.
    for index in dataset.get_split_indices("valid")[:3]:
        item = dataset.get_raw_item(index)
        logger.info("{}: {}", item["file_name"], [a["bbox"] for a in item["annotations"]])

    # 4. Read one sample as Telekinesis datatypes.
    image, annotations = dataset.get_datatypes(0)
    logger.info("Image: {}x{}, annotations: {}", image.width, image.height, len(annotations))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Load a COCO dataset and read its samples.")
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("results") / "coco" / "my_record_example",
        help="Root of the COCO dataset (default: results/coco/my_record_example).",
    )
    args = parser.parse_args()
    load_coco_dataset_example(args.dataset_dir)
