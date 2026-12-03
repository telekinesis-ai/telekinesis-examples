"""
Load and inspect a COCO dataset.

Opens a COCO dataset, prints its splits and class statistics, and reads
samples as NumPy arrays and as Telekinesis datatypes.

Run ``data_loggers/coco/logger_inline.py`` first to create the input dataset,
or point ``INPUT_PATH`` at your own COCO dataset (per-split
``<split>/_annotations.coco.json`` or a single COCO JSON at the root).

Usage:
    python load_coco_dataset.py
"""

from pathlib import Path

from loguru import logger

from telekinesis.dataengine import datasets

INPUT_PATH = Path("results/inline_dataset")


def load_coco_dataset_example() -> None:
    """Load a COCO dataset and read a few samples."""

    # 1. Open the dataset (read-only). load_dataset(path, dataset_format="coco")
    #    returns the same object.
    dataset = datasets.COCODataset(INPUT_PATH)
    logger.info(dataset)
    logger.info("Categories: {}", dataset.categories)
    logger.info("Images per split: {}", dataset.split_counts)
    dataset.print_stats()

    # 2. Read one sample: the decoded RGB image plus its COCO annotations.
    sample = dataset[0]
    logger.info(
        "Sample 0: split={} file={} image shape={} annotations={}",
        sample["split"],
        sample["file_name"],
        sample["image"].shape,
        len(sample["annotations"]),
    )

    # 3. Read metadata only, without decoding the image.
    for index in dataset.get_split_indices("valid")[:3]:
        item = dataset.get_raw_item(index)
        logger.info("valid sample {}: {}", index, item["image_path"])

    # 4. Read a sample as Telekinesis datatypes (Image, COCOObjectDetectionAnnotations).
    image, annotations = dataset.get_datatypes(0)
    logger.info("Datatypes: image {}x{}, {} annotations", image.width, image.height, len(annotations))


if __name__ == "__main__":
    load_coco_dataset_example()
