"""Example script demonstrating how to convert a COCO dataset using the Telekinesis Data Engine.

Exports a COCO dataset to the Ultralytics YOLO layout and to the RF-DETR layout, then imports
the YOLO copy back as a new COCO dataset. Images are copied unchanged, and the source dataset
is not modified.

Run data_loggers/coco/record_coco_dataset.py first, or pass your own dataset.

Usage:
    python convert_coco_dataset.py
    python convert_coco_dataset.py --dataset-dir path/to/dataset --task segment
"""

import argparse
from pathlib import Path

from loguru import logger

from telekinesis.dataengine import datasets


def convert_coco_dataset_example(dataset_dir: Path, task: str):
    """Export a COCO dataset to YOLO and RF-DETR, and import the YOLO copy.

    Args:
        dataset_dir: Root of the COCO dataset.
        task: "detect" writes boxes, "segment" writes polygons.
    """
    output_dir = Path("results") / "coco" / "converted"

    # 1. Load the dataset.
    dataset = datasets.COCODataset(dataset_dir)
    logger.info(dataset)

    # 2. Export to the Ultralytics YOLO layout: data.yaml, images/<split>/, labels/<split>/.
    yolo_dir = dataset.to_yolo(output_dir / "yolo", task=task, overwrite=True)
    logger.info("YOLO dataset written to {}", yolo_dir)

    # 3. Export to the RF-DETR layout: <split>/_annotations.coco.json with the images.
    #    This also turns a flat COCO dataset into one that RF-DETR can train on.
    rfdetr_dataset = dataset.to_rfdetr(output_dir / "rfdetr", overwrite=True)
    logger.info(rfdetr_dataset)

    # 4. Import the YOLO dataset as a new COCO dataset.
    coco_dataset = datasets.COCODataset.from_yolo(
        yolo_dir,
        output_dir / "coco_from_yolo",
        task=task,
        overwrite=True,
    )
    logger.info(coco_dataset)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert a COCO dataset to YOLO and RF-DETR.")
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("results") / "coco" / "my_record_example",
        help="Root of the COCO dataset (default: results/coco/my_record_example).",
    )
    parser.add_argument(
        "--task",
        choices=["detect", "segment"],
        default="detect",
        help="Write boxes (detect) or polygons (segment) to YOLO (default: detect).",
    )
    args = parser.parse_args()
    convert_coco_dataset_example(args.dataset_dir, args.task)
