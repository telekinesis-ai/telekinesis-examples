"""
Convert a COCO dataset to the YOLO and RF-DETR layouts, and a YOLO dataset to COCO.

Images are copied byte-for-byte; only annotation geometry is rewritten.
Bounding-box and segmentation datasets are supported.

Run ``data_loggers/coco/logger_inline.py`` first to create the input datasets.

Usage:
    python convert_coco_dataset.py
"""

from pathlib import Path

from loguru import logger

from telekinesis.dataengine import datasets

COCO_INPUT_PATH = Path("results/inline_dataset")
YOLO_INPUT_PATH = Path("results/inline_dataset_yolo")

YOLO_OUTPUT_PATH = Path("results/converted/yolo")
RFDETR_OUTPUT_PATH = Path("results/converted/rfdetr")
COCO_OUTPUT_PATH = Path("results/converted/coco_from_yolo")

TASK = "detect"  # "segment" writes polygons instead of boxes
OVERWRITE = True


def convert_coco_dataset_example() -> None:
    """Export a COCO dataset to YOLO / RF-DETR and import a YOLO dataset."""

    # 1. Open the COCO dataset.
    dataset = datasets.COCODataset(COCO_INPUT_PATH)
    logger.info(dataset)

    # 2. Export to the Ultralytics YOLO layout (data.yaml, images/, labels/).
    dataset.to_yolo(YOLO_OUTPUT_PATH, task=TASK, overwrite=OVERWRITE)

    # 3. Export to the RF-DETR layout (<split>/_annotations.coco.json + images).
    #    This also turns a flat single-JSON COCO dataset into a trainable one.
    rfdetr_dataset = dataset.to_rfdetr(RFDETR_OUTPUT_PATH, overwrite=OVERWRITE)
    logger.info(rfdetr_dataset)

    # 4. Import a YOLO dataset as a new COCO dataset.
    coco_dataset = datasets.COCODataset.from_yolo(
        YOLO_INPUT_PATH,
        COCO_OUTPUT_PATH,
        task=TASK,
        overwrite=OVERWRITE,
    )
    logger.info(coco_dataset)


if __name__ == "__main__":
    convert_coco_dataset_example()
