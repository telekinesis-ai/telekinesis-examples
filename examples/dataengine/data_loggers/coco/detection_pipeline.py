"""
End-to-end COCO detection dataset pipeline.

Demonstrates how to:

1. Detect objects in images using Grounding DINO.
2. Log the detections into two COCO datasets.
3. Merge the two datasets.
4. Export the merged dataset to YOLO and RF-DETR.
5. Print the class statistics of the merged dataset.

All outputs are written under ``--output-path``.

Usage:
    python detection_pipeline.py
    python detection_pipeline.py --prompt "forklift, pallet"
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from loguru import logger

from telekinesis import datatypes, retina
from telekinesis.dataengine import data_loggers, datasets


IMAGE_URLS = [
    "https://assets.telekinesis.ai/examples/v1/images/warehouse_1.jpg",
    "https://assets.telekinesis.ai/examples/v1/images/warehouse_2.jpg",
    "https://assets.telekinesis.ai/examples/v1/images/palletizing.jpg",
    "https://assets.telekinesis.ai/examples/v1/images/cartons_arranged.png",
    "https://assets.telekinesis.ai/examples/v1/images/pedestrians.jpg",
]


def detect_objects(
    image: datatypes.Image,
    objects: list[str],
    name_to_id: dict[str, int],
) -> tuple[np.ndarray, list[dict]]:
    """Detect objects in an image and return COCO-style annotations.

    Grounding DINO assigns category IDs independently for each request.
    The detected category names are therefore remapped to the stable IDs
    defined by ``name_to_id``.

    Args:
        image: Input image.
        objects: Object names to detect.
        name_to_id: Mapping from category names to dataset category IDs.

    Returns:
        Image as a NumPy array and its annotations.
    """
    detections, categories = retina.detect_objects_using_grounding_dino(
        image=image,
        objects=objects,
        box_threshold=0.3,
        text_threshold=0.25,
    )

    local_names = dict(zip(categories.ids.tolist(), categories.names.tolist()))

    annotations = []
    for detection in detections:
        name = local_names.get(detection.category_id)
        category_id = name_to_id.get(name)

        if category_id is None:
            logger.warning(f"Unexpected class {name!r} from Grounding DINO. Skipping.")
            continue

        annotations.append(
            {
                "bbox": detection.bbox.tolist(),
                "category_id": category_id,
            }
        )

    return image.to_numpy(), annotations


def collect_samples(
    image_urls: list[str],
    objects: list[str],
    name_to_id: dict[str, int],
) -> list[tuple[np.ndarray, list[dict]]]:
    """Detect objects in all input images."""
    samples = []

    for url in image_urls:
        image = datatypes.Image.from_url(url)
        sample = detect_objects(image=image, objects=objects, name_to_id=name_to_id)
        samples.append(sample)
        logger.success(f"Detected {len(sample[1])} objects in {url}")

    return samples


def log_dataset(
    output_path: Path,
    categories: list[dict],
    samples: list[tuple[np.ndarray, list[dict]]],
) -> datasets.COCODataset:
    """Log detection samples into a COCO dataset."""
    with data_loggers.COCODatasetLogger(
        output_path,
        mode="overwrite",
        categories=categories,
    ) as dataset_logger:
        dataset_logger.log_many(samples)

    return dataset_logger.dataset


def detection_pipeline_example(
    output_path: Path,
    prompt: str,
    image_urls: list[str],
) -> None:
    """Run the complete detection dataset pipeline."""

    # ==== Step 0: Prepare paths and categories ====
    class_names = [name.strip() for name in prompt.split(",") if name.strip()]
    categories = [
        {"id": index + 1, "name": name, "supercategory": "object"}
        for index, name in enumerate(class_names)
    ]
    name_to_id = {category["name"]: category["id"] for category in categories}

    first_path = output_path / "coco_dataset_a"
    second_path = output_path / "coco_dataset_b"
    merged_path = output_path / "merged_dataset"
    yolo_path = output_path / "merged_yolo"
    rfdetr_path = output_path / "merged_rfdetr"

    # =============== Step 1: Detect ===============
    print(f"Step 1/5: Detect '{prompt}' in {len(image_urls)} images with Grounding DINO")
    samples = collect_samples(image_urls=image_urls, objects=class_names, name_to_id=name_to_id)

    # =============== Step 2: Log =================
    print("\nStep 2/5: Log detections into two COCO datasets")
    split_index = len(samples) // 2
    first = log_dataset(first_path, categories, samples[:split_index])
    second = log_dataset(second_path, categories, samples[split_index:])

    # =============== Step 3: Merge ===============
    print("\nStep 3/5: Merge the COCO datasets")
    merged = datasets.COCODataset.merge([first, second], merged_path, overwrite=True)
    print(f"  Classes: {merged.category_names}")
    print(f"  Splits:  {merged.split_counts}")

    # =============== Step 4: Export ==============
    print("\nStep 4/5: Export the merged dataset to YOLO and RF-DETR")
    merged.to_yolo(yolo_path, overwrite=True)
    merged.to_rfdetr(rfdetr_path, overwrite=True)

    # =============== Step 5: Inspect ===============
    print("\nStep 5/5: Print the class statistics of the merged dataset")
    merged.print_stats()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run the detect -> log -> merge -> export -> inspect pipeline example."
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=Path("results/pipeline"),
        help="Root directory for pipeline outputs (default: results/pipeline).",
    )
    parser.add_argument(
        "--prompt",
        default="box, carton, person",
        help="Comma-separated object names.",
    )
    args = parser.parse_args()

    detection_pipeline_example(
        output_path=args.output_path,
        prompt=args.prompt,
        image_urls=IMAGE_URLS,
    )
