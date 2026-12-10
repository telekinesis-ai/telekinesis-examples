"""Load and inspect a COCO dataset."""

import argparse
from pathlib import Path

from loguru import logger
from torch.utils.data import DataLoader

from telekinesis.iris.dataset.dataset import COCODataset


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        required=True,
        help="Path to the COCO split directory.",
    )
    parser.add_argument(
        "--include-masks",
        action="store_true",
        help="Decode segmentation masks.",
    )
    return parser.parse_args()


def inspect_training_dataset(args: argparse.Namespace) -> None:
    """Load a COCO dataset and inspect its metadata, one sample, and one batch."""
    # ===================== Load Dataset ===================================
    dataset = COCODataset(
        dataset_dir=args.dataset_dir,
        include_masks=args.include_masks,
    )

    # ===================== Inspect Metadata ===============================
    logger.info(f"Images: {dataset.num_images}")
    logger.info(f"Category IDs: {dataset.category_ids}")
    logger.info(f"Categories: {dataset.categories}")  # {category_id: category_name}
    logger.info(f"num_classes: {dataset.num_classes}")

    # ===================== Inspect Sample =================================
    image, target = dataset[0]
    logger.info("Single sample:")
    logger.info(f"  image: {tuple(image.shape)} {image.dtype}")
    logger.info(f"  boxes: {target['boxes']}")
    logger.info(f"  labels: {target['labels']}")
    logger.info(f"  image_id: {target['image_id']}")
    if "masks" in target:
        logger.info(f"  masks: {tuple(target['masks'].shape)}")

    def collate_fn(batch):
        """Group dataset samples into image and target tuples."""
        return tuple(zip(*batch))

    # ===================== Create Data Loader =============================
    dataloader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_fn,
    )

    # ===================== Inspect Batch ==================================
    images, targets = next(iter(dataloader))
    logger.info("Batch:")
    logger.info(f"  images: {len(images)}")
    logger.info(f"  targets: {len(targets)}")


if __name__ == "__main__":
    inspect_training_dataset(parse_args())
