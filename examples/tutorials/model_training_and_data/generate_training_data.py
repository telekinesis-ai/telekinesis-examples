"""
Telekinesis synthetic data: render a labeled COCO dataset of a part from its 3D model with
the bin picking worker.

Every setting of the scene, the camera and the dataset is read from the worker YAML file,
by default bin_picking.yaml. The worker renders the images in shards, merges the shards and
exports a train, validation and test split.

Run:
    python generate_training_data.py --config-file bin_picking.yaml
"""

import argparse
import os
from pathlib import Path


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-file", type=Path, default=Path("bin_picking.yaml"))
    parser.add_argument("--preview", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def main(args: argparse.Namespace):
    """Render, merge and export a bin picking dataset from the worker YAML file."""

    # =========================== Load Config ====================================
    # Let OpenCV read and write OpenEXR images. Set it before the worker is imported.
    os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
    from telekinesis.illusion.workers.bin_picking_worker import BinPickingWorker

    # Loads and validates the YAML, then builds the scene and the randomizers.
    worker = BinPickingWorker(args.config_file)

    # =========================== Render Images ==================================
    # Renders dataset.num_images images in shards of dataset.shard.size.
    worker.generate()

    # =========================== Merge and Export ===============================
    # Merges the shards and exports them in dataset.writer.dataset_format.
    # The viewer opens afterwards, unless you pass --no-preview.
    worker.merge_shards(preview=args.preview)


if __name__ == "__main__":
    main(parse_args())
