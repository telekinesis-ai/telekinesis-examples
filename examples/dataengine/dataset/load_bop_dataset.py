"""
Load and inspect a BOP dataset.

Opens a BOP 6D object pose dataset, prints its splits, scenes, object models
and per-object statistics, and reads samples as NumPy arrays and as
Telekinesis datatypes.

Run ``data_loggers/bop/logger_inline.py`` first to create the input dataset,
or point ``INPUT_PATH`` at any dataset in the BOP-scenewise format, such as
one downloaded from https://bop.felk.cvut.cz/datasets/.

Usage:
    python load_bop_dataset.py
"""

from pathlib import Path

from loguru import logger

from telekinesis.dataengine import datasets

INPUT_PATH = Path("results/inline_bop_dataset")


def load_bop_dataset_example() -> None:
    """Load a BOP dataset and read a few samples."""

    # 1. Open the dataset (read-only). load_dataset(path, dataset_format="bop")
    #    returns the same object.
    dataset = datasets.BOPDataset(INPUT_PATH)
    logger.info(dataset)
    logger.info("Images per split: {}", dataset.split_counts)
    logger.info("Scenes per split: {}", dataset.scene_counts)
    for obj_id, info in dataset.models_info.items():
        logger.info("Model {}: diameter {:.1f} mm", obj_id, info["diameter"])
    dataset.print_stats()

    # 2. Read one sample: decoded RGB, depth in metres, camera and 6D poses.
    sample = dataset[0]
    annotations = sample["annotations"]
    logger.info(
        "Sample 0: {}/{:06d}/{:06d} image shape={} objects={}",
        sample["split"],
        sample["scene_id"],
        sample["im_id"],
        sample["image"].shape,
        annotations.obj_ids.tolist(),
    )
    for obj_id, pose in zip(annotations.obj_ids, annotations.poses.data):
        logger.info("  obj {} at {} m from the camera", obj_id, pose[:3, 3].round(3).tolist())

    # 3. Read metadata only, without decoding any image. Values are as stored
    #    in the BOP files, so translations are in millimetres.
    for index in dataset.get_split_indices("val")[:3]:
        item = dataset.get_raw_item(index)
        logger.info("val sample {}: {} ({} objects)", index, item["image_path"], len(item["gt"]))

    # 4. Read a sample as Telekinesis datatypes
    #    (Image, BOPObjectPoseAnnotations, CameraCalibration, DepthImage | None).
    image, annotations, camera, depth = dataset.get_datatypes(0)
    logger.info(
        "Datatypes: image {}x{}, {} objects, fx={}, depth {}",
        image.width,
        image.height,
        len(annotations),
        camera.intrinsic_matrix[0, 0],
        "yes" if depth is not None else "no",
    )


if __name__ == "__main__":
    load_bop_dataset_example()
