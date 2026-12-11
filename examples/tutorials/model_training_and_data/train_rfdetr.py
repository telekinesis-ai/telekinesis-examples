"""
Telekinesis custom detector: train an RF-DETR model from a YAML run file.

Run:
    python train_rfdetr.py --config rfdetr.yaml
"""

import argparse
from pathlib import Path

from loguru import logger

from telekinesis.iris.config import load_config
from telekinesis.iris.dataset.dataset import COCODataset, prepare_coco_datasets
from telekinesis.iris.models import RFDETR
from telekinesis.iris.trainer import Trainer, TrainerConfig


def parse_args() -> argparse.Namespace:
    """Parse the run-file path and any section.key=value overrides."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="YAML run file.")
    parser.add_argument(
        "--set", dest="overrides", action="append", default=[], metavar="SECTION.KEY=VALUE",
        help="Override one config value, for example --set trainer.epochs=5 (repeatable).",
    )
    return parser.parse_args()


def main() -> None:
    """Build RF-DETR from the run file and train it with the shared Iris trainer."""
    args = parse_args()
    config = load_config(args.config, args.overrides)
    data_cfg, trainer_cfg = config["data"], config["trainer"]

    # =========================== Build Model ====================================
    # num_classes is read from the training split.
    dataset_dir = Path(data_cfg["dataset_dir"]).expanduser().resolve()
    metadata_dir = dataset_dir / "train" if (dataset_dir / "train").is_dir() else dataset_dir
    model = RFDETR.from_dict(
        config["model"], config["optimization"], dataset=COCODataset(metadata_dir)
    )

    # =========================== Prepare Dataset ================================
    training_dataset, validation_dataset = prepare_coco_datasets(
        dataset_dir=dataset_dir,
        validation_split=data_cfg.get("validation_split", 0.0),
        seed=trainer_cfg.get("seed", 42),
        train_transforms=model.train_transforms,
        val_transforms=model.val_transforms,
        include_masks=model.requires_masks,
    )

    # =========================== Build Trainer ==================================
    trainer_config = TrainerConfig.from_dict(trainer_cfg)
    trainer = Trainer.from_config(
        model, training_dataset, trainer_config, validation_dataset=validation_dataset
    )
    logger.info(f"Training RF-DETR on {len(training_dataset)} images using {trainer.device}")

    # =========================== Run Training ===================================
    trainer.train(resume_from=trainer_config.resume_from)


if __name__ == "__main__":
    main()
