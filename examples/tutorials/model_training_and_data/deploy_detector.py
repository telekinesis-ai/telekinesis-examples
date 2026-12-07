"""
Telekinesis custom detector: export the best RF-DETR checkpoint to ONNX and run the
exported model on a test image.

The exported model.onnx holds the network, the class names and the post-processing
settings, so it is the only file you deploy.

Run:
    python deploy_detector.py
"""

import argparse
import urllib.request
from pathlib import Path

import rerun as rr
from loguru import logger

from telekinesis.iris.deploy import Model
from telekinesis.iris.export import RFDETRONNXExportOptions, export_model
from telekinesis.iris.visualizer import visualize_prediction


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    # Replace with your trainer.output_dir if you changed it in rfdetr.yaml.
    parser.add_argument("--checkpoint", type=Path, default=Path("results/rfdetr_seg_medium/best.pt"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/rfdetr"))
    parser.add_argument("--confidence-threshold", type=float, default=0.3)
    return parser.parse_args()


def main(args: argparse.Namespace):
    """Export the checkpoint, then detect the parts in a test image."""

    # =========================== Export Best Model ==============================
    artifact = export_model(
        checkpoint_path=args.checkpoint,
        output_dir=args.output_dir,
        format="onnx",
        artifact_name="model",
        options=RFDETRONNXExportOptions(),
    )
    logger.success(f"Exported the model to {artifact.resolve()}")

    # =========================== Load Test Image ================================
    # Replace with the path to an image from your camera that the model never trained on,
    # and remove the download.
    test_image = Path("test-image.jpg")
    urllib.request.urlretrieve("https://assets.telekinesis.ai/telekinesis-documentation/getting-started/tutorials/model-training-and-data/train-and-deploy-custom-detector/test-image.jpg", test_image)

    # =========================== Run Detector ===================================
    # Load the model once, then call predict() for every image.
    detector = Model(artifact)
    prediction = detector.predict(test_image, confidence_threshold=args.confidence_threshold)

    logger.info(f"Found {len(prediction)} detections in {test_image.name}")
    class_names = prediction.class_names or map(str, prediction.class_ids)  # IDs if the model has no names
    for box, score, name in zip(prediction.boxes, prediction.scores, class_names):
        x, y, w, h = box  # COCO xywh, in pixels of the source image
        logger.info(f"{name}: {score:.2f} at x={x:.0f} y={y:.0f} w={w:.0f} h={h:.0f}")

    # =========================== Show Detections ================================
    rr.init(application_id="deploy_detector", spawn=True)
    visualize_prediction(test_image, prediction)


if __name__ == "__main__":
    main(parse_args())
