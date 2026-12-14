"""
Match contours to a template shape using Hu moments.
"""

from pathlib import Path

import cv2
import numpy as np
from loguru import logger
import rerun as rr

from telekinesis import retina, datatypes


def match_contours_using_hu_moments_example():
    """
    Find the Centronics connector among the parts in a bin by its outline.

    The parts were segmented by a custom segmentation model (instance
    labels). Their outlines come from `detect_contours`, and each is
    compared with the connector's outline rendered from its CAD. Hu moments
    ignore position, rotation and scale, so one template finds the part
    however it lies.
    """
    # ===================== Load Data ==========================================
    data_dir = Path(__file__).resolve().parents[2] / "data" / "pose_estimation_and_grasp_generation"

    # Instance labels of the parts (0 = background, 1..N = parts).
    labels = np.asarray(
        datatypes.SegmentationImage.from_path(
            str(data_dir / "mixed_connectors_bin_instance_labels.png")
        ).data,
        np.uint8,
    )
    # Top-down outline of the connector, rendered from its CAD model.
    template_mask = datatypes.SegmentationImage.from_path(
        str(data_dir / "centronics_connector_template_mask.png")
    )

    # ===================== Prepare Input ======================================
    # Parts touch each other: shrink every instance by 2 px so each one
    # gets its own outline.
    parts = np.zeros(labels.shape, np.uint8)
    for label in np.unique(labels[labels > 0]):
        instance = (labels == label).astype(np.uint8)
        parts |= cv2.erode(instance, np.ones((5, 5), np.uint8))
    image = datatypes.Image(parts * 255)

    # ===================== Run Skill ==========================================
    contours = retina.detect_contours(
        image=image,
        retrieval_mode="retrieve_external",
        approx_method="chain_approximate_none",
        min_area=300,
        max_area=100000,
    )
    distances, best_index, hu_moments = retina.match_contours_using_hu_moments(
        contours=contours,
        template_mask=template_mask,
        match_method="contours_match_i1",
        max_distance=0.2,
    )

    # ===================== Log ================================================
    logger.success(f"Compared {len(contours.points)} contours with the template.")
    logger.success(f"Results: best index {best_index.data}")
    order = np.argsort(distances.data)
    logger.info(f"Closest distances: {np.round(np.asarray(distances.data)[order[:5]], 4)}")
    logger.info(f"Hu moments shape: {np.asarray(hu_moments.data).shape}")

    # ===================== Visualization (Optional) ===========================
    rr.init("match_contours_using_hu_moments_example", spawn=True)
    datatypes.visualize(image, entity_path="/image")
    datatypes.visualize(contours, entity_path="/image/contours")
    if best_index.data >= 0:
        best = np.asarray(contours.points[best_index.data]).reshape(-1, 2)
        rr.log(
            "/image/best_match",
            rr.LineStrips2D([np.vstack([best, best[:1]])], colors=[[255, 60, 60]]),
        )
    datatypes.visualize(template_mask, entity_path="/template")


if __name__ == "__main__":
    match_contours_using_hu_moments_example()
