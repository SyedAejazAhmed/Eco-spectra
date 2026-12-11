"""Shared RGB spectral preprocessing and late-fusion helpers for SAM detectors."""

from __future__ import annotations

import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SPECTRAL_ANALYSIS_PATH = PROJECT_ROOT / "Data Analysis" / "spectral_analysis.py"


def _load_spectral_pipeline() -> Callable[[np.ndarray], dict[str, Any]]:
    if not SPECTRAL_ANALYSIS_PATH.is_file():
        raise ImportError(f"Spectral analysis module not found: {SPECTRAL_ANALYSIS_PATH}")
    spec = spec_from_file_location("solar_project_spectral_analysis", SPECTRAL_ANALYSIS_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load spectral analysis module: {SPECTRAL_ANALYSIS_PATH}")
    module = module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    pipeline = getattr(module, "run_pipeline", None)
    if not callable(pipeline):
        raise ImportError(
            f"run_pipeline is missing from the spectral analysis module: {SPECTRAL_ANALYSIS_PATH}"
        )
    return pipeline


run_pipeline: Callable[[np.ndarray], dict[str, Any]] = _load_spectral_pipeline()

MODEL_CONFIDENCE_WEIGHT = 0.7
SPECTRAL_CONFIDENCE_WEIGHT = 0.3


def prepare_spectral_image(image_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return shadow-corrected RGB and the spectral pipeline's confidence map."""
    image_rgb = np.asarray(image_rgb)
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError("Spectral preprocessing requires an RGB image with 3 channels")

    result = run_pipeline(image_rgb)
    corrected_rgb = np.asarray(result["shadow_corrected_rgb"])
    spectral_confidence = np.asarray(result["fused_confidence"], dtype=np.float32)
    if corrected_rgb.shape != image_rgb.shape:
        raise ValueError("Spectral preprocessing changed the image dimensions")
    if spectral_confidence.shape != image_rgb.shape[:2]:
        raise ValueError("Spectral confidence map does not match the input image size")
    return corrected_rgb, spectral_confidence


def fuse_detections_with_spectral(
    masks: Optional[np.ndarray],
    boxes: Optional[np.ndarray],
    scores: Optional[np.ndarray],
    spectral_confidence: np.ndarray,
    min_confidence: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Rescore model masks with their mean spectral support and filter by confidence."""
    height, width = spectral_confidence.shape
    empty_masks = np.empty((0, height, width), dtype=np.uint8)
    empty_boxes = np.empty((0, 4), dtype=np.float32)
    empty_scores = np.empty((0,), dtype=np.float32)
    if masks is None or len(masks) == 0:
        return empty_masks, empty_boxes, empty_scores, empty_scores.copy()
    if boxes is None or scores is None:
        raise ValueError("Boxes and scores are required when masks are provided")

    masks_array = np.asarray(masks)
    if masks_array.ndim == 2:
        masks_array = masks_array[np.newaxis, ...]
    boxes_array = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    scores_array = np.asarray(scores, dtype=np.float32).reshape(-1)
    if len(masks_array) != len(boxes_array) or len(masks_array) != len(scores_array):
        raise ValueError("Masks, boxes, and scores must contain the same number of detections")

    kept_masks = []
    kept_boxes = []
    fused_scores = []
    support_scores = []
    for mask, box, model_score in zip(masks_array, boxes_array, scores_array):
        binary_mask = np.squeeze(mask) > 0
        if binary_mask.shape != (height, width):
            raise ValueError(
                f"Detection mask shape {binary_mask.shape} does not match "
                f"spectral map shape {(height, width)}"
            )
        if not np.isfinite(model_score):
            raise ValueError("Model confidence scores must be finite")

        support = (
            float(spectral_confidence[binary_mask].mean())
            if binary_mask.any()
            else 0.0
        )
        fused_score = (
            MODEL_CONFIDENCE_WEIGHT * float(model_score)
            + SPECTRAL_CONFIDENCE_WEIGHT * support
        )
        if fused_score < min_confidence:
            continue

        kept_masks.append(binary_mask.astype(np.uint8))
        kept_boxes.append(box)
        fused_scores.append(fused_score)
        support_scores.append(support)

    if not kept_masks:
        return empty_masks, empty_boxes, empty_scores, empty_scores.copy()
    return (
        np.stack(kept_masks),
        np.asarray(kept_boxes, dtype=np.float32),
        np.asarray(fused_scores, dtype=np.float32),
        np.asarray(support_scores, dtype=np.float32),
    )


def spectral_fusion_metadata(support_scores: np.ndarray) -> dict:
    support_scores = np.asarray(support_scores, dtype=np.float32)
    return {
        "enabled": True,
        "source": "Data Analysis/spectral_analysis.py:run_pipeline",
        "method": "weighted model-confidence and per-mask spectral-confidence fusion",
        "model_confidence_weight": MODEL_CONFIDENCE_WEIGHT,
        "spectral_confidence_weight": SPECTRAL_CONFIDENCE_WEIGHT,
        "detection_support_scores": np.round(support_scores, 3).tolist(),
        "mean_detection_support": (
            round(float(support_scores.mean()), 3) if support_scores.size else None
        ),
    }
