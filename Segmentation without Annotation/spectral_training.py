"""Pseudo-label dataset preparation shared by the spectral SAM trainers."""

from __future__ import annotations

import json
import random
import shutil
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from PIL import Image


SEGMENTATION_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SEGMENTATION_DIR.parent
DEFAULT_IMAGE_DIR = PROJECT_ROOT / "Data Analytics" / "Google_MapStaticAPI" / "images"
DEFAULT_CSV_PATH = PROJECT_ROOT / "Data Analytics" / "EI_train_data(Sheet1).csv"
DEFAULT_DATASET_DIR = SEGMENTATION_DIR / "spectral_training_data"
VAL_SPLIT = 0.2
RANDOM_SEED = 42


def generate_solar_pseudo_masks(image_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mirror MaskRCNN_Spectral's HSV/Canny pseudo-mask generation."""
    image_rgb = np.asarray(image_rgb)
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError("Pseudo-mask generation requires a three-channel RGB image")

    hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)
    blue_mask = cv2.inRange(hsv, np.array([90, 40, 40]), np.array([130, 255, 255]))
    black_mask = cv2.inRange(hsv, np.array([0, 0, 0]), np.array([180, 255, 70]))
    color_mask = cv2.bitwise_or(blue_mask, black_mask)
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    combined = cv2.bitwise_and(color_mask, edges)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel)
    combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    masks = []
    boxes = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if not 50 <= area <= 5000:
            continue
        x, y, width, height = cv2.boundingRect(contour)
        aspect_ratio = width / height if height else 0
        hull_area = cv2.contourArea(cv2.convexHull(contour))
        solidity = area / hull_area if hull_area else 0
        if not 0.3 <= aspect_ratio <= 3.0 or solidity < 0.6:
            continue

        mask = np.zeros(image_rgb.shape[:2], dtype=np.uint8)
        cv2.drawContours(mask, [contour], -1, 1, -1)
        masks.append(mask)
        boxes.append([x, y, x + width, y + height])

    if not masks:
        return (
            np.empty((0, *image_rgb.shape[:2]), dtype=np.uint8),
            np.empty((0, 4), dtype=np.float32),
        )
    return np.stack(masks), np.asarray(boxes, dtype=np.float32)


def _resolve_image(image_dir: Path, sample_id: str) -> Path | None:
    sample_id = str(sample_id).zfill(4)
    patterns = [f"{sample_id}.png", f"{sample_id}_1.png"]
    try:
        patterns.append(f"{float(sample_id)}_1.0.png")
    except ValueError:
        pass
    for filename in patterns:
        candidate = image_dir / filename
        if candidate.is_file():
            return candidate
    return None


def _polygon_from_mask(mask: np.ndarray, width: int, height: int) -> list[str] | None:
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if len(contour) < 3:
        return None
    epsilon = 0.005 * cv2.arcLength(contour, True)
    polygon = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2)
    if len(polygon) < 3:
        return None
    values = []
    for x, y in polygon:
        values.extend((f"{np.clip(x / width, 0, 1):.6f}", f"{np.clip(y / height, 0, 1):.6f}"))
    return ["0", *values]


def prepare_spectral_training_dataset(
    *,
    image_dir: Path = DEFAULT_IMAGE_DIR,
    csv_path: Path = DEFAULT_CSV_PATH,
    dataset_dir: Path | None = None,
    limit: int | None = None,
) -> Path:
    """Create YOLO polygons and cached instance masks/boxes for both trainers."""
    image_dir = Path(image_dir)
    csv_path = Path(csv_path)
    if not image_dir.is_dir():
        raise FileNotFoundError(f"Image directory not found: {image_dir}")
    if not csv_path.is_file():
        raise FileNotFoundError(f"Training CSV not found: {csv_path}")
    if limit is not None and limit < 1:
        raise ValueError("limit must be a positive integer")

    if dataset_dir is None:
        dataset_dir = DEFAULT_DATASET_DIR / (f"limit_{limit}" if limit else "full")
    dataset_dir = Path(dataset_dir)

    frame = pd.read_csv(csv_path, dtype={"sampleid": str})
    required_columns = {"sampleid", "has_solar"}
    if not required_columns.issubset(frame.columns):
        raise ValueError(f"Training CSV must contain columns: {sorted(required_columns)}")
    if limit is not None:
        frame = frame.head(limit)

    records: list[dict[str, Any]] = []
    missing = []
    for _, row in frame.iterrows():
        source = _resolve_image(image_dir, row["sampleid"])
        if source is None:
            missing.append(str(row["sampleid"]))
            continue
        try:
            has_solar = int(float(row["has_solar"]))
        except (TypeError, ValueError) as error:
            raise ValueError(f"Invalid has_solar value for sample {row['sampleid']!r}") from error
        if has_solar not in (0, 1):
            raise ValueError(f"has_solar must be 0 or 1 for sample {row['sampleid']!r}")
        records.append(
            {
                "sample_id": str(row["sampleid"]).zfill(4),
                "source": source,
                "has_solar": has_solar,
            }
        )

    if len(records) < 2:
        raise ValueError(f"Need at least two matching images to split data; found {len(records)}")
    if missing:
        print(f"Skipped {len(missing)} CSV rows without a matching image")

    indices = list(range(len(records)))
    random.Random(RANDOM_SEED).shuffle(indices)
    val_count = max(1, round(len(indices) * VAL_SPLIT))
    validation_indices = set(indices[:val_count])
    for index, record in enumerate(records):
        record["split"] = "val" if index in validation_indices else "train"

    for split in ("train", "val"):
        (dataset_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (dataset_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
        (dataset_dir / "annotations" / split).mkdir(parents=True, exist_ok=True)

    manifest = []
    instance_total = 0
    train_instance_total = 0
    for record in records:
        split = record["split"]
        source: Path = record["source"]
        stem = source.stem
        image_target = dataset_dir / "images" / split / source.name
        if source.resolve() != image_target.resolve():
            shutil.copy2(source, image_target)

        with Image.open(source) as image:
            image_rgb = np.asarray(image.convert("RGB"))
        height, width = image_rgb.shape[:2]
        if record["has_solar"]:
            masks, boxes = generate_solar_pseudo_masks(image_rgb)
        else:
            masks = np.empty((0, height, width), dtype=np.uint8)
            boxes = np.empty((0, 4), dtype=np.float32)
        instance_total += len(masks)
        if split == "train":
            train_instance_total += len(masks)
        annotation_path = dataset_dir / "annotations" / split / f"{stem}.npz"
        np.savez_compressed(annotation_path, masks=masks, boxes=boxes)

        label_path = dataset_dir / "labels" / split / f"{stem}.txt"
        lines = []
        for mask in masks:
            polygon = _polygon_from_mask(mask, width, height)
            if polygon is not None:
                lines.append(" ".join(polygon))
        label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        manifest.append(
            {
                "sample_id": record["sample_id"],
                "file_name": source.name,
                "split": split,
                "has_solar": record["has_solar"],
                "pseudo_instances": len(masks),
                "annotation_path": str(annotation_path.relative_to(dataset_dir)),
            }
        )

    if instance_total == 0:
        raise ValueError(
            "The HSV/Canny heuristic generated no pseudo instances. "
            "Check the image colors and MaskRCNN_Spectral pseudo-mask thresholds."
        )
    if train_instance_total == 0:
        raise ValueError("The training split has no pseudo instances; use a larger dataset or another split.")

    yaml_text = (
        f"path: {json.dumps(str(dataset_dir.resolve()))}\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n"
        "  0: solar_panel\n"
    )
    (dataset_dir / "data.yaml").write_text(yaml_text, encoding="utf-8")
    (dataset_dir / "manifest.json").write_text(
        json.dumps(
            {
                "pseudo_label_method": "MaskRCNN_Spectral HSV/Canny contour heuristic",
                "random_seed": RANDOM_SEED,
                "validation_fraction": VAL_SPLIT,
                "images": manifest,
                "pseudo_instance_count": instance_total,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        f"Prepared {len(records)} images ({instance_total} pseudo instances) at {dataset_dir}"
    )
    return dataset_dir
