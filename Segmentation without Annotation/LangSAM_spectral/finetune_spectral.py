"""Fine-tune GroundingDINO and SAM on MaskRCNN_Spectral pseudo labels."""

from __future__ import annotations

import argparse
import json
import random
from contextlib import nullcontext
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import (
    GroundingDinoForObjectDetection,
    GroundingDinoProcessor,
    SamModel,
    SamProcessor,
)


BASE_DIR = Path(__file__).resolve().parent
SEGMENTATION_DIR = BASE_DIR.parent
if str(SEGMENTATION_DIR) not in sys.path:
    sys.path.insert(0, str(SEGMENTATION_DIR))

from spectral_training import prepare_spectral_training_dataset

DEFAULT_GROUNDING_MODEL = "IDEA-Research/grounding-dino-tiny"
DEFAULT_SAM_MODEL = "facebook/sam-vit-base"
DEFAULT_OUTPUT_DIR = BASE_DIR / "finetuned_model"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--sam-learning-rate", type=float, default=1e-5)
    parser.add_argument("--device", default="auto", help="auto, cuda, or cpu")
    parser.add_argument("--limit", type=int, help="Prepare a small initial subset for a smoke run")
    parser.add_argument("--sam-max-boxes", type=int, default=8)
    parser.add_argument("--grounding-model", default=DEFAULT_GROUNDING_MODEL)
    parser.add_argument("--sam-model", default=DEFAULT_SAM_MODEL)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--prepare-only", action="store_true")
    return parser.parse_args()


def _device_from_arg(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but PyTorch reports that CUDA is unavailable")
    return device


def _amp_context(device: torch.device):
    if device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()


def _scaler(device: torch.device):
    return torch.amp.GradScaler("cuda", enabled=device.type == "cuda")


def _load_records(dataset_dir: Path) -> list[dict]:
    manifest_path = dataset_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Dataset manifest not found: {manifest_path}")
    return json.loads(manifest_path.read_text(encoding="utf-8"))["images"]


def _grounding_inputs(
    processor, image: Image.Image, record: dict, dataset_dir: Path, device: torch.device
):
    inputs = processor(images=image, text=[["solar panel"]], return_tensors="pt").to(device)
    with np.load(dataset_dir / record["annotation_path"]) as annotation:
        boxes = np.asarray(annotation["boxes"], dtype=np.float32)
    width, height = image.size
    if len(boxes):
        x1, y1, x2, y2 = boxes.T
        boxes = np.stack(
            ((x1 + x2) / (2 * width), (y1 + y2) / (2 * height),
             (x2 - x1) / width, (y2 - y1) / height),
            axis=1,
        )
    targets = [
        {
            "class_labels": torch.zeros(len(boxes), dtype=torch.long, device=device),
            "boxes": torch.as_tensor(boxes, dtype=torch.float32, device=device).reshape(-1, 4),
        }
    ]
    return inputs, targets


def _sam_loss(
    model,
    processor,
    image: Image.Image,
    record: dict,
    device: torch.device,
    max_boxes: int,
):
    annotation_path = Path(record["annotation_path"])
    with np.load(annotation_path) as annotation:
        masks = np.asarray(annotation["masks"], dtype=np.uint8)
        boxes = np.asarray(annotation["boxes"], dtype=np.float32)
    if not len(masks):
        return None

    areas = masks.reshape(len(masks), -1).sum(axis=1)
    selected = np.argsort(areas, kind="stable")[-max_boxes:]
    masks = masks[selected]
    boxes = boxes[selected].tolist()
    inputs = processor(images=image, input_boxes=[boxes], return_tensors="pt")
    original_sizes = inputs["original_sizes"]
    reshaped_input_sizes = inputs["reshaped_input_sizes"]
    model_inputs = {
        key: value.to(device)
        for key, value in inputs.items()
        if key in {"pixel_values", "input_boxes"}
    }

    output = model(**model_inputs, multimask_output=False)
    predictions = output.pred_masks
    if predictions.ndim == 5:
        predictions = predictions[:, :, 0]
    if predictions.ndim != 4 or predictions.shape[0] != 1:
        raise RuntimeError(f"Unexpected SAM mask output shape: {tuple(predictions.shape)}")
    predictions = predictions[0]
    targets = torch.as_tensor(masks, dtype=torch.float32, device=device).unsqueeze(1)
    targets = F.interpolate(targets, size=predictions.shape[-2:], mode="nearest").squeeze(1)
    if len(predictions) != len(targets):
        raise RuntimeError(
            f"SAM returned {len(predictions)} masks for {len(targets)} pseudo instances"
        )
    predictions = predictions.float()
    targets = targets.float()
    bce = F.binary_cross_entropy_with_logits(predictions, targets)
    probabilities = predictions.sigmoid()
    dice = 1 - (
        2 * (probabilities * targets).sum(dim=(1, 2)) + 1
    ) / (probabilities.sum(dim=(1, 2)) + targets.sum(dim=(1, 2)) + 1)
    return bce + dice.mean()


def _train_grounding_epoch(model, processor, records, dataset_dir, device, optimizer, scaler, epoch):
    is_training = optimizer is not None
    model.train(is_training)
    ordered = [record for record in records if record["split"] == ("train" if is_training else "val")]
    if is_training:
        random.Random(42 + epoch).shuffle(ordered)
    losses = []
    for record in ordered:
        image_path = dataset_dir / "images" / record["split"] / record["file_name"]
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        inputs, targets = _grounding_inputs(processor, image, record, dataset_dir, device)
        if is_training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(is_training), _amp_context(device):
            output = model(**inputs, labels=targets)
            loss = output.loss
        if loss is None or not torch.isfinite(loss):
            raise RuntimeError(f"GroundingDINO produced an invalid loss for {record['file_name']}")
        if is_training:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        losses.append(float(loss.detach().cpu()))
    if not losses:
        raise ValueError(f"No {('training' if is_training else 'validation')} samples for GroundingDINO")
    return float(np.mean(losses))


def _train_sam_epoch(
    model, processor, records, dataset_dir, device, optimizer, scaler, epoch, max_boxes
) -> float | None:
    is_training = optimizer is not None
    model.train(is_training)
    ordered = [
        record for record in records
        if record["split"] == ("train" if is_training else "val") and record["pseudo_instances"] > 0
    ]
    if is_training:
        random.Random(84 + epoch).shuffle(ordered)
    losses = []
    for record in ordered:
        image_path = dataset_dir / "images" / record["split"] / record["file_name"]
        annotation_path = dataset_dir / record["annotation_path"]
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        if is_training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(is_training), _amp_context(device):
            loss = _sam_loss(
                model,
                processor,
                image,
                {**record, "annotation_path": annotation_path},
                device,
                max_boxes,
            )
        if loss is None or not torch.isfinite(loss):
            raise RuntimeError(f"SAM produced an invalid loss for {record['file_name']}")
        if is_training:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        losses.append(float(loss.detach().cpu()))
    if not losses:
        if is_training:
            raise ValueError("No pseudo-mask instances available to fine-tune SAM")
        return None
    return float(np.mean(losses))


def main() -> None:
    args = parse_args()
    if args.epochs < 1 or args.learning_rate <= 0 or args.sam_learning_rate <= 0:
        raise ValueError("epochs and learning rates must be positive")
    if args.sam_max_boxes < 1:
        raise ValueError("sam-max-boxes must be positive")

    dataset_dir = prepare_spectral_training_dataset(limit=args.limit)
    if args.prepare_only:
        print(f"Dataset ready. Manifest: {dataset_dir / 'manifest.json'}")
        return
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(
            f"Output directory is not empty: {args.output_dir}. "
            "Choose a new --output-dir to preserve existing checkpoints."
        )

    device = _device_from_arg(args.device)
    print(f"Fine-tuning GroundingDINO and SAM on {device}")
    records = _load_records(dataset_dir)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    grounding_processor = GroundingDinoProcessor.from_pretrained(args.grounding_model)
    grounding_model = GroundingDinoForObjectDetection.from_pretrained(args.grounding_model).to(device)
    grounding_optimizer = torch.optim.AdamW(grounding_model.parameters(), lr=args.learning_rate)
    grounding_scaler = _scaler(device)

    for epoch in range(args.epochs):
        grounding_train_loss = _train_grounding_epoch(
            grounding_model, grounding_processor, records, dataset_dir, device,
            grounding_optimizer, grounding_scaler, epoch,
        )
        grounding_val_loss = _train_grounding_epoch(
            grounding_model, grounding_processor, records, dataset_dir, device, None, grounding_scaler, epoch,
        )
        print(
            f"GroundingDINO epoch {epoch + 1}/{args.epochs} | "
            f"train/val={grounding_train_loss:.4f}/{grounding_val_loss:.4f}"
        )

    grounding_dir = args.output_dir / "grounding_dino"
    grounding_model.save_pretrained(grounding_dir)
    grounding_processor.save_pretrained(grounding_dir)
    del grounding_optimizer, grounding_scaler, grounding_model, grounding_processor
    if device.type == "cuda":
        torch.cuda.empty_cache()

    sam_processor = SamProcessor.from_pretrained(args.sam_model)
    sam_model = SamModel.from_pretrained(args.sam_model).to(device)
    sam_optimizer = torch.optim.AdamW(sam_model.parameters(), lr=args.sam_learning_rate)
    sam_scaler = _scaler(device)
    for epoch in range(args.epochs):
        sam_train_loss = _train_sam_epoch(
            sam_model, sam_processor, records, dataset_dir, device, sam_optimizer, sam_scaler, epoch,
            args.sam_max_boxes,
        )
        sam_val_loss = _train_sam_epoch(
            sam_model, sam_processor, records, dataset_dir, device, None, sam_scaler, epoch,
            args.sam_max_boxes,
        )
        sam_val_text = f"{sam_val_loss:.4f}" if sam_val_loss is not None else "n/a"
        print(
            f"SAM epoch {epoch + 1}/{args.epochs} | "
            f"train/val={sam_train_loss:.4f}/{sam_val_text}"
        )

    sam_dir = args.output_dir / "sam"
    sam_model.save_pretrained(sam_dir)
    sam_processor.save_pretrained(sam_dir)
    (args.output_dir / "training_config.json").write_text(
        json.dumps(
            {
                "dataset_dir": str(dataset_dir),
                "grounding_model": args.grounding_model,
                "sam_model": args.sam_model,
                "epochs": args.epochs,
                "learning_rate": args.learning_rate,
                "sam_learning_rate": args.sam_learning_rate,
                "sam_max_boxes_per_image": args.sam_max_boxes,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Fine-tuned GroundingDINO and SAM saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
