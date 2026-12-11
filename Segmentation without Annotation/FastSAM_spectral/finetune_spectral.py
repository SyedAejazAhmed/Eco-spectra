"""Fine-tune FastSAM on MaskRCNN_Spectral-style pseudo segmentation labels."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path
import sys


BASE_DIR = Path(__file__).resolve().parent
SEGMENTATION_DIR = BASE_DIR.parent
if str(SEGMENTATION_DIR) not in sys.path:
    sys.path.insert(0, str(SEGMENTATION_DIR))

from spectral_training import prepare_spectral_training_dataset

BASE_CHECKPOINT = BASE_DIR / "FastSAM-x.pt"
FINETUNED_CHECKPOINT = BASE_DIR / "finetuned_model" / "weights" / "best.pt"


def validate_checkpoint(checkpoint: Path) -> None:
    if not checkpoint.is_file():
        raise FileNotFoundError(f"FastSAM weights not found: {checkpoint}")
    with checkpoint.open("rb") as model_file:
        header = model_file.read(128)
    if header.startswith(b"version https://git-lfs.github.com/spec/v1"):
        raise RuntimeError(
            f"FastSAM weights are still a Git LFS pointer: {checkpoint}\n"
            "Hydrate the checkpoint yourself, then rerun this command."
        )
    if checkpoint.stat().st_size < 1_000_000:
        raise RuntimeError(f"FastSAM checkpoint is unexpectedly small: {checkpoint}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="0", help="Ultralytics device, e.g. 0 or cpu")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, help="Prepare a small initial subset for a smoke run")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--run-name", default="fastsam_spectral")
    parser.add_argument("--checkpoint", type=Path, default=BASE_CHECKPOINT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.imgsz < 32 or args.workers < 0:
        raise ValueError("epochs, batch-size, and imgsz must be positive; workers cannot be negative")
    if not args.run_name or Path(args.run_name).name != args.run_name:
        raise ValueError("run-name must be a non-empty directory name")

    dataset_dir = prepare_spectral_training_dataset(limit=args.limit)
    if args.prepare_only:
        print(f"Dataset ready. Ultralytics data config: {dataset_dir / 'data.yaml'}")
        return

    validate_checkpoint(args.checkpoint)
    if FINETUNED_CHECKPOINT.exists():
        raise FileExistsError(
            f"Fine-tuned checkpoint already exists: {FINETUNED_CHECKPOINT}. "
            "Preserve it and train with a new output workflow before replacing it."
        )
    from ultralytics import YOLO

    model = YOLO(str(args.checkpoint), task="segment")
    run_dir = BASE_DIR / "training_runs" / args.run_name
    model.train(
        data=str(dataset_dir / "data.yaml"),
        epochs=args.epochs,
        batch=args.batch_size,
        imgsz=args.imgsz,
        device=args.device,
        workers=args.workers,
        project=str(BASE_DIR / "training_runs"),
        name=args.run_name,
    )

    best_checkpoint = run_dir / "weights" / "best.pt"
    if not best_checkpoint.is_file():
        raise FileNotFoundError(f"Ultralytics did not produce the expected checkpoint: {best_checkpoint}")
    FINETUNED_CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_checkpoint, FINETUNED_CHECKPOINT)
    print(f"Fine-tuned FastSAM weights saved to: {FINETUNED_CHECKPOINT}")


if __name__ == "__main__":
    main()
