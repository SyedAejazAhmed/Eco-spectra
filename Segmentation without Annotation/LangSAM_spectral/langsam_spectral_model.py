"""Transformers-based LangSAM adapter for the fine-tuned detector checkpoints."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import (
    GroundingDinoForObjectDetection,
    GroundingDinoProcessor,
    SamModel,
    SamProcessor,
)


class FineTunedLangSAM:
    """Provide the ``predict(image, text)`` interface used by the detector."""

    def __init__(self, checkpoint_dir: Path, device: str | torch.device = "cpu"):
        checkpoint_dir = Path(checkpoint_dir)
        grounding_dir = checkpoint_dir / "grounding_dino"
        sam_dir = checkpoint_dir / "sam"
        for model_dir in (grounding_dir, sam_dir):
            if not (model_dir / "config.json").is_file():
                raise FileNotFoundError(f"Fine-tuned model config is missing: {model_dir}")

        self.device = torch.device(device)
        self.grounding_processor = GroundingDinoProcessor.from_pretrained(grounding_dir)
        self.grounding_model = GroundingDinoForObjectDetection.from_pretrained(grounding_dir)
        self.sam_processor = SamProcessor.from_pretrained(sam_dir)
        self.sam_model = SamModel.from_pretrained(sam_dir)
        self.grounding_model.to(self.device).eval()
        self.sam_model.to(self.device).eval()

    @torch.inference_mode()
    def predict(self, image: Image.Image, text: str):
        image = image.convert("RGB")
        width, height = image.size
        prompt = text.strip().rstrip(".")
        if not prompt:
            raise ValueError("Text prompt must not be empty")

        grounding_inputs = self.grounding_processor(
            images=image,
            text=[[prompt]],
            return_tensors="pt",
        )
        grounding_inputs = grounding_inputs.to(self.device)
        grounding_outputs = self.grounding_model(**grounding_inputs)
        detections = self.grounding_processor.post_process_grounded_object_detection(
            grounding_outputs,
            input_ids=grounding_inputs["input_ids"],
            threshold=0.15,
            text_threshold=0.15,
            target_sizes=[(height, width)],
            text_labels=[[prompt]],
        )[0]
        boxes = detections["boxes"]
        scores = detections["scores"]
        if boxes.numel() == 0:
            return (
                torch.empty((0, height, width), dtype=torch.uint8),
                boxes.reshape(0, 4),
                [],
                scores,
            )

        sam_inputs = self.sam_processor(
            images=image,
            input_boxes=[boxes.detach().cpu().tolist()],
            return_tensors="pt",
        )
        original_sizes = sam_inputs["original_sizes"]
        reshaped_input_sizes = sam_inputs["reshaped_input_sizes"]
        model_inputs = {
            key: value.to(self.device)
            for key, value in sam_inputs.items()
            if key in {"pixel_values", "input_boxes"}
        }
        sam_outputs = self.sam_model(**model_inputs, multimask_output=False)
        low_res_masks = sam_outputs.pred_masks[:, :, 0]
        masks = self.sam_processor.image_processor.post_process_masks(
            low_res_masks,
            original_sizes,
            reshaped_input_sizes,
            binarize=True,
        )[0]
        phrases = detections.get("text_labels", [prompt] * len(scores))
        return masks.to(dtype=torch.uint8), boxes, phrases, scores
