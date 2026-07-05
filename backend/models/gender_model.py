"""
Gender classification using CLIP zero-shot image classification.
Model: openai/clip-vit-base-patch32 — fully public, no token required.

CLIP compares the face image against text prompts:
  "a photo of a woman's face" vs "a photo of a man's face"
and picks the higher-scoring label.
"""

from __future__ import annotations

import torch
from PIL import Image
from transformers import pipeline as hf_pipeline


class GenderClassifier:
    MODEL_ID = "openai/clip-vit-base-patch32"
    LABELS   = ["a photo of a woman's face", "a photo of a man's face"]

    def __init__(self):
        device = 0 if torch.cuda.is_available() else -1
        print(f"[Gender] Loading {self.MODEL_ID} on {'GPU' if device == 0 else 'CPU'} …")
        self._pipe = hf_pipeline(
            "zero-shot-image-classification",
            model=self.MODEL_ID,
            device=device,
        )
        print("[Gender] Ready.")

    def predict(self, pil_image: Image.Image) -> dict:
        results = self._pipe(pil_image.convert("RGB"), candidate_labels=self.LABELS)
        # results: [{"label": "...", "score": float}, ...]  sorted by score desc
        best = results[0]
        gender = "Female" if "woman" in best["label"] else "Male"
        return {
            "gender":     gender,
            "confidence": round(float(best["score"]), 4),
        }


_instance: GenderClassifier | None = None


def get_gender_classifier() -> GenderClassifier:
    global _instance
    if _instance is None:
        _instance = GenderClassifier()
    return _instance
