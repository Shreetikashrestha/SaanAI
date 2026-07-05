"""
Hair segmentation using SegFormer trained on the face-parsing task.
Model: jonathandinu/face-parsing (HuggingFace)

Label map (relevant):
  0  = background
  10 = hair
  17 = hat / headwear (treated as part of hair region)
"""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image
from transformers import SegformerImageProcessor, SegformerForSemanticSegmentation
import cv2


HAIR_LABEL = 10


class HairSegmentor:
    MODEL_ID = "jonathandinu/face-parsing"

    def __init__(self):
        print(f"[HairSegmentor] Loading {self.MODEL_ID} …")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = SegformerImageProcessor.from_pretrained(self.MODEL_ID)
        self.model = SegformerForSemanticSegmentation.from_pretrained(self.MODEL_ID).to(self.device)
        self.model.eval()
        print("[HairSegmentor] Ready.")

    def get_hair_mask(self, pil_image: Image.Image) -> np.ndarray:
        """
        Returns a uint8 mask (0 or 255) the same size as *pil_image*.
        255 = hair, 0 = not hair.
        """
        orig_w, orig_h = pil_image.size

        inputs = self.processor(images=pil_image, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.model(**inputs)

        # Upsample logits to original image size
        logits = outputs.logits  # (1, num_classes, H/4, W/4)
        upsampled = torch.nn.functional.interpolate(
            logits,
            size=(orig_h, orig_w),
            mode="bilinear",
            align_corners=False,
        )
        seg = upsampled.argmax(dim=1).squeeze().cpu().numpy()  # (H, W)

        hair_mask = (seg == HAIR_LABEL).astype(np.uint8) * 255

        # Morphological cleanup
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        hair_mask = cv2.morphologyEx(hair_mask, cv2.MORPH_CLOSE, kernel)
        hair_mask = cv2.morphologyEx(hair_mask, cv2.MORPH_OPEN, kernel)

        return hair_mask

    def get_hair_mask_soft(self, pil_image: Image.Image, blur_radius: int = 15) -> np.ndarray:
        """Returns a float32 mask [0, 1] with Gaussian blur for soft blending."""
        hard_mask = self.get_hair_mask(pil_image).astype(np.float32) / 255.0
        blurred = cv2.GaussianBlur(hard_mask, (blur_radius | 1, blur_radius | 1), 0)
        return blurred


_instance: HairSegmentor | None = None


def get_hair_segmentor() -> HairSegmentor:
    global _instance
    if _instance is None:
        _instance = HairSegmentor()
    return _instance
