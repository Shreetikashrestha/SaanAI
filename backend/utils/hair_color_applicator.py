"""
Apply a selected hair colour to the hair region using CIELAB colour transfer.

Pipeline:
1. Segment hair region with SegFormer (hair_segmentor.py)
2. Convert target hex → CIELAB
3. Shift the hair region's chrominance (a*, b*) toward target
4. Blend result back with Poisson seamless cloning
"""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

from utils.hair_segmentor import get_hair_segmentor
from utils.image_processor import pil_to_numpy_rgb, numpy_to_pil


def hex_to_bgr(hex_color: str) -> tuple[int, int, int]:
    hex_color = hex_color.lstrip("#")
    r, g, b = int(hex_color[0:2], 16), int(hex_color[2:4], 16), int(hex_color[4:6], 16)
    return (b, g, r)


def hex_to_lab(hex_color: str) -> tuple[float, float, float]:
    bgr = np.uint8([[list(hex_to_bgr(hex_color))]])
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2Lab)[0][0]
    return float(lab[0]), float(lab[1]), float(lab[2])


from config import config
import base64
from io import BytesIO

def apply_hair_color(
    pil_image: Image.Image,
    target_hex: str,
    intensity: float = 0.85,
) -> Image.Image:
    """
    Tries to apply the new hair colour using Google Gemini (multimodal image generation)
    if GEMINI_API_KEY is configured. Otherwise, falls back to the local OpenCV/SegFormer method.
    """
    if config.GEMINI_API_KEY:
        try:
            # Reverse lookup for color name
            color_name = "custom color"
            for name, hex_val in config.HAIR_COLOR_PALETTE.items():
                if hex_val.lower() == target_hex.lower():
                    color_name = name
                    break

            from google import genai
            from google.genai import types

            client = genai.Client(
                api_key=config.GEMINI_API_KEY,
                http_options={"api_version": "v1alpha"},
            )

            buf = BytesIO()
            pil_image.convert("RGB").save(buf, format="JPEG", quality=92)
            img_bytes = buf.getvalue()

            prompt = (
                f"You are an expert photo editor. Change the hair color of the woman in this photo "
                f"to the color '{color_name}' (hex code: {target_hex}). "
                f"Preserve her face, skin, expression, make-up, clothing, and background exactly. "
                f"Only change the hair color. Make it look natural, vibrant, and photorealistic."
            )

            models = [
                "gemini-2.5-flash-image",
                "gemini-3.1-flash-image",
                "gemini-3-pro-image",
            ]

            for model_id in models:
                try:
                    response = client.models.generate_content(
                        model=model_id,
                        contents=[
                            types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg"),
                            prompt,
                        ],
                        config=types.GenerateContentConfig(
                            response_modalities=["IMAGE", "TEXT"],
                            temperature=0.4,
                        ),
                    )
                    for part in response.candidates[0].content.parts:
                        if part.inline_data and part.inline_data.mime_type.startswith("image/"):
                            raw = part.inline_data.data
                            if isinstance(raw, str):
                                raw = base64.b64decode(raw)
                            print(f"[GeminiHairColor] Successfully applied color using {model_id}.")
                            return Image.open(BytesIO(raw)).convert("RGB")
                except Exception as e:
                    err_str = str(e)
                    # Quota exhausted — skip all remaining models immediately
                    if "RESOURCE_EXHAUSTED" in err_str or "429" in err_str:
                        print(f"[GeminiHairColor] Quota exhausted, falling back to local method.")
                        break
                    print(f"[GeminiHairColor] model {model_id} failed: {e}")
                    continue
        except Exception as e:
            print(f"[GeminiHairColor] Failed to initialize or run Gemini: {e}. Falling back to local method.")

    return _apply_hair_color_local(pil_image, target_hex, intensity)


def _apply_hair_color_local(
    pil_image: Image.Image,
    target_hex: str,
    intensity: float = 0.85,
) -> Image.Image:
    """
    Local fallback using SegFormer hair segmentation and CIELAB color shifting.
    """
    img_rgb = pil_to_numpy_rgb(pil_image)
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

    # ── Segment hair ──────────────────────────────────────────────────────────
    segmentor = get_hair_segmentor()
    hair_mask = segmentor.get_hair_mask(pil_image)          # uint8 0/255
    soft_mask = segmentor.get_hair_mask_soft(pil_image, blur_radius=21)  # float 0-1

    if hair_mask.sum() == 0:
        return pil_image  # no hair detected, return original

    # ── Colour transfer in CIELAB ─────────────────────────────────────────────
    img_lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2Lab).astype(np.float32)
    target_L, target_a, target_b = hex_to_lab(target_hex)

    # Extract hair pixels
    hair_pixels = img_lab[hair_mask > 127]
    src_a_mean = float(np.mean(hair_pixels[:, 1]))
    src_b_mean = float(np.mean(hair_pixels[:, 2]))
    src_L_mean = float(np.mean(hair_pixels[:, 0]))

    # Compute per-pixel shift (preserve relative luminance variation)
    result_lab = img_lab.copy()

    # Shift a* and b* channels toward target
    da = (target_a - src_a_mean) * intensity
    db = (target_b - src_b_mean) * intensity

    # For L channel: blend toward target luminance at lower intensity (preserve natural depth)
    dL = (target_L - src_L_mean) * (intensity * 0.4)

    result_lab[:, :, 0] = np.clip(img_lab[:, :, 0] + dL * (soft_mask), 0, 255)
    result_lab[:, :, 1] = np.clip(img_lab[:, :, 1] + da * (soft_mask), 0, 255)
    result_lab[:, :, 2] = np.clip(img_lab[:, :, 2] + db * (soft_mask), 0, 255)

    result_bgr = cv2.cvtColor(result_lab.astype(np.uint8), cv2.COLOR_Lab2BGR)

    # ── Blend original + recoloured using soft mask ───────────────────────────
    soft_3ch = np.stack([soft_mask, soft_mask, soft_mask], axis=-1)
    blended = (result_bgr.astype(np.float32) * soft_3ch +
               img_bgr.astype(np.float32) * (1.0 - soft_3ch)).astype(np.uint8)

    # ── Optional: Poisson seamless cloning for natural skin boundary ──────────
    blended = _poisson_blend(img_bgr, blended, hair_mask)

    result_rgb = cv2.cvtColor(blended, cv2.COLOR_BGR2RGB)
    return numpy_to_pil(result_rgb)


def _poisson_blend(
    dst: np.ndarray,        # original BGR
    src: np.ndarray,        # recoloured BGR
    mask: np.ndarray,       # uint8 hair mask
) -> np.ndarray:
    """Apply Poisson seamless cloning only over the hair region."""
    try:
        # Poisson cloning needs a solid white mask
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        eroded_mask = cv2.erode(mask, kernel, iterations=2)
        if eroded_mask.sum() == 0:
            return src

        # Find centre of mass of hair region for cloning anchor
        M = cv2.moments(eroded_mask)
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])
        result = cv2.seamlessClone(src, dst, eroded_mask, (cx, cy), cv2.NORMAL_CLONE)
        return result
    except Exception:
        # If Poisson cloning fails (e.g. mask near border), return the blended image
        return src
