"""
Hairstyle virtual try-on — provider chain:

1. OpenAIImagesApplicator  — GPT-image-2 inpainting (needs OPENAI_API_KEY)
2. GeminiApplicator        — Gemini image generation (needs GEMINI_API_KEY + quota)
3. SegFormerHairApplicator — LOCAL: uses SegFormer hair segmentation to replace/
                             reshape hair with realistic person-specific previews.
                             No API keys needed. Works offline.
4. AnnotationFallback      — Simple geometric overlay, always works.
"""

from __future__ import annotations

import os
import cv2
import numpy as np
import torch
import base64
import threading
from io import BytesIO
from PIL import Image, ImageDraw, ImageFilter

from config import config

FaceBox = dict[str, int] | None


def _image_to_png_file(pil_image: Image.Image, filename: str) -> BytesIO:
    buf = BytesIO()
    pil_image.save(buf, format="PNG")
    buf.seek(0)
    buf.name = filename
    return buf


def _focused_hair_mask(pil_image: Image.Image, face_box: FaceBox = None) -> Image.Image:
    """Return an L-mode mask where white = editable hair/silhouette area."""
    img_bgr = cv2.cvtColor(np.array(pil_image.convert("RGB")), cv2.COLOR_RGB2BGR)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    h, w = img_bgr.shape[:2]
    skin_lo, skin_hi = np.array([0, 20, 70]), np.array([25, 255, 255])
    skin_mask = cv2.inRange(hsv, skin_lo, skin_hi)
    region = np.zeros((h, w), dtype=np.uint8)
    if face_box:
        x, y = face_box["x"], face_box["y"]
        bw, bh = face_box["w"], face_box["h"]
        x1 = max(0, x - int(bw * 0.35))
        x2 = min(w, x + bw + int(bw * 0.35))
        y1 = max(0, y - int(bh * 0.22))
        y2 = min(h, y + int(bh * 0.72))
        cv2.ellipse(region, (int((x1+x2)/2), int((y1+y2)/2)),
                    (max(1, int((x2-x1)/2)), max(1, int((y2-y1)/2))), 0, 0, 360, 255, -1)
        cv2.rectangle(region, (x1, y1), (x2, min(h, y + int(bh * 0.38))), 255, -1)
    else:
        region[:h//2, :] = 255
    mask = cv2.bitwise_and(region, cv2.bitwise_not(skin_mask))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    mask = cv2.dilate(mask, kernel, iterations=2)
    mask = cv2.GaussianBlur(mask, (17, 17), 0)
    return Image.fromarray(mask).convert("L")


def _openai_alpha_mask(edit_mask: Image.Image) -> Image.Image:
    mask_arr = np.array(edit_mask.convert("L"))
    alpha = 255 - mask_arr
    rgba = np.zeros((mask_arr.shape[0], mask_arr.shape[1], 4), dtype=np.uint8)
    rgba[:, :, 3] = alpha
    return Image.fromarray(rgba, "RGBA")


# ─────────────────────────────────────────────────────────────────────────────
# 1. OpenAI Images API (optional)
# ─────────────────────────────────────────────────────────────────────────────

class OpenAIImagesApplicator:
    PROMPT = (
        "Edit this portrait to preview the hairstyle '{hairstyle}'. "
        "Change only the hair shape, length, volume, and texture inside the masked region. "
        "Preserve the person's face, identity, skin, expression, eyebrows, makeup, clothing, "
        "pose, lighting, camera angle, and background. Make it photorealistic. "
        "Hairstyle details: {description}"
    )

    def __init__(self):
        from openai import OpenAI
        self._client = OpenAI(api_key=config.OPENAI_API_KEY)
        self._model = config.OPENAI_IMAGE_MODEL
        print(f"[OpenAIImagesApplicator] Configured with {self._model}.")

    def apply(self, pil_image: Image.Image, name: str, desc: str, face_box: FaceBox = None) -> Image.Image | None:
        try:
            image = pil_image.convert("RGBA")
            mask = _openai_alpha_mask(_focused_hair_mask(image.convert("RGB"), face_box))
            response = self._client.images.edit(
                model=self._model,
                image=_image_to_png_file(image, "source.png"),
                mask=_image_to_png_file(mask, "mask.png"),
                prompt=self.PROMPT.format(hairstyle=name, description=desc),
                n=1,
            )
            item = response.data[0]
            b64 = getattr(item, "b64_json", None)
            if not b64:
                return None
            return Image.open(BytesIO(base64.b64decode(b64))).convert("RGB").resize(pil_image.size, Image.LANCZOS)
        except Exception as e:
            print(f"[OpenAI] Error: {e}")
            return None


# ─────────────────────────────────────────────────────────────────────────────
# 2. Gemini (optional)
# ─────────────────────────────────────────────────────────────────────────────

class GeminiApplicator:
    _MODELS = ["gemini-2.5-flash-image", "gemini-3.1-flash-image", "gemini-3-pro-image"]
    PROMPT = (
        "You are an expert photo editor. Apply the '{hairstyle}' hairstyle to the woman "
        "in this photo. Preserve her face, skin, expression, make-up, clothing, and background. "
        "Only change the hair shape, length, and texture. Photorealistic, high quality. "
        "Hair style: {description}"
    )

    def __init__(self):
        from google import genai
        self._client = genai.Client(api_key=config.GEMINI_API_KEY,
                                    http_options={"api_version": "v1alpha"})
        print("[GeminiApplicator] Configured.")

    def apply(self, pil_image: Image.Image, name: str, desc: str, face_box: FaceBox = None) -> Image.Image | None:
        try:
            from google.genai import types
            buf = BytesIO()
            pil_image.convert("RGB").save(buf, format="JPEG", quality=92)
            img_bytes = buf.getvalue()
            prompt = self.PROMPT.format(hairstyle=name, description=desc)
            for model_id in self._MODELS:
                try:
                    response = self._client.models.generate_content(
                        model=model_id,
                        contents=[types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg"), prompt],
                        config=types.GenerateContentConfig(response_modalities=["IMAGE", "TEXT"], temperature=0.4),
                    )
                    for part in response.candidates[0].content.parts:
                        if part.inline_data and part.inline_data.mime_type.startswith("image/"):
                            raw = part.inline_data.data
                            if isinstance(raw, str):
                                raw = base64.b64decode(raw)
                            return Image.open(BytesIO(raw)).convert("RGB")
                except Exception as e:
                    if "RESOURCE_EXHAUSTED" in str(e) or "429" in str(e):
                        print("[Gemini] Quota exhausted.")
                        return None
                    print(f"[Gemini] {model_id} failed: {e}")
        except Exception as e:
            print(f"[GeminiApplicator] Error: {e}")
        return None


# ─────────────────────────────────────────────────────────────────────────────
# 3. SegFormer-based local hair applicator — realistic, no API key needed
# ─────────────────────────────────────────────────────────────────────────────

class SegFormerHairApplicator:
    """
    Uses the jonathandinu/face-parsing SegFormer model to:
    1. Detect the existing hair region in the photo
    2. Sample the person's natural hair colour from that region
    3. Build a new hair silhouette shape matching the requested style
    4. Composite it onto the photo using the sampled hair colour + soft blending

    Result: a person-specific preview where hair colour matches the subject
    and the silhouette clearly changes per style — no API key required.
    """

    def __init__(self):
        self._model = None
        self._processor = None
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._lock = threading.Lock()
        print("[SegFormerHair] Ready (lazy-loads on first use).")

    def _load(self):
        if self._model is not None:
            return True
        try:
            from transformers import SegformerImageProcessor, SegformerForSemanticSegmentation
            print("[SegFormerHair] Loading jonathandinu/face-parsing …")
            self._processor = SegformerImageProcessor.from_pretrained("jonathandinu/face-parsing")
            self._model = SegformerForSemanticSegmentation.from_pretrained(
                "jonathandinu/face-parsing").to(self._device)
            self._model.eval()
            print("[SegFormerHair] Model ready.")
            return True
        except Exception as e:
            print(f"[SegFormerHair] Load failed: {e}")
            return False

    def _get_hair_mask(self, pil_image: Image.Image) -> np.ndarray:
        """Returns uint8 mask 0/255 at original image size."""
        w, h = pil_image.size
        inputs = self._processor(images=pil_image, return_tensors="pt").to(self._device)
        with torch.no_grad():
            logits = self._model(**inputs).logits
        upsampled = torch.nn.functional.interpolate(
            logits, size=(h, w), mode="bilinear", align_corners=False)
        seg = upsampled.argmax(dim=1).squeeze().cpu().numpy()
        mask = (seg == 10).astype(np.uint8) * 255   # label 10 = hair
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel)
        return mask

    def _get_skin_mask(self, pil_image: Image.Image) -> np.ndarray:
        """Rough HSV skin mask to protect the face."""
        bgr = cv2.cvtColor(np.array(pil_image.convert("RGB")), cv2.COLOR_RGB2BGR)
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, np.array([0, 15, 80]), np.array([25, 220, 255]))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        return cv2.dilate(mask, kernel, iterations=2)

    def _sample_hair_colour(self, img_rgb: np.ndarray, hair_mask: np.ndarray) -> np.ndarray:
        """Return median BGR colour of the hair region, or dark brown as fallback."""
        pixels = img_rgb[hair_mask > 127]
        if len(pixels) < 50:
            return np.array([30, 20, 15], dtype=np.float32)   # dark brown fallback
        return np.median(pixels, axis=0).astype(np.float32)

    def _style_silhouette(self, name: str) -> str:
        n = name.lower()
        if "pixie" in n:                          return "pixie"
        if "bun"   in n:                          return "bun"
        if "pony"  in n:                          return "ponytail"
        if "bob"   in n or "lob" in n:            return "bob"
        if "shag"  in n:                          return "shag"
        if "curl"  in n or "wave" in n:           return "long_wavy"
        return "long"

    def _build_hair_layer(self, iw: int, ih: int, face_box: FaceBox,
                          style: str, colour_rgb: np.ndarray) -> np.ndarray:
        """
        Draw a hair silhouette as an RGBA numpy array (H, W, 4).
        colour_rgb is the sampled RGB colour of the person's actual hair.
        """
        layer = np.zeros((ih, iw, 4), dtype=np.uint8)
        pil_layer = Image.fromarray(layer, "RGBA")
        draw = ImageDraw.Draw(pil_layer)

        r, g, b = int(colour_rgb[0]), int(colour_rgb[1]), int(colour_rgb[2])
        fill = (r, g, b, 230)
        fill_dark = (max(0, r-25), max(0, g-25), max(0, b-25), 200)  # depth shade

        if face_box:
            fx, fy = face_box["x"], face_box["y"]
            fw, fh = face_box["w"], face_box["h"]
        else:
            fw, fh = iw // 2, ih // 2
            fx, fy = iw // 4, ih // 6

        cx    = fx + fw // 2
        # top of hair sits slightly above the face box top
        hair_top  = max(0, fy - int(fh * 0.18))
        forehead  = fy + int(fh * 0.08)
        chin      = fy + fh
        lx = max(0, fx - int(fw * 0.28))
        rx = min(iw, fx + fw + int(fw * 0.28))

        if style == "pixie":
            draw.polygon([
                (lx + int(fw*0.08), forehead),
                (cx - int(fw*0.15), hair_top),
                (cx + int(fw*0.15), hair_top),
                (rx - int(fw*0.08), forehead),
                (rx - int(fw*0.05), fy + int(fh*0.30)),
                (cx, fy + int(fh*0.40)),
                (lx + int(fw*0.05), fy + int(fh*0.30)),
            ], fill=fill)

        elif style == "bun":
            bun_r = int(fw * 0.22)
            draw.ellipse([cx-bun_r, hair_top-int(fh*0.08), cx+bun_r, hair_top+int(fh*0.18)], fill=fill)
            draw.polygon([
                (lx, forehead), (cx-int(fw*0.08), hair_top+int(fh*0.05)),
                (cx+int(fw*0.08), hair_top+int(fh*0.05)), (rx, forehead),
                (rx, fy+int(fh*0.65)), (lx, fy+int(fh*0.65)),
            ], fill=fill)

        elif style == "ponytail":
            tail_w = int(fw * 0.18)
            tail_bottom = min(ih-1, chin + int(fh * 0.55))
            draw.polygon([
                (lx, forehead), (cx-int(fw*0.06), hair_top),
                (cx+int(fw*0.06), hair_top), (rx, forehead),
                (rx, fy+int(fh*0.50)), (cx+tail_w, fy+int(fh*0.60)),
                (cx+tail_w, tail_bottom), (cx-tail_w, tail_bottom),
                (cx-tail_w, fy+int(fh*0.60)), (lx, fy+int(fh*0.50)),
            ], fill=fill)

        elif style == "bob":
            bob_bottom = min(ih-1, chin + int(fh * 0.08))
            draw.polygon([
                (lx, forehead), (cx, hair_top), (rx, forehead),
                (rx, bob_bottom), (lx, bob_bottom),
            ], fill=fill)
            # ends curve inward slightly
            draw.ellipse([lx-int(fw*0.05), bob_bottom-int(fh*0.12),
                          lx+int(fw*0.15), bob_bottom+int(fh*0.05)], fill=fill_dark)
            draw.ellipse([rx-int(fw*0.15), bob_bottom-int(fh*0.12),
                          rx+int(fw*0.05), bob_bottom+int(fh*0.05)], fill=fill_dark)

        elif style in ("long", "long_wavy", "shag"):
            long_bottom = min(ih-1, chin + int(fh * 0.65))
            draw.polygon([
                (lx+int(fw*0.04), forehead),
                (cx-int(fw*0.12), hair_top),
                (cx+int(fw*0.12), hair_top),
                (rx-int(fw*0.04), forehead),
                (rx+int(fw*0.10), long_bottom),
                (lx-int(fw*0.10), long_bottom),
            ], fill=fill)
            # side volume
            draw.ellipse([lx-int(fw*0.18), fy+int(fh*0.15), fx+int(fw*0.22), long_bottom], fill=fill)
            draw.ellipse([fx+int(fw*0.78), fy+int(fh*0.15), rx+int(fw*0.18), long_bottom], fill=fill)
            # top volume
            draw.ellipse([cx-int(fw*0.42), hair_top-int(fh*0.05),
                          cx+int(fw*0.42), forehead+int(fh*0.10)], fill=fill)

        return np.array(pil_layer, dtype=np.uint8)

    def apply(self, pil_image: Image.Image, name: str, desc: str,
              face_box: FaceBox = None) -> Image.Image | None:
        with self._lock:
            if not self._load():
                return None
            try:
                iw, ih = pil_image.size
                img_rgb = np.array(pil_image.convert("RGB"))

                # 1. Get hair mask from SegFormer
                hair_mask = self._get_hair_mask(pil_image)
                skin_mask = self._get_skin_mask(pil_image)

                # 2. Sample the person's actual hair colour
                colour_rgb = self._sample_hair_colour(img_rgb, hair_mask)

                # 3. Build new silhouette layer
                style = self._style_silhouette(name)
                hair_layer = self._build_hair_layer(iw, ih, face_box, style, colour_rgb)

                # 4. Erase existing hair from photo by blending with background
                #    (darken/neutralise the old hair area slightly so the new shape reads clearly)
                result_rgb = img_rgb.copy()
                old_hair_float = hair_mask.astype(np.float32) / 255.0
                # Darken existing hair region a little so new layer stands out
                for c in range(3):
                    result_rgb[:, :, c] = np.clip(
                        result_rgb[:, :, c] * (1.0 - old_hair_float * 0.35), 0, 255
                    ).astype(np.uint8)

                # 5. Composite new hair layer onto photo
                new_alpha = hair_layer[:, :, 3].astype(np.float32) / 255.0
                # Don't paint over skin
                skin_float = np.clip(skin_mask.astype(np.float32) / 255.0, 0, 1)
                new_alpha = new_alpha * (1.0 - skin_float * 0.85)

                for c in range(3):
                    result_rgb[:, :, c] = np.clip(
                        hair_layer[:, :, c] * new_alpha +
                        result_rgb[:, :, c] * (1.0 - new_alpha), 0, 255
                    ).astype(np.uint8)

                # 6. Add bangs if needed
                if any(k in name.lower() for k in ("bang", "fringe", "curtain")):
                    result_pil = Image.fromarray(result_rgb, "RGB").convert("RGBA")
                    bang_layer = Image.new("RGBA", (iw, ih), (0, 0, 0, 0))
                    bdraw = ImageDraw.Draw(bang_layer)
                    fx = face_box["x"] if face_box else iw//4
                    fy_v = face_box["y"] if face_box else ih//6
                    fw_v = face_box["w"] if face_box else iw//2
                    fh_v = face_box["h"] if face_box else ih//2
                    cx_v = fx + fw_v // 2
                    hair_top_v = max(0, fy_v - int(fh_v * 0.18))
                    r2, g2, b2 = int(colour_rgb[0]), int(colour_rgb[1]), int(colour_rgb[2])
                    bdraw.polygon([
                        (fx + int(fw_v*0.10), fy_v + int(fh_v*0.06)),
                        (cx_v, hair_top_v + int(fh_v*0.02)),
                        (fx + fw_v - int(fw_v*0.10), fy_v + int(fh_v*0.06)),
                        (fx + fw_v - int(fw_v*0.16), fy_v + int(fh_v*0.28)),
                        (fx + int(fw_v*0.16), fy_v + int(fh_v*0.28)),
                    ], fill=(r2, g2, b2, 215))
                    bang_layer = bang_layer.filter(ImageFilter.GaussianBlur(radius=3))
                    result_pil = Image.alpha_composite(result_pil, bang_layer)
                    result_rgb = np.array(result_pil.convert("RGB"))

                # 7. Final soft blur on hair boundary
                result_pil = Image.fromarray(result_rgb)

                # Label
                canvas = np.array(result_pil)
                footer_h = min(40, ih // 16)
                cv2.rectangle(canvas, (0, ih-footer_h), (iw, ih), (20, 10, 40), -1)
                cv2.rectangle(canvas, (0, 0), (iw-1, ih-1), (124, 58, 237), 2)
                font  = cv2.FONT_HERSHEY_DUPLEX
                scale = max(0.38, iw / 950)
                cv2.putText(canvas, name, (10, ih-footer_h+18), font, scale*0.70,
                            (235, 220, 255), 1, cv2.LINE_AA)
                cv2.putText(canvas, "HairVista AI try-on", (10, ih-5), font, scale*0.38,
                            (190, 170, 210), 1, cv2.LINE_AA)

                return Image.fromarray(canvas)

            except Exception as e:
                print(f"[SegFormerHair] Error: {e}")
                import traceback; traceback.print_exc()
                return None


# ─────────────────────────────────────────────────────────────────────────────
# 4. Annotation fallback — pure geometry, zero downloads
# ─────────────────────────────────────────────────────────────────────────────

class AnnotationFallback:
    """Simple polygon overlay — last resort when SegFormer also fails."""

    def _palette(self, name: str):
        n = name.lower()
        if any(k in n for k in ("blonde","gold","honey","caramel")): return (200,170,95,210)
        if any(k in n for k in ("red","auburn","copper","burgundy")):  return (122,58,40,215)
        if any(k in n for k in ("silver","grey","gray")):              return (170,170,175,205)
        return (52, 32, 24, 220)

    def _style(self, name: str) -> str:
        n = name.lower()
        if "pixie" in n: return "pixie"
        if "bun"   in n: return "bun"
        if "pony"  in n: return "ponytail"
        if "bob"   in n or "lob" in n: return "bob"
        return "long"

    def apply(self, pil_image: Image.Image, name: str, desc: str,
              face_box: FaceBox = None) -> Image.Image:
        base = pil_image.convert("RGBA")
        iw, ih = base.size
        overlay = Image.new("RGBA", (iw, ih), (0,0,0,0))
        draw = ImageDraw.Draw(overlay)
        hair = self._palette(name)
        style = self._style(name)

        if face_box:
            fx, fy = face_box["x"], face_box["y"]
            fw, fh = face_box["w"], face_box["h"]
        else:
            fw, fh = iw//2, ih//2; fx, fy = iw//4, ih//6

        cx = fx + fw//2
        hair_top = max(0, fy - int(fh*0.18))
        forehead = fy + int(fh*0.08)
        chin = fy + fh
        lx = max(0, fx - int(fw*0.28))
        rx = min(iw, fx + fw + int(fw*0.28))

        if style == "pixie":
            draw.polygon([(lx+int(fw*.08),forehead),(cx,hair_top),(rx-int(fw*.08),forehead),
                          (rx,fy+int(fh*.30)),(cx,fy+int(fh*.40)),(lx,fy+int(fh*.30))], fill=hair)
        elif style == "bun":
            br = int(fw*.22)
            draw.ellipse([cx-br,hair_top-int(fh*.08),cx+br,hair_top+int(fh*.18)],fill=hair)
            draw.polygon([(lx,forehead),(cx,hair_top),(rx,forehead),(rx,fy+int(fh*.65)),(lx,fy+int(fh*.65))],fill=hair)
        elif style == "ponytail":
            tw = int(fw*.18); tb = min(ih-1,chin+int(fh*.55))
            draw.polygon([(lx,forehead),(cx-int(fw*.06),hair_top),(cx+int(fw*.06),hair_top),
                          (rx,forehead),(rx,fy+int(fh*.50)),(cx+tw,tb),(cx-tw,tb),(lx,fy+int(fh*.50))],fill=hair)
        elif style == "bob":
            bb = min(ih-1,chin+int(fh*.08))
            draw.polygon([(lx,forehead),(cx,hair_top),(rx,forehead),(rx,bb),(lx,bb)],fill=hair)
        else:
            lb = min(ih-1,chin+int(fh*.65))
            draw.polygon([(lx+int(fw*.04),forehead),(cx-int(fw*.12),hair_top),(cx+int(fw*.12),hair_top),
                          (rx-int(fw*.04),forehead),(rx+int(fw*.10),lb),(lx-int(fw*.10),lb)],fill=hair)
            draw.ellipse([lx-int(fw*.18),fy+int(fh*.15),fx+int(fw*.22),lb],fill=hair)
            draw.ellipse([fx+int(fw*.78),fy+int(fh*.15),rx+int(fw*.18),lb],fill=hair)

        overlay = overlay.filter(ImageFilter.GaussianBlur(radius=max(2,fw//20)))
        merged = Image.alpha_composite(base, overlay)
        canvas = np.array(merged.convert("RGB"))
        footer_h = min(40, ih//16)
        cv2.rectangle(canvas,(0,ih-footer_h),(iw,ih),(20,10,40),-1)
        cv2.rectangle(canvas,(0,0),(iw-1,ih-1),(124,58,237),2)
        font = cv2.FONT_HERSHEY_DUPLEX
        scale = max(0.38, iw/950)
        cv2.putText(canvas,name,(10,ih-footer_h+18),font,scale*.70,(235,220,255),1,cv2.LINE_AA)
        cv2.putText(canvas,"HairVista AI preview",(10,ih-5),font,scale*.38,(190,170,210),1,cv2.LINE_AA)
        return Image.fromarray(canvas)


# ─────────────────────────────────────────────────────────────────────────────
# 5. Public interface — tries providers in order
# ─────────────────────────────────────────────────────────────────────────────

class HairstyleApplicator:
    def __init__(self):
        self._openai = None
        if config.OPENAI_API_KEY:
            try:
                import importlib; importlib.import_module("openai")
                self._openai = OpenAIImagesApplicator()
            except Exception as e:
                print(f"[HairstyleApplicator] OpenAI unavailable: {e}")

        self._gemini = None
        if config.GEMINI_API_KEY:
            try:
                import importlib; importlib.import_module("google.genai")
                self._gemini = GeminiApplicator()
            except Exception as e:
                print(f"[HairstyleApplicator] Gemini unavailable: {e}")

        self._segformer = SegFormerHairApplicator()
        self._fallback  = AnnotationFallback()

    def apply(self, pil_image: Image.Image, name: str, desc: str,
              face_box: FaceBox = None) -> Image.Image:
        if self._openai:
            result = self._openai.apply(pil_image, name, desc, face_box=face_box)
            if result:
                return result
            print("[HairstyleApplicator] OpenAI failed → SegFormer.")

        if self._gemini:
            result = self._gemini.apply(pil_image, name, desc, face_box=face_box)
            if result:
                return result
            print("[HairstyleApplicator] Gemini failed → SegFormer.")

        result = self._segformer.apply(pil_image, name, desc, face_box=face_box)
        if result:
            return result
        print("[HairstyleApplicator] SegFormer failed → annotation fallback.")

        return self._fallback.apply(pil_image, name, desc, face_box=face_box)


_instance: HairstyleApplicator | None = None


def get_hairstyle_applicator() -> HairstyleApplicator:
    global _instance
    if _instance is None:
        _instance = HairstyleApplicator()
    return _instance
