"""
Face detection using OpenCV Haar Cascade.
Works with all OpenCV versions — no extra downloads required.
"""

import cv2
import numpy as np
from PIL import Image
from io import BytesIO
import base64
from pathlib import Path

# Cascade files bundled with opencv-contrib-python, or downloaded to saved_models/
_CASCADE_DIR = Path(__file__).resolve().parent.parent / "saved_models"


def _cascade_path(filename: str) -> str:
    """Return path to a Haar cascade XML, preferring the cv2 data dir if populated."""
    cv2_path = cv2.data.haarcascades + filename
    if Path(cv2_path).exists():
        return cv2_path
    local = _CASCADE_DIR / filename
    if local.exists():
        return str(local)
    raise FileNotFoundError(f"Haar cascade not found: {filename}")


class FaceDetector:
    PADDING_TOP  = 0.55   # extra room above face for hair
    PADDING_SIDE = 0.25
    PADDING_BOT  = 0.20

    def __init__(self):
        # alt2 handles rotated / partial faces better than default
        try:
            path = _cascade_path("haarcascade_frontalface_alt2.xml")
        except FileNotFoundError:
            path = _cascade_path("haarcascade_frontalface_default.xml")
        self._clf = cv2.CascadeClassifier(path)
        if self._clf.empty():
            try:
                path = _cascade_path("haarcascade_frontalface_default.xml")
                self._clf = cv2.CascadeClassifier(path)
            except FileNotFoundError:
                pass
        print(f"[FaceDetector] OpenCV Haar cascade ready: {path}")

    def detect(self, pil_image: Image.Image) -> dict:
        img_rgb = np.array(pil_image.convert("RGB"))
        img_gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
        h, w = img_rgb.shape[:2]

        # Equalise histogram for better detection in varying light
        img_gray_eq = cv2.equalizeHist(img_gray)

        raw = self._clf.detectMultiScale(
            img_gray_eq,
            scaleFactor=1.08,
            minNeighbors=4,
            minSize=(40, 40),
        )

        faces = []
        if len(raw) > 0:
            for i, (fx, fy, fw, fh) in enumerate(raw):
                pad_x   = int(fw * self.PADDING_SIDE)
                pad_top = int(fh * self.PADDING_TOP)
                pad_bot = int(fh * self.PADDING_BOT)

                x1 = max(0, fx - pad_x)
                y1 = max(0, fy - pad_top)
                x2 = min(w, fx + fw + pad_x)
                y2 = min(h, fy + fh + pad_bot)

                crop     = Image.fromarray(img_rgb[y1:y2, x1:x2])
                faces.append({
                    "index":         int(i),
                    "bbox":          {"x": int(x1), "y": int(y1), "w": int(x2 - x1), "h": int(y2 - y1)},
                    "crop_b64":      _pil_to_b64(crop, (256, 256)),
                    "thumbnail_b64": _pil_to_b64(crop, (96, 96)),
                    "_crop_pil":     crop,
                })

        return {"face_count": len(faces), "faces": faces}

    def get_face_crop(self, pil_image: Image.Image, face_index: int) -> Image.Image | None:
        result = self.detect(pil_image)
        for f in result["faces"]:
            if f["index"] == face_index:
                return f["_crop_pil"]
        return None


def _pil_to_b64(pil_img: Image.Image, size: tuple[int, int] | None = None) -> str:
    if size:
        pil_img = pil_img.resize(size, Image.LANCZOS)
    buf = BytesIO()
    pil_img.convert("RGB").save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def strip_internal_fields(faces: list[dict]) -> list[dict]:
    return [{k: v for k, v in f.items() if not k.startswith("_")} for f in faces]


_instance: FaceDetector | None = None


def get_face_detector() -> FaceDetector:
    global _instance
    if _instance is None:
        _instance = FaceDetector()
    return _instance
