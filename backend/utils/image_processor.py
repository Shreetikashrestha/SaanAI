"""
Image I/O helpers shared across routes.
"""

import base64
from io import BytesIO
from PIL import Image, ImageOps
import numpy as np


ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def load_image(file_storage) -> Image.Image:
    """Load a Werkzeug FileStorage into a PIL Image."""
    return Image.open(file_storage.stream).convert("RGB")


def pil_to_b64(pil_img: Image.Image, fmt: str = "JPEG", quality: int = 90) -> str:
    buf = BytesIO()
    pil_img.convert("RGB").save(buf, format=fmt, quality=quality)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def b64_to_pil(b64_str: str) -> Image.Image:
    data = base64.b64decode(b64_str)
    return Image.open(BytesIO(data)).convert("RGB")


def resize_keep_aspect(pil_img: Image.Image, max_side: int = 1024) -> Image.Image:
    w, h = pil_img.size
    if max(w, h) <= max_side:
        return pil_img
    scale = max_side / max(w, h)
    return pil_img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)


def pil_to_numpy_rgb(pil_img: Image.Image) -> np.ndarray:
    return np.array(pil_img.convert("RGB"))


def numpy_to_pil(arr: np.ndarray) -> Image.Image:
    return Image.fromarray(arr.astype(np.uint8))
