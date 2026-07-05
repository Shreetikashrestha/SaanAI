"""
Face shape classification — two methods in priority order:

1. GeometricFaceShapeClassifier  (PRIMARY — always works, no training needed)
   Uses MediaPipe Face Mesh 468 landmarks to compute facial measurements
   (aspect ratio, jaw-to-cheek ratio, forehead-to-cheek ratio) and applies
   a rule-based decision tree to classify face shape.

2. ViTFaceShapeClassifier  (SECONDARY — only if saved weights exist)
   Vision Transformer fine-tuned on the Kaggle face-shape-dataset.
   Produces a soft-max confidence score per class.

FaceShapeClassifier.predict() uses the ViT when weights are present,
falls back to geometric otherwise.
"""

from __future__ import annotations

import cv2
import numpy as np
from pathlib import Path
from PIL import Image
import torch
import timm
from torchvision import transforms
from config import config


# ── Hairstyle recommendation map (shared by both classifiers) ─────────────────

HAIRSTYLE_MAP = {
    "Oval": [
        {
            "name": "Soft Long Layers",
            "description": "Long layered cuts falling past the shoulders with movement and balance. Oval faces suit almost every style — layers add dimension without disrupting natural symmetry.",
            "why_it_works": "Oval face shape is the most versatile — long layers enhance natural proportions without adding bulk or altering the balanced shape.",
            "image_file": "soft_long_layers.jpg",
            "styling_tip": "Use a diffuser for natural wave definition or a round brush for a sleek blowout.",
        },
        {
            "name": "Classic Bob",
            "description": "A chin-length or collarbone bob with soft, clean ends. Timeless, versatile and flattering for oval faces.",
            "why_it_works": "The bob's clean lines complement oval proportions without shortening or widening the face. Works equally well straight or wavy.",
            "image_file": "classic_bob.jpg",
            "styling_tip": "Tuck one side behind the ear for an asymmetric, modern look.",
        },
        {
            "name": "Curtain Bangs with Waves",
            "description": "Feathered centre-parted bangs paired with loose waves. Frames the face beautifully while keeping natural symmetry.",
            "why_it_works": "Curtain bangs open up the forehead while loose waves add soft width — both perfectly balanced on an oval face.",
            "image_file": "curtain_bangs_waves.jpg",
            "styling_tip": "Blow-dry bangs outward with a round brush, then set with a wand on the lengths.",
        },
    ],
    "Round": [
        {
            "name": "Long Layered Waves",
            "description": "Length past the collarbone with face-framing layers. Vertical movement creates the illusion of a longer, slimmer face.",
            "why_it_works": "Long layers draw the eye downward and outward, countering the circular width of a round face and adding the appearance of length.",
            "image_file": "long_layered_waves.jpg",
            "styling_tip": "Part slightly off-centre and avoid blunt fringes that cut across the face width.",
        },
        {
            "name": "High Textured Ponytail",
            "description": "A voluminous high ponytail with wispy face-framing tendrils. Height at the crown creates the illusion of length.",
            "why_it_works": "Volume at the top elongates the face vertically, while soft pieces around the face soften the roundness without adding width.",
            "image_file": "high_textured_ponytail.jpg",
            "styling_tip": "Backcomb the crown section before securing for maximum lift.",
        },
        {
            "name": "Lob with Side Swept Bangs",
            "description": "A long bob hitting the collarbone with sweeping side bangs. Creates diagonal lines that visually slim a round face.",
            "why_it_works": "The diagonal sweep of side bangs breaks the circular symmetry of a round face, creating angular lines that add definition.",
            "image_file": "lob_side_swept.jpg",
            "styling_tip": "Blow-dry bangs to the side with a paddle brush for a smooth, polished sweep.",
        },
    ],
    "Square": [
        {
            "name": "Soft Romantic Curls",
            "description": "Loose, romantic curls or waves that soften angular jawlines and add gentle movement around the face.",
            "why_it_works": "Soft curls and waves break up the hard angles of a square jaw, creating a rounder, more feminine silhouette.",
            "image_file": "romantic_curls.jpg",
            "styling_tip": "Use a large-barrel wand, wrap loosely, and gently shake out for natural-looking curls.",
        },
        {
            "name": "Long Side-Swept Layers",
            "description": "Long layers with a deep side part. The diagonal sweep softens strong jaw angles and adds elegance.",
            "why_it_works": "A deep side part creates an asymmetric line that softens the squareness of the jaw and draws attention to the cheekbones.",
            "image_file": "side_swept_layers.jpg",
            "styling_tip": "Apply a smoothing serum before blow-drying to tame edges and enhance shine.",
        },
        {
            "name": "Wispy Pixie Cut",
            "description": "A textured pixie with soft, wispy layers around the temples. Draws attention upward away from the jaw.",
            "why_it_works": "The pixie's volume at the crown lifts the eye upward, minimising focus on the square jaw while the wispy layers soften the overall look.",
            "image_file": "wispy_pixie.jpg",
            "styling_tip": "Work a small amount of texturising paste through while hair is damp, then air-dry for natural texture.",
        },
    ],
    "Heart": [
        {
            "name": "Chin-Length Bob",
            "description": "A classic bob that ends at the chin. Adds visual width at the jawline to balance a wider forehead.",
            "why_it_works": "The chin-length cut draws attention downward and adds fullness at the jaw, balancing the wider forehead of a heart-shaped face.",
            "image_file": "chin_length_bob.jpg",
            "styling_tip": "Curl ends slightly outward to maximise the illusion of width at the jaw.",
        },
        {
            "name": "Side-Parted Medium Waves",
            "description": "Shoulder-length hair parted to one side with soft waves. Breaks the symmetry of a wide forehead naturally.",
            "why_it_works": "A side part disrupts the wide forehead visually, while medium waves add body at the jaw level where a heart face needs it most.",
            "image_file": "side_parted_waves.jpg",
            "styling_tip": "Pin one side back with a clip for a chic asymmetric half-up look.",
        },
        {
            "name": "Low Bun with Face-Framing Pieces",
            "description": "A sleek or messy low bun with soft tendrils left out around the temples and jawline for softness.",
            "why_it_works": "The low bun keeps volume away from the forehead while face-framing pieces add softness and width near the chin.",
            "image_file": "low_bun_framing.jpg",
            "styling_tip": "Pull a few strands free at the temples and curl them with a small wand for softness.",
        },
    ],
    "Oblong": [
        {
            "name": "Blunt Fringe with Waves",
            "description": "Full or wispy bangs cut straight across, paired with mid-length waves. Reduces the appearance of face length.",
            "why_it_works": "Bangs shorten the forehead visually, breaking up the vertical length of an oblong face while waves add horizontal width.",
            "image_file": "blunt_fringe_waves.jpg",
            "styling_tip": "Dry bangs straight down with a flat brush for a polished, uniform look.",
        },
        {
            "name": "Shoulder-Length Shag",
            "description": "A layered shag cut at the shoulders with curtain bangs. Adds width and breaks up vertical length.",
            "why_it_works": "The shag's layers create horizontal volume at the sides while curtain bangs soften the forehead — both working together to shorten an oblong face.",
            "image_file": "shoulder_shag.jpg",
            "styling_tip": "Rough-dry with product for texture, then define with fingers or a pick comb.",
        },
        {
            "name": "Voluminous Curly Bob",
            "description": "A curly or wavy bob that creates strong horizontal width. Beautifully counteracts the length of an oblong face.",
            "why_it_works": "A curly bob maximises width at the sides, which directly counters the vertical elongation of an oblong face shape.",
            "image_file": "voluminous_curly_bob.jpg",
            "styling_tip": "Scrunch a curl-enhancing cream through damp hair and diffuse on medium heat.",
        },
    ],
}

CLASSES = ["Heart", "Oblong", "Oval", "Round", "Square"]


# ─────────────────────────────────────────────────────────────────────────────
# 1. Geometric classifier — no training required
# ─────────────────────────────────────────────────────────────────────────────

class GeometricFaceShapeClassifier:
    """
    Classifies face shape from MediaPipe Face Mesh landmarks.

    Measurements used:
      face_height  : landmark 10 (forehead top) → 152 (chin)
      cheek_width  : landmark 234 (left cheek) → 454 (right cheek)
      jaw_width    : landmark 172 (left jaw) → 397 (right jaw)
      fore_width   : landmark 21 (left forehead) → 251 (right forehead)

    Decision tree (tuned on empirical face-shape data):
      aspect ≥ 1.55                        → Oblong
      aspect < 1.18 and jaw/cheek > 0.80   → Round
      jaw/cheek > 0.87 and fore/cheek>0.84 → Square
      fore/cheek - jaw/cheek > 0.13        → Heart
      else                                 → Oval
    """

    def __init__(self):
        _saved = Path(__file__).resolve().parent.parent / "saved_models"

        def _find_cascade(name: str) -> str:
            cv2_path = cv2.data.haarcascades + name
            if Path(cv2_path).exists():
                return cv2_path
            local = _saved / name
            if local.exists():
                return str(local)
            raise FileNotFoundError(f"Cascade not found: {name}")

        try:
            path = _find_cascade("haarcascade_frontalface_alt2.xml")
        except FileNotFoundError:
            path = _find_cascade("haarcascade_frontalface_default.xml")
        self._clf = cv2.CascadeClassifier(path)
        if self._clf.empty():
            path = _find_cascade("haarcascade_frontalface_default.xml")
            self._clf = cv2.CascadeClassifier(path)
        print("[FaceShape] Geometric classifier (OpenCV) ready.")

    def _detect_face(self, img_gray: np.ndarray):
        eq = cv2.equalizeHist(img_gray)
        faces = self._clf.detectMultiScale(eq, scaleFactor=1.08, minNeighbors=4, minSize=(40, 40))
        if len(faces) == 0:
            return None
        idx = int(np.argmax([fw * fh for (_, _, fw, fh) in faces]))
        return faces[idx]

    @staticmethod
    def _skin_width_at(face_bgr: np.ndarray, y_frac: float, search: float = 0.04) -> float:
        """
        Measure face width at a given fractional height using CIELAB skin detection.
        Skin pixels have a* > 133 in OpenCV Lab (slightly positive reddish).
        Returns width as a fraction of the crop width.
        """
        h, w = face_bgr.shape[:2]
        lab = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2Lab)
        a_ch = lab[:, :, 1]

        results = []
        for dy in np.linspace(-search, search, 5):
            y = int(h * min(0.99, max(0.01, y_frac + dy)))
            row = a_ch[y, :]
            cols = np.where(row > 132)[0]      # skin: a* slightly positive
            if len(cols) >= 5:
                results.append(float(cols[-1] - cols[0]) / w)

        return float(np.median(results)) if results else 0.5

    def predict(self, pil_image: Image.Image) -> dict:
        img_rgb  = np.array(pil_image.convert("RGB"))
        H, W     = img_rgb.shape[:2]

        # Try MediaPipe Face Landmarker (Tasks API — mediapipe >= 0.10)
        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision as mp_vision

            landmarker_path = str(config.FACE_LANDMARKER_PATH)
            if config.FACE_LANDMARKER_PATH.exists():
                base_options = mp_python.BaseOptions(model_asset_path=landmarker_path)
                options = mp_vision.FaceLandmarkerOptions(
                    base_options=base_options,
                    num_faces=1,
                    min_face_detection_confidence=0.5,
                )
                with mp_vision.FaceLandmarker.create_from_options(options) as landmarker:
                    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
                    detection_result = landmarker.detect(mp_image)

                    if detection_result.face_landmarks:
                        landmarks = detection_result.face_landmarks[0]

                        def _dist(pt1_idx, pt2_idx):
                            p1 = landmarks[pt1_idx]
                            p2 = landmarks[pt2_idx]
                            x1, y1 = p1.x * W, p1.y * H
                            x2, y2 = p2.x * W, p2.y * H
                            return np.sqrt((x1 - x2)**2 + (y1 - y2)**2)

                        face_height = _dist(10, 152)   # forehead top → chin
                        cheek_width = _dist(234, 454)  # left cheek → right cheek
                        jaw_width   = _dist(172, 397)  # left jaw → right jaw
                        fore_width  = _dist(21, 251)   # left temple → right temple

                        aspect     = face_height / max(cheek_width, 1.0)
                        jaw_ratio  = jaw_width   / max(cheek_width, 1.0)
                        fore_ratio = fore_width  / max(cheek_width, 1.0)

                        # Decision tree — tuned thresholds
                        if aspect >= 1.45:
                            shape, conf = "Oblong", min(0.91, 0.70 + (aspect - 1.45) * 0.4)
                        elif aspect < 1.20 and jaw_ratio > 0.80:
                            shape, conf = "Round",  min(0.88, 0.66 + (1.20 - aspect) * 0.5)
                        elif jaw_ratio > 0.85 and fore_ratio > 0.82:
                            shape, conf = "Square", min(0.86, 0.63 + jaw_ratio * 0.18)
                        elif fore_ratio - jaw_ratio > 0.12:
                            shape, conf = "Heart",  min(0.87, 0.63 + (fore_ratio - jaw_ratio) * 1.2)
                        else:
                            shape, conf = "Oval",   0.78

                        base  = (1.0 - conf) / (len(CLASSES) - 1)
                        probs = {c: round(base, 4) for c in CLASSES}
                        probs[shape] = round(conf, 4)

                        print(f"[FaceShape] MediaPipe Face Landmarker detected: {shape}")
                        return {
                            "face_shape":  shape,
                            "confidence":  round(conf, 4),
                            "method":      "geometric-mediapipe",
                            "measurements": {
                                "aspect_ratio":  round(aspect,     3),
                                "jaw_to_cheek":  round(jaw_ratio,  3),
                                "fore_to_cheek": round(fore_ratio, 3),
                            },
                            "probabilities":    probs,
                            "recommendations":  HAIRSTYLE_MAP[shape],
                        }
            else:
                print("[FaceShape] face_landmarker.task not found — skipping MediaPipe.")
        except Exception as e:
            print(f"[FaceShape] MediaPipe Face Landmarker failed: {e}. Falling back to OpenCV.")

        img_bgr  = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        
        face = self._detect_face(img_gray)

        if face is None:
            # No face detected — use whole image and estimate from aspect ratio only
            aspect = H / max(W, 1)
        else:
            _, _, fw, fh = face
            aspect = fh / max(fw, 1)

        # Crop tightly to just the face (exclude hair padding for width measurements)
        if face is not None:
            fx, fy, fw, fh = face
            # Tight crop: just the face region, no hair
            cx1 = max(0, fx)
            cy1 = max(0, fy + int(fh * 0.05))
            cx2 = min(W, fx + fw)
            cy2 = min(H, fy + fh)
            face_bgr = img_bgr[cy1:cy2, cx1:cx2]
        else:
            face_bgr = img_bgr

        if face_bgr.size == 0:
            face_bgr = img_bgr

        # Measure widths at forehead (25%), cheekbone (48%), jaw (80%)
        fore_w  = self._skin_width_at(face_bgr, 0.25)
        cheek_w = self._skin_width_at(face_bgr, 0.48)
        jaw_w   = self._skin_width_at(face_bgr, 0.80)

        # Normalise to cheekbone width
        if cheek_w > 0.05:
            fore_ratio = fore_w  / cheek_w
            jaw_ratio  = jaw_w   / cheek_w
        else:
            fore_ratio = jaw_ratio = 1.0

        # Decision tree — tuned thresholds
        if aspect >= 1.45:
            shape, conf = "Oblong", min(0.91, 0.70 + (aspect - 1.45) * 0.4)
        elif aspect < 1.20 and jaw_ratio > 0.80:
            shape, conf = "Round",  min(0.88, 0.66 + (1.20 - aspect) * 0.5)
        elif jaw_ratio > 0.85 and fore_ratio > 0.82:
            shape, conf = "Square", min(0.86, 0.63 + jaw_ratio * 0.18)
        elif fore_ratio - jaw_ratio > 0.12:
            shape, conf = "Heart",  min(0.87, 0.63 + (fore_ratio - jaw_ratio) * 1.2)
        else:
            shape, conf = "Oval",   0.78

        base  = (1.0 - conf) / (len(CLASSES) - 1)
        probs = {c: round(base, 4) for c in CLASSES}
        probs[shape] = round(conf, 4)

        return {
            "face_shape":  shape,
            "confidence":  round(conf, 4),
            "method":      "geometric",
            "measurements": {
                "aspect_ratio":  round(aspect,     3),
                "jaw_to_cheek":  round(jaw_ratio,  3),
                "fore_to_cheek": round(fore_ratio, 3),
            },
            "probabilities":    probs,
            "recommendations":  HAIRSTYLE_MAP[shape],
        }


# ─────────────────────────────────────────────────────────────────────────────
# 2. ViT classifier — requires trained weights
# ─────────────────────────────────────────────────────────────────────────────

class ViTFaceShapeClassifier:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = self._build_model()
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        self.model.load_state_dict(
            torch.load(config.FACE_SHAPE_MODEL_PATH, map_location=self.device)
        )
        self.model.eval()
        print(f"[FaceShape] ViT weights loaded from {config.FACE_SHAPE_MODEL_PATH}")

    def _build_model(self):
        return timm.create_model(
            "vit_base_patch16_224", pretrained=False, num_classes=len(CLASSES)
        ).to(self.device)

    def predict(self, pil_image: Image.Image) -> dict:
        tensor = self.transform(pil_image.convert("RGB")).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits = self.model(tensor)
            probs = torch.softmax(logits, dim=1).squeeze().cpu().numpy()
        idx = int(np.argmax(probs))
        shape = CLASSES[idx]
        conf  = float(probs[idx])
        return {
            "face_shape": shape,
            "confidence": round(conf, 4),
            "method": "vit",
            "probabilities": {c: round(float(p), 4) for c, p in zip(CLASSES, probs)},
            "recommendations": HAIRSTYLE_MAP[shape],
        }


# ─────────────────────────────────────────────────────────────────────────────
# 3. Public classifier — picks best available method automatically
# ─────────────────────────────────────────────────────────────────────────────

class FaceShapeClassifier:
    CLASSES = CLASSES

    def __init__(self):
        # Try ViT first; fall back to geometric if weights are missing
        if config.FACE_SHAPE_MODEL_PATH.exists():
            try:
                self._clf = ViTFaceShapeClassifier()
                print("[FaceShape] Using ViT classifier.")
                return
            except Exception as e:
                print(f"[FaceShape] ViT load failed ({e}). Falling back to geometric.")
        else:
            print("[FaceShape] No trained weights found — using geometric landmark classifier.")

        self._clf = GeometricFaceShapeClassifier()

    def predict(self, pil_image: Image.Image) -> dict:
        return self._clf.predict(pil_image)


_instance: FaceShapeClassifier | None = None


def get_face_shape_classifier() -> FaceShapeClassifier:
    global _instance
    if _instance is None:
        _instance = FaceShapeClassifier()
    return _instance
