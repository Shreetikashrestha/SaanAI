"""
Skin tone analysis using CIELAB colour space + OpenCV face detection.

Pipeline:
1. Detect face bounding box with Haar cascade
2. Sample forehead + left/right cheek patches (estimated from bbox proportions)
3. Convert patches to CIELAB
4. Use L* for tone, a*/b* for undertone
5. Return tone category + hair colour recommendations
"""

import cv2
import numpy as np
from PIL import Image
from config import config


# ── Tone thresholds (L* in perceptual CIELAB, 0-100) ─────────────────────────

SKIN_TONE_RANGES = {
    "Fair":   (75, 100),
    "Light":  (62,  75),
    "Medium": (50,  62),
    "Olive":  (40,  50),
    "Brown":  (28,  40),
    "Dark":   (0,   28),
}

# ── Hair colour recommendation map ────────────────────────────────────────────
# (same comprehensive data as before)

HAIR_COLOR_RECOMMENDATIONS = {
    "Fair": {
        "warm": [
            {"name": "Golden Blonde",    "hex": "#D4A843", "description": "Warm golden tones complement fair skin with peachy-warm undertones beautifully.", "care_tip": "Use brass-toning shampoo to keep the golden warmth vibrant."},
            {"name": "Strawberry Blonde","hex": "#C97B4B", "description": "A delicate blend of blonde and red that enhances rosy fair complexions.", "care_tip": "Protect colour with UV-filter products and cool-water rinses."},
            {"name": "Honey Blonde",     "hex": "#C48A2D", "description": "Soft honey tones add warmth and glow to fair, warm-toned skin.", "care_tip": "Deep condition weekly to maintain silky softness and shine."},
        ],
        "cool": [
            {"name": "Platinum Blonde",  "hex": "#F0E6C8", "description": "Ultra-light blonde with cool, silver undertones that contrast beautifully with fair cool skin.", "care_tip": "Use purple toning shampoo weekly to prevent brassiness."},
            {"name": "Ash Blonde",       "hex": "#C9B99A", "description": "Muted, ashy blonde tones that harmonise with cool-undertoned fair skin.", "care_tip": "Gloss treatments every 6–8 weeks keep the ash tones fresh."},
            {"name": "Silver Grey",      "hex": "#A9A9A9", "description": "Trendy silver-grey that creates a striking contrast with fair, cool skin tones.", "care_tip": "Purple shampoo every wash and a weekly toning mask are essential."},
        ],
        "neutral": [
            {"name": "Light Brown",      "hex": "#8B6347", "description": "A warm light brown that frames fair faces without overpowering them.", "care_tip": "Glossing treatment every 4–6 weeks to maintain richness."},
            {"name": "Ash Blonde",       "hex": "#C9B99A", "description": "Cool, muted blonde that complements neutral fair skin.", "care_tip": "Alternate between purple and moisturising shampoos."},
            {"name": "Golden Blonde",    "hex": "#D4A843", "description": "Golden warmth that pairs well with neutral fair complexions.", "care_tip": "Finish styling with a shine serum for glossy, luminous results."},
        ],
    },
    "Light": {
        "warm": [
            {"name": "Caramel",          "hex": "#A0522D", "description": "Rich caramel tones reflect natural warmth in light, warm-undertoned skin.", "care_tip": "Balayage technique avoids harsh regrowth lines — low maintenance."},
            {"name": "Honey Blonde",     "hex": "#C48A2D", "description": "Warm honey hues that make light warm skin radiate.", "care_tip": "Hydrating masks once a week to prevent blonde from going dry."},
            {"name": "Copper Red",       "hex": "#B5451B", "description": "Vibrant copper-red that electrifies warm, light skin tones.", "care_tip": "Rinse with cool water only and use colour-safe sulfate-free shampoo."},
        ],
        "cool": [
            {"name": "Ash Blonde",       "hex": "#C9B99A", "description": "Cool ash tones cut warmth and keep light cool-toned skin looking fresh.", "care_tip": "Purple shampoo once or twice per week prevents brassiness."},
            {"name": "Light Brown",      "hex": "#8B6347", "description": "A natural light brown that harmonises with cool-toned light skin.", "care_tip": "Gloss every 6 weeks keeps colour dimensional and vibrant."},
            {"name": "Rose Gold",        "hex": "#E8B4A0", "description": "Feminine rose-gold that blends warm pink with cool fair tones.", "care_tip": "Use a pink-tinted conditioner to refresh the rose tone between salon visits."},
        ],
        "neutral": [
            {"name": "Medium Brown",     "hex": "#6B4226", "description": "A versatile medium brown that suits neutral light complexions perfectly.", "care_tip": "Semi-permanent gloss top-up every 8 weeks prolongs vibrancy."},
            {"name": "Caramel",          "hex": "#A0522D", "description": "Warm caramel highlights brighten neutral light skin beautifully.", "care_tip": "Balayage placement focuses colour around the face for maximum glow."},
            {"name": "Chestnut",         "hex": "#954535", "description": "Rich chestnut brown with red-brown depth that warms neutral light tones.", "care_tip": "Colour-protect shampoo and monthly gloss maintain vibrancy."},
        ],
    },
    "Medium": {
        "warm": [
            {"name": "Caramel",          "hex": "#A0522D", "description": "Sun-kissed caramel highlights that complement warm medium skin.", "care_tip": "Face-framing highlights create the most flattering effect."},
            {"name": "Chestnut",         "hex": "#954535", "description": "Rich chestnut brown with warm red undertones for medium warm skin.", "care_tip": "Deep condition with an argan-oil mask after every colour service."},
            {"name": "Copper Red",       "hex": "#B5451B", "description": "Bold copper-red that amplifies warmth in medium skin tones.", "care_tip": "Red fades fast — use colour-depositing conditioner weekly."},
        ],
        "cool": [
            {"name": "Medium Brown",     "hex": "#6B4226", "description": "Cool-toned medium brown that balances cool medium complexions.", "care_tip": "Gloss treatment every 6–8 weeks preserves cool undertone."},
            {"name": "Burgundy",         "hex": "#6E1A2E", "description": "Deep, cool burgundy that creates a sophisticated contrast with medium skin.", "care_tip": "Sulfate-free shampoo and UV protection preserve deep reds."},
            {"name": "Dark Brown",       "hex": "#3B2212", "description": "Rich dark brown that deepens cool medium tones for a polished look.", "care_tip": "Gloss every 8 weeks keeps colour from looking flat."},
        ],
        "neutral": [
            {"name": "Auburn",           "hex": "#7B3226", "description": "Classic auburn — a versatile red-brown that works across neutral medium tones.", "care_tip": "Cool rinses and colour-safe products are essential for longevity."},
            {"name": "Chestnut",         "hex": "#954535", "description": "Warm chestnut that adds dimension to neutral medium skin.", "care_tip": "Balayage chestnut avoids a flat, one-dimensional result."},
            {"name": "Dark Brown",       "hex": "#3B2212", "description": "A deep, grounded brown for neutral medium skin — classic and low-maintenance.", "care_tip": "A monthly shine spray maintains depth and glossiness."},
        ],
    },
    "Olive": {
        "warm": [
            {"name": "Dark Brown",       "hex": "#3B2212", "description": "A rich dark brown that harmonises naturally with olive warm skin.", "care_tip": "Gloss every 8–10 weeks keeps the depth multidimensional."},
            {"name": "Caramel",          "hex": "#A0522D", "description": "Subtle caramel highlights that catch light and warm olive complexions.", "care_tip": "Balayage caramel works best to avoid artificial-looking regrowth."},
            {"name": "Auburn",           "hex": "#7B3226", "description": "Deep auburn that echoes the earthy warmth of olive skin.", "care_tip": "Use colour-depositing masks to maintain warmth between salon visits."},
        ],
        "cool": [
            {"name": "Warm Black",       "hex": "#1C1008", "description": "Near-black with subtle warm undertones that beautifully frame cool olive skin.", "care_tip": "Blue-black gloss deepens and adds a luminous sheen."},
            {"name": "Burgundy",         "hex": "#6E1A2E", "description": "Deep wine-burgundy that creates a cool, sophisticated look on olive skin.", "care_tip": "Toning shampoo prevents fade to a brassy, unwanted red."},
            {"name": "Dark Brown",       "hex": "#3B2212", "description": "A cool-toned dark brown that works elegantly with cool olive complexions.", "care_tip": "Gloss treatment maintains cool depth and prevents warmth from creeping in."},
        ],
        "neutral": [
            {"name": "Dark Brown",       "hex": "#3B2212", "description": "The most complementary choice for olive skin — natural, rich, and low-maintenance.", "care_tip": "Argan oil finishing serum enhances the natural shine of dark hair."},
            {"name": "Chestnut",         "hex": "#954535", "description": "Warm chestnut brown that complements the natural yellow-green olive undertone.", "care_tip": "Monthly gloss treatment prevents colour from turning flat."},
            {"name": "Auburn",           "hex": "#7B3226", "description": "Auburn red-brown that pops against neutral olive skin.", "care_tip": "Avoid chlorine and always rinse with cool water to extend vibrancy."},
        ],
    },
    "Brown": {
        "warm": [
            {"name": "Warm Black",       "hex": "#1C1008", "description": "Warm black with subtle brownish tones that naturally complements warm brown skin.", "care_tip": "A black gloss every 8–10 weeks restores luminosity."},
            {"name": "Dark Brown",       "hex": "#3B2212", "description": "Rich dark brown — close to natural, ultra-flattering on warm brown skin.", "care_tip": "Moisturising deep-conditioning treatment monthly for healthy texture."},
            {"name": "Auburn",           "hex": "#7B3226", "description": "A warm auburn that creates beautiful depth and warmth on brown skin.", "care_tip": "Color-depositing conditioner once a week keeps auburn vivid."},
        ],
        "cool": [
            {"name": "Jet Black",        "hex": "#0A0A0A", "description": "Cool jet black that creates a striking, high-contrast look on brown cool skin.", "care_tip": "Gloss treatment every 8 weeks keeps jet black deep and dimensional."},
            {"name": "Burgundy",         "hex": "#6E1A2E", "description": "Deep cool burgundy that creates sophisticated, dramatic depth on brown skin.", "care_tip": "Pre-lighten slightly before burgundy for vibrancy on darker hair."},
            {"name": "Dark Brown",       "hex": "#3B2212", "description": "Cool dark brown that harmonises with cool-undertoned brown skin.", "care_tip": "Gloss with a blue-violet toner keeps the cool, rich tone in check."},
        ],
        "neutral": [
            {"name": "Dark Brown",       "hex": "#3B2212", "description": "The classic choice — deep brown that universally flatters neutral brown skin.", "care_tip": "Protein treatment every 4–6 weeks strengthens and adds shine."},
            {"name": "Warm Black",       "hex": "#1C1008", "description": "Warm black — rich and natural-looking on neutral brown complexions.", "care_tip": "Shine-enhancing gloss extends the glossy, healthy appearance."},
            {"name": "Auburn",           "hex": "#7B3226", "description": "Deep auburn that enriches neutral brown skin with beautiful red depth.", "care_tip": "Cool-water only washing is mandatory to preserve red tones."},
        ],
    },
    "Dark": {
        "warm": [
            {"name": "Jet Black",        "hex": "#0A0A0A", "description": "Deep jet black that enhances the natural richness of warm dark skin.", "care_tip": "Blue or purple glossing prevents unwanted red/orange tones."},
            {"name": "Dark Brown",       "hex": "#3B2212", "description": "Very dark brown that adds subtle warmth and dimension to dark warm skin.", "care_tip": "Protein and moisture balance treatments maintain healthy texture."},
            {"name": "Auburn",           "hex": "#7B3226", "description": "Deep auburn reds create beautiful contrast and warmth against dark skin.", "care_tip": "Lighten underlying hair slightly before applying auburn for best results."},
        ],
        "cool": [
            {"name": "Jet Black",        "hex": "#0A0A0A", "description": "Striking cool jet black that powerfully contrasts with deep cool skin.", "care_tip": "Monthly blue-black gloss deepens and removes any brassiness."},
            {"name": "Burgundy",         "hex": "#6E1A2E", "description": "Rich wine-burgundy creates bold, cool drama on deep dark skin.", "care_tip": "Pre-lighten to level 4–5 for full vibrancy, then apply burgundy."},
            {"name": "Dark Brown",       "hex": "#3B2212", "description": "Deep, cool-toned dark brown that softens and enriches cool dark skin.", "care_tip": "Regular protein treatments maintain strength in chemically treated dark hair."},
        ],
        "neutral": [
            {"name": "Jet Black",        "hex": "#0A0A0A", "description": "The ultimate choice — pure jet black that is universally stunning on dark skin.", "care_tip": "Monthly gloss treatment and protein masks keep jet black luminous."},
            {"name": "Dark Brown",       "hex": "#3B2212", "description": "Rich dark brown that enhances neutral dark skin naturally.", "care_tip": "Leave-in conditioner and regular trims maintain healthy, vibrant dark hair."},
            {"name": "Burgundy",         "hex": "#6E1A2E", "description": "Deep burgundy that adds dramatic richness to neutral dark skin tones.", "care_tip": "Sulfate-free shampoo and cool water essential for colour longevity."},
        ],
    },
}


class SkinToneAnalyzer:
    def __init__(self):
        from pathlib import Path
        _saved = Path(__file__).resolve().parent.parent / "saved_models"

        def _find(name):
            cv2_path = cv2.data.haarcascades + name
            if Path(cv2_path).exists():
                return cv2_path
            local = _saved / name
            if local.exists():
                return str(local)
            raise FileNotFoundError(f"Cascade not found: {name}")

        try:
            path = _find("haarcascade_frontalface_alt2.xml")
        except FileNotFoundError:
            path = _find("haarcascade_frontalface_default.xml")

        self._clf = cv2.CascadeClassifier(path)
        if self._clf.empty():
            path = _find("haarcascade_frontalface_default.xml")
            self._clf = cv2.CascadeClassifier(path)
        print(f"[SkinTone] OpenCV classifier ready: {path}")

    def _detect_face(self, img_gray: np.ndarray):
        eq = cv2.equalizeHist(img_gray)
        faces = self._clf.detectMultiScale(eq, scaleFactor=1.08, minNeighbors=4, minSize=(40, 40))
        if len(faces) == 0:
            return None
        idx = int(np.argmax([fw * fh for (_, _, fw, fh) in faces]))
        return faces[idx]

    @staticmethod
    def _determine_undertone(a_mean: float, b_mean: float) -> str:
        warm = (a_mean > 10) + (b_mean > 15)
        cool = (a_mean < 5)  + (b_mean < 10)
        if warm > cool:
            return "warm"
        if cool > warm:
            return "cool"
        return "neutral"

    @staticmethod
    def _classify_tone(L: float) -> str:
        for tone, (lo, hi) in SKIN_TONE_RANGES.items():
            if lo <= L < hi:
                return tone
        return "Medium"

    def analyze(self, pil_image: Image.Image) -> dict:
        img_rgb = np.array(pil_image.convert("RGB"))
        img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        h, w = img_bgr.shape[:2]

        face = self._detect_face(img_gray)

        if face is None:
            return self._fallback_analysis(img_rgb)

        fx, fy, fw, fh = face

        # Sample three skin regions based on bbox proportions
        regions = [
            # Forehead: 15-35% down, centre 35-65% across
            (fy + int(fh * 0.15), fy + int(fh * 0.35), fx + int(fw * 0.35), fx + int(fw * 0.65)),
            # Left cheek: 40-65% down, left 15-40% across
            (fy + int(fh * 0.40), fy + int(fh * 0.65), fx + int(fw * 0.15), fx + int(fw * 0.40)),
            # Right cheek: 40-65% down, right 60-85% across
            (fy + int(fh * 0.40), fy + int(fh * 0.65), fx + int(fw * 0.60), fx + int(fw * 0.85)),
        ]

        pixels_lab = []
        for y1, y2, x1, x2 in regions:
            y1, y2 = max(0, y1), min(h, y2)
            x1, x2 = max(0, x1), min(w, x2)
            patch = img_bgr[y1:y2, x1:x2]
            if patch.size > 0:
                lab = cv2.cvtColor(patch, cv2.COLOR_BGR2Lab).reshape(-1, 3).astype(np.float32)
                pixels_lab.extend(lab.tolist())

        if len(pixels_lab) < 20:
            return self._fallback_analysis(img_rgb)

        arr = np.array(pixels_lab)
        L_mean = float(np.median(arr[:, 0])) / 255.0 * 100.0
        a_mean = float(np.median(arr[:, 1])) - 128.0
        b_mean = float(np.median(arr[:, 2])) - 128.0

        tone      = self._classify_tone(L_mean)
        undertone = self._determine_undertone(a_mean, b_mean)
        recs      = HAIR_COLOR_RECOMMENDATIONS.get(tone, {}).get(undertone, [])

        return {
            "skin_tone":      tone,
            "undertone":      undertone,
            "lab_values":     {"L": round(L_mean, 2), "a": round(a_mean, 2), "b": round(b_mean, 2)},
            "recommendations": recs,
        }

    def _fallback_analysis(self, img_rgb: np.ndarray) -> dict:
        """Sample the central strip of the image when no face is detected."""
        h, w = img_rgb.shape[:2]
        patch = img_rgb[h // 4: 3 * h // 4, w // 4: 3 * w // 4]
        img_bgr = cv2.cvtColor(patch, cv2.COLOR_RGB2BGR)
        lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2Lab).reshape(-1, 3).astype(np.float32)
        L_mean = float(np.median(lab[:, 0])) / 255.0 * 100.0
        a_mean = float(np.median(lab[:, 1])) - 128.0
        b_mean = float(np.median(lab[:, 2])) - 128.0
        tone      = self._classify_tone(L_mean)
        undertone = self._determine_undertone(a_mean, b_mean)
        return {
            "skin_tone":      tone,
            "undertone":      undertone,
            "lab_values":     {"L": round(L_mean, 2), "a": round(a_mean, 2), "b": round(b_mean, 2)},
            "recommendations": HAIR_COLOR_RECOMMENDATIONS.get(tone, {}).get(undertone, []),
        }


_instance: SkinToneAnalyzer | None = None


def get_skin_tone_analyzer() -> SkinToneAnalyzer:
    global _instance
    if _instance is None:
        _instance = SkinToneAnalyzer()
    return _instance
