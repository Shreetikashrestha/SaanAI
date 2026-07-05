"""
Hair colour module endpoints.

POST /api/haircolor/detect-faces  — same face detection as hairstyle module
POST /api/haircolor/analyse       — gender + skin tone + LLM colour recommendations
POST /api/haircolor/apply         — apply selected colour to hair region
"""

from flask import Blueprint, request, jsonify
from PIL import Image

from utils.face_detector import get_face_detector, strip_internal_fields
from utils.image_processor import allowed_file, load_image, pil_to_b64, resize_keep_aspect
from models.gender_model import get_gender_classifier
from models.skin_tone_analyzer import get_skin_tone_analyzer
from models.recommendation_engine import get_recommendation_engine
from utils.hair_color_applicator import apply_hair_color
from config import config

hair_color_bp = Blueprint("hair_color", __name__)


@hair_color_bp.post("/detect-faces")
def detect_faces():
    if "image" not in request.files:
        return jsonify({"error": "No image file provided."}), 400

    file = request.files["image"]
    if not allowed_file(file.filename):
        return jsonify({"error": "Unsupported file format. Use JPG, PNG, or WEBP."}), 400

    pil_img = load_image(file)
    pil_img = resize_keep_aspect(pil_img, max_side=1024)

    detector = get_face_detector()
    result = detector.detect(pil_img)

    return jsonify({
        "face_count": result["face_count"],
        "faces": strip_internal_fields(result["faces"]),
        "full_image_b64": pil_to_b64(pil_img),
    })


@hair_color_bp.post("/analyse")
def analyse():
    """
    Steps:
      1. Detect + crop face
      2. Classify gender — reject male
      3. Analyse skin tone (CIELAB)
      4. Return top-3 colour recommendations enriched by Flan-T5
    """
    if "image" not in request.files:
        return jsonify({"error": "No image file provided."}), 400

    file = request.files["image"]
    face_index = int(request.form.get("face_index", 0))

    if not allowed_file(file.filename):
        return jsonify({"error": "Unsupported file format."}), 400

    pil_img = load_image(file)
    pil_img = resize_keep_aspect(pil_img, max_side=1024)

    # Face detection
    detector = get_face_detector()
    det_result = detector.detect(pil_img)

    if det_result["face_count"] == 0:
        return jsonify({"error": "No face detected. Please upload a clear photo."}), 422

    if face_index >= det_result["face_count"]:
        return jsonify({"error": f"Face index {face_index} out of range."}), 422

    face_data = det_result["faces"][face_index]
    face_crop = face_data["_crop_pil"]

    # Gender check
    gender_clf = get_gender_classifier()
    gender_result = gender_clf.predict(face_crop)

    if gender_result["gender"] == "Male":
        return jsonify({
            "error": "HairVista AI is designed exclusively for female users. A male face was detected.",
            "gender": "Male",
            "confidence": gender_result["confidence"],
        }), 422

    # Skin tone analysis
    analyzer = get_skin_tone_analyzer()
    tone_result = analyzer.analyze(face_crop)

    # Enrich with Flan-T5
    engine = get_recommendation_engine()
    enriched = []
    for rec in tone_result["recommendations"]:
        llm_desc = engine.enrich_hair_color_recommendation(
            skin_tone=tone_result["skin_tone"],
            undertone=tone_result["undertone"],
            color_name=rec["name"],
            base_description=rec["description"],
        )
        enriched.append({**rec, "llm_description": llm_desc})

    summary = engine.generate_overall_summary(
        skin_tone=tone_result["skin_tone"],
        undertone=tone_result["undertone"],
    )

    return jsonify({
        "gender": gender_result["gender"],
        "gender_confidence": gender_result["confidence"],
        "skin_tone": tone_result["skin_tone"],
        "undertone": tone_result["undertone"],
        "lab_values": tone_result["lab_values"],
        "recommendations": enriched,
        "summary": summary,
        "face_crop_b64": pil_to_b64(face_crop),
        "available_palette": config.HAIR_COLOR_PALETTE,
    })


@hair_color_bp.post("/apply")
def apply_color():
    """
    Accepts: multipart with:
      - 'image'       : full original image
      - 'face_index'  : which face (default 0)
      - 'color_hex'   : target colour hex, e.g. "#D4A843"
      - 'intensity'   : float 0–1 blending strength (default 0.85)
    """
    if "image" not in request.files:
        return jsonify({"error": "No image provided."}), 400

    file = request.files["image"]
    color_hex = request.form.get("color_hex", "")
    intensity = float(request.form.get("intensity", 0.85))
    face_index = int(request.form.get("face_index", 0))

    if not color_hex:
        return jsonify({"error": "color_hex is required (e.g. '#D4A843')."}), 400

    if not color_hex.startswith("#") or len(color_hex) not in (4, 7):
        return jsonify({"error": "Invalid color_hex format. Use '#RRGGBB'."}), 400

    pil_img = load_image(file)
    pil_img = resize_keep_aspect(pil_img, max_side=1024)

    # Detect face bounding box to crop — apply colour to the cropped face region
    detector = get_face_detector()
    det_result = detector.detect(pil_img)

    if det_result["face_count"] == 0:
        return jsonify({"error": "No face detected."}), 422

    face_idx = min(face_index, det_result["face_count"] - 1)
    face_crop = det_result["faces"][face_idx]["_crop_pil"]

    result_img = apply_hair_color(face_crop, color_hex, intensity=intensity)

    return jsonify({
        "result_b64": pil_to_b64(result_img),
        "original_b64": pil_to_b64(face_crop),
        "color_applied": color_hex,
        "intensity": intensity,
    })
