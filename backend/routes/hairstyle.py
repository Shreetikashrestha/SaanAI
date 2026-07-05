"""
Hairstyle module endpoints.

POST /api/hairstyle/detect-faces  — detect all faces in uploaded image
POST /api/hairstyle/analyse       — gender + face-shape + recommendations
"""

from flask import Blueprint, request, jsonify

from utils.face_detector import get_face_detector, strip_internal_fields
from utils.image_processor import allowed_file, load_image, pil_to_b64, resize_keep_aspect
from models.gender_model import get_gender_classifier
from models.face_shape_model import get_face_shape_classifier
from models.recommendation_engine import get_recommendation_engine

hairstyle_bp = Blueprint("hairstyle", __name__)


@hairstyle_bp.post("/detect-faces")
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


@hairstyle_bp.post("/analyse")
def analyse():
    """
    Steps:
      1. Detect face at given index
      2. Classify gender — reject if male
      3. Classify face shape
      4. Return top-3 hairstyle recommendations enriched by Flan-T5
    """
    if "image" not in request.files:
        return jsonify({"error": "No image file provided."}), 400

    file = request.files["image"]
    face_index = int(request.form.get("face_index", 0))

    if not allowed_file(file.filename):
        return jsonify({"error": "Unsupported file format."}), 400

    pil_img = load_image(file)
    pil_img = resize_keep_aspect(pil_img, max_side=1024)

    # Step 1: Detect face
    detector = get_face_detector()
    det_result = detector.detect(pil_img)

    if det_result["face_count"] == 0:
        return jsonify({"error": "No face detected. Please upload a clear photo."}), 422

    if face_index >= det_result["face_count"]:
        return jsonify({"error": f"Face index {face_index} out of range."}), 422

    selected_face_data = det_result["faces"][face_index]
    face_crop = selected_face_data["_crop_pil"]

    # Step 2: Gender check
    gender_clf = get_gender_classifier()
    gender_result = gender_clf.predict(face_crop)

    if gender_result["gender"] == "Male":
        return jsonify({
            "error": "HairVista AI is designed exclusively for female users.",
            "gender": "Male",
            "confidence": gender_result["confidence"],
        }), 422

    # Step 3: Face shape — use tight crop (no hair padding) for accurate measurements
    bbox = selected_face_data["bbox"]
    tight_crop = pil_img.crop((
        bbox["x"], bbox["y"],
        bbox["x"] + bbox["w"], bbox["y"] + bbox["h"],
    ))
    face_shape_clf = get_face_shape_classifier()
    shape_result = face_shape_clf.predict(tight_crop)

    # Step 4: Enrich recommendations with Flan-T5
    engine = get_recommendation_engine()
    enriched_recs = []
    for rec in shape_result["recommendations"]:
        llm_desc = engine.enrich_hairstyle_recommendation(
            face_shape=shape_result["face_shape"],
            hairstyle_name=rec["name"],
            base_description=rec["description"],
        )
        enriched_recs.append({**rec, "llm_description": llm_desc})

    summary = engine.generate_overall_summary(face_shape=shape_result["face_shape"])

    return jsonify({
        "gender": gender_result["gender"],
        "gender_confidence": gender_result["confidence"],
        "face_shape": shape_result["face_shape"],
        "face_shape_confidence": shape_result["confidence"],
        "face_shape_probabilities": shape_result["probabilities"],
        "classification_method": shape_result.get("method", "unknown"),
        "measurements": shape_result.get("measurements"),
        "recommendations": enriched_recs,
        "summary": summary,
        "face_crop_b64": pil_to_b64(face_crop),
    })
