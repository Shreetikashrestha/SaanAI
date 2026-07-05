import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent

class Config:
    SECRET_KEY = os.getenv("SECRET_KEY", "hairvista-secret-2024")
    MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16 MB upload limit
    UPLOAD_FOLDER = BASE_DIR / "uploads"
    SAVED_MODELS_DIR = BASE_DIR / "saved_models"
    ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}

    # Gemini API
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

    # OpenAI Images API for realistic image edits / inpainting
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
    OPENAI_IMAGE_MODEL = os.getenv("OPENAI_IMAGE_MODEL", "gpt-image-2")

    # Model paths
    FACE_SHAPE_MODEL_PATH = SAVED_MODELS_DIR / "face_shape_vit.pth"
    GENDER_MODEL_PATH = SAVED_MODELS_DIR / "gender_classifier.pth"
    FACE_LANDMARKER_PATH = SAVED_MODELS_DIR / "face_landmarker.task"

    # Face shape classes
    FACE_SHAPE_CLASSES = ["Heart", "Oblong", "Oval", "Round", "Square"]

    # Skin tone categories
    SKIN_TONE_CATEGORIES = ["Fair", "Light", "Medium", "Olive", "Brown", "Dark"]

    # Hair colours palette (name → hex)
    HAIR_COLOR_PALETTE = {
        "Platinum Blonde":  "#F0E6C8",
        "Ash Blonde":       "#C9B99A",
        "Golden Blonde":    "#D4A843",
        "Honey Blonde":     "#C48A2D",
        "Strawberry Blonde":"#C97B4B",
        "Light Brown":      "#8B6347",
        "Medium Brown":     "#6B4226",
        "Dark Brown":       "#3B2212",
        "Warm Black":       "#1C1008",
        "Jet Black":        "#0A0A0A",
        "Auburn":           "#7B3226",
        "Copper Red":       "#B5451B",
        "Burgundy":         "#6E1A2E",
        "Caramel":          "#A0522D",
        "Chestnut":         "#954535",
        "Ombre Brown":      "#8B6347",
        "Silver Grey":      "#A9A9A9",
        "Rose Gold":        "#E8B4A0",
    }

config = Config()
