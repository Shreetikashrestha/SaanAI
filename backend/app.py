import os

from flask import Flask
from flask_cors import CORS
from config import config
from routes.hairstyle import hairstyle_bp
from routes.hair_color import hair_color_bp

def create_app():
    app = Flask(__name__)
    app.config.from_object(config)

    CORS(app, resources={r"/api/*": {"origins": ["http://localhost:5173", "http://localhost:3000"]}})

    config.UPLOAD_FOLDER.mkdir(exist_ok=True)
    config.SAVED_MODELS_DIR.mkdir(exist_ok=True)

    app.register_blueprint(hairstyle_bp, url_prefix="/api/hairstyle")
    app.register_blueprint(hair_color_bp, url_prefix="/api/haircolor")

    @app.get("/api/health")
    def health():
        return {"status": "ok", "version": "1.0.0"}

    return app


if __name__ == "__main__":
    app = create_app()
    port = int(os.getenv("PORT", "5001"))
    app.run(debug=True, host="0.0.0.0", port=port)
