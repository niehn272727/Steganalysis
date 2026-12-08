"""Unified inference engine for StegaDetect."""

from functools import lru_cache
from pathlib import Path

from evaluation.interface import Prediction
from inference.validate import validate_input

ROOT_DIR = Path(__file__).resolve().parents[1]

MODEL_REGISTRY = {
    "spam": {
        "name": "SPAM-686 + XGBoost",
        "modality": "image",
        "files": [
            "models/image_ml_spam_benchmark/spam_xgboost.json",
            "models/image_ml_spam_benchmark/spam_xgboost_config.json",
        ],
    },
    "srm": {
        "name": "Full SRM + XGBoost",
        "modality": "image",
        "files": [
            "models/image_ml_srm_pilot/srm_xgboost.json",
            "models/image_ml_srm_pilot/srm_xgboost_config.json",
        ],
    },
    "cnn": {
        "name": "Yedroudj-Net",
        "modality": "image",
        "files": [
            "models/image_cnn/best_model.pth",
            "models/image_cnn/yedroudj_config.json",
        ],
    },
    "audio": {
        "name": "Audio XGBoost",
        "modality": "audio",
        "files": [
            "models/audio_xgboost.json",
            "models/audio_config.json",
        ],
    },
}


def missing_files(model_id):
    if model_id not in MODEL_REGISTRY:
        raise ValueError("Unknown model: " + model_id)

    return [
        path
        for path in MODEL_REGISTRY[model_id]["files"]
        if not (ROOT_DIR / path).is_file()
    ]


def list_models():
    models = []

    for model_id, info in MODEL_REGISTRY.items():
        missing = missing_files(model_id)

        models.append({
            "id": model_id,
            "name": info["name"],
            "modality": info["modality"],
            "available": not missing,
            "missing_files": missing,
        })

    return models


@lru_cache(maxsize=4)
def get_detector(model_id):
    missing = missing_files(model_id)

    if missing:
        raise FileNotFoundError(
            "Missing model files: " + ", ".join(missing)
        )

    if model_id == "spam":
        from models.predict_image_ml import ImageMLDetector

        return ImageMLDetector(
            model_dir=ROOT_DIR / "models/image_ml_spam_benchmark",
            feature_extractor="spam",
            n_jobs=2,
        )

    if model_id == "srm":
        from models.predict_image_ml import ImageMLDetector

        return ImageMLDetector(
            model_dir=ROOT_DIR / "models/image_ml_srm_pilot",
            feature_extractor="srm",
            n_jobs=2,
        )

    if model_id == "cnn":
        from models.predict_image_cnn import ImageCNNDetector

        return ImageCNNDetector(
            model_dir=ROOT_DIR / "models/image_cnn",
            device="cpu",
        )

    if model_id == "audio":
        from inference.audio_detector import AudioDetector

        return AudioDetector()

    raise ValueError("Unknown model: " + model_id)


def predict_file(file_path, model_id) -> Prediction:
    if model_id not in MODEL_REGISTRY:
        raise ValueError("Unknown model: " + model_id)

    modality = validate_input(str(file_path))
    expected = MODEL_REGISTRY[model_id]["modality"]

    if modality != expected:
        raise ValueError(
            f"Model {model_id} requires {expected}, got {modality}"
        )

    detector = get_detector(model_id)

    return detector.predict(str(file_path))


def get_threshold(model_id):
    return float(get_detector(model_id).threshold)
