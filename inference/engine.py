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
    "spam_optimized": {
        "name": "SPAM-686 + XGBoost (E5 Optimized)",
        "modality": "image",
        "files": [
            "models/image_ml_optimization/pilot/spam/E5_balanced_ba/spam_xgboost.json",
            "models/image_ml_optimization/pilot/spam/E5_balanced_ba/spam_xgboost_config.json",
        ],
    },
    "srm_optimized": {
        "name": "Full SRM + XGBoost (E3 Optimized)",
        "modality": "image",
        "files": [
            "models/image_ml_optimization/pilot/srm/E3_baseline_ba/srm_xgboost.json",
            "models/image_ml_optimization/pilot/srm/E3_baseline_ba/srm_xgboost_config.json",
        ],
    },
    "spam_full": {
        "name": "SPAM-686 + XGBoost (Full E3)",
        "modality": "image",
        "files": [
            "models/image_ml_optimization/full/spam/E3_baseline_ba/spam_xgboost.json",
            "models/image_ml_optimization/full/spam/E3_baseline_ba/spam_xgboost_config.json",
        ],
    },
    "srm_full": {
        "name": "Full SRM + XGBoost (Full E3)",
        "modality": "image",
        "files": [
            "models/image_ml_optimization/full/srm/E0_baseline_f1/srm_xgboost.json",
            "models/image_ml_optimization/full/srm/E3_baseline_ba/srm_xgboost_config.json",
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
    "cnn_full": {
        "name": "Yedroudj-Net (Full E1)",
        "modality": "image",
        "files": [
            "models/image_cnn_optimization/E1_balanced_full/best_model.pth",
            "models/image_cnn_optimization/E1_balanced_full/yedroudj_config.json",
        ],
    },
    "audio_optimized": {
        "name": "Audio XGBoost (E4 Optimized)",
        "modality": "audio",
        "files": [
            "models/audio_optimization/E4_weighted_ba/audio_xgboost.json",
            "models/audio_optimization/E4_weighted_ba/audio_config.json",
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


@lru_cache(maxsize=10)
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

    if model_id in {"spam_optimized", "srm_optimized"}:
        from models.predict_image_ml import ImageMLDetector

        feature = "spam" if model_id == "spam_optimized" else "srm"
        model_dir = ROOT_DIR / MODEL_REGISTRY[model_id]["files"][0]

        return ImageMLDetector(
            model_dir=model_dir.parent,
            feature_extractor=feature,
            n_jobs=2,
        )

    if model_id in {"spam_full", "srm_full"}:
        from models.predict_image_ml import ImageMLDetector

        feature = "spam" if model_id == "spam_full" else "srm"
        files = MODEL_REGISTRY[model_id]["files"]

        return ImageMLDetector(
            model_dir=(ROOT_DIR / files[0]).parent,
            feature_extractor=feature,
            n_jobs=2,
            model_path=ROOT_DIR / files[0],
            config_path=ROOT_DIR / files[1],
        )

    if model_id == "cnn":
        from models.predict_image_cnn import ImageCNNDetector

        return ImageCNNDetector(
            model_dir=ROOT_DIR / "models/image_cnn",
            device="cpu",
        )

    if model_id == "cnn_full":
        from models.predict_image_cnn import ImageCNNDetector

        files = MODEL_REGISTRY[model_id]["files"]

        return ImageCNNDetector(
            model_dir=(ROOT_DIR / files[0]).parent,
            checkpoint_path=ROOT_DIR / files[0],
            config_path=ROOT_DIR / files[1],
            device="cpu",
        )

    if model_id == "audio_optimized":
        from inference.audio_detector import AudioDetector

        files = MODEL_REGISTRY[model_id]["files"]

        return AudioDetector(
            model_path=ROOT_DIR / files[0],
            config_path=ROOT_DIR / files[1],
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

    prediction = detector.predict(str(file_path))

    if model_id in {
        "spam_optimized",
        "srm_optimized",
        "audio_optimized",
        "spam_full",
        "srm_full",
        "cnn_full",
    }:
        return Prediction(
            label=prediction.label,
            score=prediction.score,
            model_name=MODEL_REGISTRY[model_id]["name"],
            elapsed_sec=prediction.elapsed_sec,
        )

    return prediction


def get_threshold(model_id):
    return float(get_detector(model_id).threshold)
