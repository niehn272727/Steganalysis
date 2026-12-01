
"""
StegaDetect - Image ML Inference Pipeline.

Feature extractor: SPAM-686 (Sealwatch).
Classifier: XGBoost.

Implements the shared StegoDetector interface.

References:
https://github.com/uibk-uncover/sealwatch
https://xgboost.readthedocs.io/en/stable/tutorials/saving_model.html
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Optional

import numpy as np

from xgboost import XGBClassifier

from features.spam import (
    extract_spam_from_file,
    NUM_FEATURES,
)

from evaluation.interface import (
    StegoDetector,
    Prediction,
)


ROOT_DIR = Path(__file__).resolve().parents[1]

DEFAULT_MODEL_DIR = (
    ROOT_DIR / "models" / "image_ml"
)


# ==========================================
# 1. IMAGE ML DETECTOR
# ==========================================

class ImageMLDetector(StegoDetector):

    name = "SPAM-686 + XGBoost"
    modality = "image"

    def __init__(
        self,
        model_dir: str | Path = DEFAULT_MODEL_DIR,
    ):
        self.model_dir = Path(model_dir)

        self.model_path = (
            self.model_dir / "spam_xgboost.json"
        )

        self.config_path = (
            self.model_dir / "spam_xgboost_config.json"
        )

        # Check required artifacts.
        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"Model not found: {self.model_path}"
            )

        if not self.config_path.is_file():
            raise FileNotFoundError(
                f"Config not found: {self.config_path}"
            )

        # Load model configuration.
        with self.config_path.open(
            "r", encoding="utf-8"
        ) as f:
            self.config = json.load(f)

        self._validate_config()

        self.threshold = float(
            self.config["classification_threshold"]
        )

        # Load trained XGBoost model.
        self.model = XGBClassifier()

        self.model.load_model(
            str(self.model_path)
        )

        self.model.set_params(
            device="cpu",
            n_jobs=4,
        )

        # Validate model compatibility.
        if self.model.n_features_in_ != NUM_FEATURES:
            raise ValueError(
                "Model feature dimension mismatch."
            )

        if self.model.best_iteration != int(
            self.config["best_iteration"]
        ):
            raise ValueError(
                "Model and configuration mismatch."
            )

    # ======================================
    # 2. CONFIGURATION VALIDATION
    # ======================================

    def _validate_config(self):

        expected = {
            "modality": "image",
            "classifier": "XGBClassifier",
            "feature_extractor": "SPAM-686",
            "feature_backend": "Sealwatch",
            "feature_dimension": NUM_FEATURES,
            "feature_dtype": "float32",
            "spam_threshold_T": 3,
            "label_mapping": {
                "cover": 0,
                "stego": 1,
            },
        }

        for key, value in expected.items():

            if self.config.get(key) != value:
                raise ValueError(
                    f"Incompatible configuration: {key}"
                )

        threshold = float(
            self.config["classification_threshold"]
        )

        if not np.isfinite(threshold):
            raise ValueError(
                "Classification threshold is not finite."
            )

        if not 0.0 <= threshold <= 1.0:
            raise ValueError(
                "Classification threshold must be in [0, 1]."
            )

    # ======================================
    # 3. FEATURE EXTRACTION AND PREDICTION
    # ======================================

    def predict_proba(self, file_path: str) -> float:

        image_path = Path(file_path)

        if not image_path.is_file():
            raise FileNotFoundError(
                f"Image not found: {image_path}"
            )

        # Reuse the official SPAM extraction pipeline.
        features = extract_spam_from_file(
            image_path
        )

        X = features.reshape(1, NUM_FEATURES)

        score = float(
            self.model.predict_proba(X)[0, 1]
        )

        if not np.isfinite(score):
            raise RuntimeError(
                "Model returned a non-finite score."
            )

        if not 0.0 <= score <= 1.0:
            raise RuntimeError(
                "Model score is outside [0, 1]."
            )

        return score

    # ======================================
    # 4. SHARED PREDICTION INTERFACE
    # ======================================

    def predict(
        self,
        file_path: str,
        threshold: Optional[float] = None,
    ) -> Prediction:

        start_time = time.perf_counter()

        # Use the threshold selected on Validation.
        if threshold is None:
            threshold = self.threshold

        threshold = float(threshold)

        if (
            not np.isfinite(threshold)
            or not 0.0 <= threshold <= 1.0
        ):
            raise ValueError(
                "Threshold must be finite and in [0, 1]."
            )

        score = self.predict_proba(file_path)

        return Prediction(
            label=int(score >= threshold),
            score=score,
            model_name=self.name,
            elapsed_sec=(
                time.perf_counter() - start_time
            ),
        )
