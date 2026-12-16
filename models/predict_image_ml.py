"""
StegaDetect - Image ML Inference Pipeline.

Feature extractors:
    SPAM-686 (Sealwatch).
    Full SRM (Sealwatch).

Classifier:
    XGBoost.

Implements the shared StegoDetector interface.

References:
    Pevny, Bas and Fridrich (2010).
    DOI: 10.1109/TIFS.2010.2045842

    Fridrich and Kodovsky (2012).
    DOI: 10.1109/TIFS.2012.2190402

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

from features.srm import (
    extract_srm_from_file,
    NUM_FEATURES as SRM_NUM_FEATURES,
    NUM_SUBMODELS as SRM_NUM_SUBMODELS,
    QS as SRM_QS,
    DIRECTIONAL as SRM_DIRECTIONAL,
)

from features.extract_image_features import (
    get_feature_spec,
)

from evaluation.interface import (
    StegoDetector,
    Prediction,
)


# ==========================================
# 1. CONFIGURATION
# ==========================================

ROOT_DIR = Path(__file__).resolve().parents[1]

DEFAULT_MODEL_DIR = (
    ROOT_DIR / "models" / "image_ml_spam_benchmark"
)


# ==========================================
# 2. IMAGE ML DETECTOR
# ==========================================

class ImageMLDetector(StegoDetector):

    name = "SPAM-686 + XGBoost"
    modality = "image"

    def __init__(
        self,
        model_dir: str | Path = DEFAULT_MODEL_DIR,
        feature_extractor: str = "spam",
        n_jobs: int = 4,
        model_path: Optional[str | Path] = None,
        config_path: Optional[str | Path] = None,
    ):

        self.feature_extractor = feature_extractor

        self.feature_spec = get_feature_spec(
            feature_extractor
        )

        self.feature_dimension = (
            self.feature_spec["dimension"]
        )

        self.name = (
            f"{self.feature_spec['name']} + XGBoost"
        )

        if (
            isinstance(n_jobs, bool)
            or not isinstance(n_jobs, int)
            or n_jobs < 1
        ):
            raise ValueError(
                "n_jobs must be a positive integer."
            )

        self.n_jobs = n_jobs

        self.model_dir = Path(model_dir)

        self.model_path = (
            Path(model_path)
            if model_path is not None
            else self.model_dir
            / f"{feature_extractor}_xgboost.json"
        )

        self.config_path = (
            Path(config_path)
            if config_path is not None
            else self.model_dir
            / f"{feature_extractor}_xgboost_config.json"
        )

        # --------------------------------------
        # 2.1. Check required artifacts
        # --------------------------------------

        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"Model not found: {self.model_path}"
            )

        if not self.config_path.is_file():
            raise FileNotFoundError(
                f"Config not found: {self.config_path}"
            )

        # --------------------------------------
        # 2.2. Load model configuration
        # --------------------------------------

        with self.config_path.open(
            "r",
            encoding="utf-8",
        ) as f:

            self.config = json.load(f)

        self._validate_config()

        self.threshold = float(
            self.config["classification_threshold"]
        )

        # --------------------------------------
        # 2.3. Load trained XGBoost model
        # --------------------------------------

        self.model = XGBClassifier()

        self.model.load_model(
            str(self.model_path)
        )

        self.model.set_params(
            device="cpu",
            n_jobs=self.n_jobs,
        )

        # --------------------------------------
        # 2.4. Validate model compatibility
        # --------------------------------------

        if (
            self.model.n_features_in_
            != self.feature_dimension
        ):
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
    # 3. CONFIGURATION VALIDATION
    # ======================================

    def _validate_config(self):

        expected = {
            "modality": "image",
            "classifier": "XGBClassifier",
            "feature_extractor": (
                self.feature_spec["name"]
            ),
            "feature_backend": "Sealwatch",
            "feature_dimension": (
                self.feature_dimension
            ),
            "feature_dtype": "float32",
            "label_mapping": {
                "cover": 0,
                "stego": 1,
            },
        }

        # --------------------------------------
        # 3.1. SPAM configuration
        # --------------------------------------

        if self.feature_extractor == "spam":

            expected.update({
                "spam_threshold_T": 3,
            })

        # --------------------------------------
        # 3.2. Full SRM configuration
        # --------------------------------------

        elif self.feature_extractor == "srm":

            expected.update({
                "srm_qs": [
                    list(q) for q in SRM_QS
                ],
                "srm_directional": (
                    SRM_DIRECTIONAL
                ),
                "srm_num_submodels": (
                    SRM_NUM_SUBMODELS
                ),
            })

        else:

            raise ValueError(
                "Unsupported feature extractor: "
                f"{self.feature_extractor}"
            )

        # --------------------------------------
        # 3.3. Validate configuration fields
        # --------------------------------------

        for key, value in expected.items():

            if self.config.get(key) != value:

                raise ValueError(
                    f"Incompatible configuration: {key}"
                )

        # --------------------------------------
        # 3.4. Validate classification threshold
        # --------------------------------------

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
    # 4. FEATURE EXTRACTION
    # ======================================

    def _extract_features(
        self,
        image_path: Path,
    ) -> np.ndarray:

        if self.feature_extractor == "spam":

            features = extract_spam_from_file(
                image_path
            )

        elif self.feature_extractor == "srm":

            features = extract_srm_from_file(
                image_path
            )

        else:

            raise ValueError(
                "Unsupported feature extractor: "
                f"{self.feature_extractor}"
            )

        features = np.asarray(features)

        expected_shape = (
            self.feature_dimension,
        )

        if features.shape != expected_shape:

            raise RuntimeError(
                f"Expected feature shape {expected_shape}, "
                f"got {features.shape}"
            )

        if features.dtype != np.float32:

            raise RuntimeError(
                "Expected float32 feature values."
            )

        if not np.isfinite(features).all():

            raise RuntimeError(
                "Features contain NaN or infinite values."
            )

        return features


    # ======================================
    # 5. MODEL PREDICTION
    # ======================================

    def predict_proba(
        self,
        file_path: str,
    ) -> float:

        image_path = Path(file_path)

        if not image_path.is_file():

            raise FileNotFoundError(
                f"Image not found: {image_path}"
            )

        # Reuse the same feature extraction
        # functions used during training.

        features = self._extract_features(
            image_path
        )

        X = features.reshape(
            1,
            self.feature_dimension,
        )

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
    # 6. SHARED PREDICTION INTERFACE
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

        score = self.predict_proba(
            file_path
        )

        return Prediction(
            label=int(score >= threshold),
            score=score,
            model_name=self.name,
            elapsed_sec=(
                time.perf_counter() - start_time
            ),
        )