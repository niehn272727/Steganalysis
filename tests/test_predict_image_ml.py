
"""
Unit tests for the Image ML inference pipeline.

Synthetic model artifacts are generated independently
for software testing only.
"""

import json

import numpy as np
import pytest

from PIL import Image
from xgboost import XGBClassifier

from evaluation.interface import Prediction, StegoDetector
from models.predict_image_ml import ImageMLDetector
from features.spam import NUM_FEATURES


# ==========================================
# 1. TEST FIXTURES
# ==========================================

@pytest.fixture(scope="module")
def model_dir(tmp_path_factory):

    directory = tmp_path_factory.mktemp("image_ml_model")

    rng = np.random.default_rng(42)

    X = rng.random(
        (80, NUM_FEATURES)
    ).astype(np.float32)

    y = np.array([0, 1] * 40)

    # Artificial signal for software testing.
    X[y == 1, :10] += 0.5

    model = XGBClassifier(
        n_estimators=20,
        max_depth=2,
        learning_rate=0.1,
        eval_metric="logloss",
        early_stopping_rounds=5,
        tree_method="hist",
        device="cpu",
        random_state=42,
        n_jobs=2,
    )

    model.fit(
        X[:60],
        y[:60],
        eval_set=[(X[60:], y[60:])],
        verbose=False,
    )

    model.save_model(
        str(directory / "spam_xgboost.json")
    )

    config = {
        "model_name": "SPAM-686 + XGBoost",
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
        "classification_threshold": 0.6,
        "best_iteration": int(model.best_iteration),
    }

    with (
        directory / "spam_xgboost_config.json"
    ).open("w", encoding="utf-8") as f:
        json.dump(config, f)

    return directory


@pytest.fixture(scope="module")
def detector(model_dir):
    return ImageMLDetector(model_dir=model_dir)


@pytest.fixture
def image_path(tmp_path):

    rng = np.random.default_rng(42)

    image = rng.integers(
        0, 256,
        size=(64, 64),
        dtype=np.uint8,
    )

    path = tmp_path / "sample.png"

    Image.fromarray(image).save(path)

    return path


# ==========================================
# 2. MODEL AND INTERFACE TESTS
# ==========================================

def test_shared_interface(detector):

    assert isinstance(detector, StegoDetector)
    assert detector.modality == "image"


def test_model_loading(detector):

    assert detector.model.n_features_in_ == 686

    assert detector.model.best_iteration == (
        detector.config["best_iteration"]
    )


def test_config_threshold(detector):

    assert detector.threshold == pytest.approx(0.6)


# ==========================================
# 3. PREDICTION TESTS
# ==========================================

def test_predict_proba(detector, image_path):

    score = detector.predict_proba(str(image_path))

    assert isinstance(score, float)
    assert np.isfinite(score)
    assert 0.0 <= score <= 1.0


def test_prediction_output(detector, image_path):

    result = detector.predict(str(image_path))

    assert isinstance(result, Prediction)
    assert result.label in (0, 1)
    assert result.model_name == detector.name
    assert result.elapsed_sec >= 0


def test_default_threshold(detector, image_path):

    result = detector.predict(str(image_path))

    assert result.label == int(
        result.score >= detector.threshold
    )


def test_custom_threshold(detector, image_path):

    result = detector.predict(
        str(image_path),
        threshold=0.8,
    )

    assert result.label == int(
        result.score >= 0.8
    )


def test_deterministic_prediction(detector, image_path):

    first = detector.predict_proba(str(image_path))
    second = detector.predict_proba(str(image_path))

    assert first == pytest.approx(second)


# ==========================================
# 4. INVALID INPUT TESTS
# ==========================================

def test_missing_image(detector, tmp_path):

    with pytest.raises(FileNotFoundError):
        detector.predict(
            str(tmp_path / "missing.png")
        )


def test_rgb_image(detector, tmp_path):

    path = tmp_path / "rgb.png"

    Image.new("RGB", (64, 64)).save(path)

    with pytest.raises(ValueError):
        detector.predict(str(path))


def test_small_image(detector, tmp_path):

    path = tmp_path / "small.png"

    Image.new("L", (2, 2)).save(path)

    with pytest.raises(ValueError):
        detector.predict(str(path))


@pytest.mark.parametrize(
    "threshold",
    [-0.1, 1.5, float("nan"), float("inf")],
)
def test_invalid_threshold(
    detector,
    image_path,
    threshold,
):

    with pytest.raises(ValueError):
        detector.predict(
            str(image_path),
            threshold=threshold,
        )


def test_missing_model(tmp_path):

    with pytest.raises(FileNotFoundError):
        ImageMLDetector(
            model_dir=tmp_path / "missing_model"
        )
