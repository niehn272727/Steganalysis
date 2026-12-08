"""
StegaDetect - Full SRM inference integration tests.

References:
    Fridrich and Kodovsky (2012).
    DOI: 10.1109/TIFS.2012.2190402

    https://github.com/uibk-uncover/sealwatch
    https://xgboost.readthedocs.io/

Synthetic models are used for software testing only.
"""

import json
import shutil

import numpy as np
import pytest

from PIL import Image
from xgboost import XGBClassifier

from evaluation.interface import (
    Prediction,
    StegoDetector,
)

from models.predict_image_ml import ImageMLDetector

from features.srm import (
    extract_srm_from_file,
    NUM_FEATURES,
    NUM_SUBMODELS,
    QS,
    DIRECTIONAL,
)


# ==========================================
# 1. TEST FIXTURES
# ==========================================

@pytest.fixture(scope="module")
def model_dir(tmp_path_factory):

    directory = tmp_path_factory.mktemp(
        "image_srm_model"
    )

    rng = np.random.default_rng(42)

    X = rng.random(
        (40, NUM_FEATURES),
        dtype=np.float32,
    )

    y = np.array([0, 1] * 20)

    # Artificial signal for software testing.
    X[y == 1, :20] += 0.5

    model = XGBClassifier(
        n_estimators=10,
        max_depth=2,
        max_bin=16,
        learning_rate=0.1,
        eval_metric="logloss",
        early_stopping_rounds=3,
        tree_method="hist",
        device="cpu",
        random_state=42,
        n_jobs=2,
    )

    model.fit(
        X[:30],
        y[:30],
        eval_set=[
            (X[30:], y[30:])
        ],
        verbose=False,
    )

    model.save_model(
        str(directory / "srm_xgboost.json")
    )

    config = {
        "model_name": "Full SRM + XGBoost",
        "modality": "image",
        "classifier": "XGBClassifier",
        "feature_extractor": "Full SRM",
        "feature_backend": "Sealwatch",
        "feature_dimension": NUM_FEATURES,
        "feature_dtype": "float32",
        "srm_qs": [
            list(q) for q in QS
        ],
        "srm_directional": DIRECTIONAL,
        "srm_num_submodels": NUM_SUBMODELS,
        "label_mapping": {
            "cover": 0,
            "stego": 1,
        },
        "classification_threshold": 0.6,
        "best_iteration": int(
            model.best_iteration
        ),
    }

    config_path = (
        directory / "srm_xgboost_config.json"
    )

    config_path.write_text(
        json.dumps(config, indent=4),
        encoding="utf-8",
    )

    return directory


@pytest.fixture(scope="module")
def detector(model_dir):

    return ImageMLDetector(
        model_dir=model_dir,
        feature_extractor="srm",
        n_jobs=2,
    )


@pytest.fixture
def image_path(tmp_path):

    rng = np.random.default_rng(42)

    image = rng.integers(
        0,
        256,
        size=(256, 256),
        dtype=np.uint8,
    )

    path = tmp_path / "sample.pgm"

    Image.fromarray(image).save(path)

    return path


# ==========================================
# 2. MODEL AND INTERFACE TESTS
# ==========================================

def test_srm_shared_interface(detector):

    assert isinstance(
        detector,
        StegoDetector,
    )

    assert detector.modality == "image"

    assert detector.name == (
        "Full SRM + XGBoost"
    )

    assert detector.feature_extractor == "srm"


def test_srm_model_loading(detector):

    assert detector.feature_dimension == 34671

    assert detector.model.n_features_in_ == 34671

    assert detector.model.best_iteration == (
        detector.config["best_iteration"]
    )

    assert detector.model.get_params()["n_jobs"] == 2


def test_srm_config_threshold(detector):

    assert detector.threshold == pytest.approx(
        0.6
    )


def test_srm_feature_extraction(
    detector,
    image_path,
):

    features = detector._extract_features(
        image_path
    )

    assert features.shape == (34671,)

    assert features.dtype == np.float32

    assert np.isfinite(features).all()

    expected = extract_srm_from_file(
        image_path
    )

    np.testing.assert_array_equal(
        features,
        expected,
    )


# ==========================================
# 3. PREDICTION TESTS
# ==========================================

def test_srm_predict_proba(
    detector,
    image_path,
):

    score = detector.predict_proba(
        str(image_path)
    )

    assert isinstance(score, float)

    assert np.isfinite(score)

    assert 0.0 <= score <= 1.0


def test_srm_prediction_output(
    detector,
    image_path,
):

    result = detector.predict(
        str(image_path)
    )

    assert isinstance(result, Prediction)

    assert result.label in (0, 1)

    assert result.model_name == (
        "Full SRM + XGBoost"
    )

    assert result.elapsed_sec >= 0


def test_srm_default_threshold(
    detector,
    image_path,
):

    result = detector.predict(
        str(image_path)
    )

    assert result.label == int(
        result.score >= detector.threshold
    )


def test_srm_custom_threshold(
    detector,
    image_path,
):

    result = detector.predict(
        str(image_path),
        threshold=0.8,
    )

    assert result.label == int(
        result.score >= 0.8
    )


def test_srm_deterministic_prediction(
    detector,
    image_path,
):

    first = detector.predict_proba(
        str(image_path)
    )

    second = detector.predict_proba(
        str(image_path)
    )

    assert first == pytest.approx(
        second,
        abs=1e-8,
    )


def test_srm_direct_prediction_consistency(
    detector,
    image_path,
):

    features = extract_srm_from_file(
        image_path
    )

    X = features.reshape(
        1,
        NUM_FEATURES,
    )

    expected = float(
        detector.model.predict_proba(X)[0, 1]
    )

    actual = detector.predict_proba(
        str(image_path)
    )

    assert actual == pytest.approx(
        expected,
        abs=1e-8,
    )


# ==========================================
# 4. INVALID IMAGE TESTS
# ==========================================

def test_srm_missing_image(
    detector,
    tmp_path,
):

    with pytest.raises(FileNotFoundError):

        detector.predict(
            str(tmp_path / "missing.pgm")
        )


def test_srm_rgb_image(
    detector,
    tmp_path,
):

    path = tmp_path / "rgb.png"

    Image.new(
        "RGB",
        (256, 256),
    ).save(path)

    with pytest.raises(ValueError):

        detector.predict(str(path))


def test_srm_small_image(
    detector,
    tmp_path,
):

    path = tmp_path / "small.png"

    Image.new(
        "L",
        (2, 2),
    ).save(path)

    with pytest.raises(ValueError):

        detector.predict(str(path))


# ==========================================
# 5. INVALID THRESHOLD TESTS
# ==========================================

@pytest.mark.parametrize(
    "threshold",
    [
        -0.1,
        1.5,
        float("nan"),
        float("inf"),
    ],
)
def test_srm_invalid_threshold(
    detector,
    image_path,
    threshold,
):

    with pytest.raises(ValueError):

        detector.predict(
            str(image_path),
            threshold=threshold,
        )


# ==========================================
# 6. MODEL CONFIGURATION VALIDATION
# ==========================================

def test_srm_missing_model(tmp_path):

    with pytest.raises(FileNotFoundError):

        ImageMLDetector(
            model_dir=tmp_path / "missing_model",
            feature_extractor="srm",
        )


def test_srm_missing_config(
    model_dir,
    tmp_path,
):

    shutil.copy2(
        model_dir / "srm_xgboost.json",
        tmp_path / "srm_xgboost.json",
    )

    with pytest.raises(FileNotFoundError):

        ImageMLDetector(
            model_dir=tmp_path,
            feature_extractor="srm",
        )


@pytest.mark.parametrize(
    "key, invalid_value",
    [
        ("feature_dimension", 686),
        ("feature_extractor", "SPAM-686"),
        ("feature_backend", "unknown"),
        ("feature_dtype", "float64"),
        ("srm_num_submodels", 100),
        ("srm_qs", [[1]]),
        ("srm_directional", False),
        (
            "label_mapping",
            {"cover": 1, "stego": 0},
        ),
    ],
)
def test_srm_invalid_config(
    model_dir,
    tmp_path,
    key,
    invalid_value,
):

    shutil.copy2(
        model_dir / "srm_xgboost.json",
        tmp_path / "srm_xgboost.json",
    )

    config = json.loads(
        (
            model_dir / "srm_xgboost_config.json"
        ).read_text(encoding="utf-8")
    )

    config[key] = invalid_value

    (
        tmp_path / "srm_xgboost_config.json"
    ).write_text(
        json.dumps(config),
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="Incompatible configuration",
    ):

        ImageMLDetector(
            model_dir=tmp_path,
            feature_extractor="srm",
        )


def test_srm_best_iteration_mismatch(
    model_dir,
    tmp_path,
):

    shutil.copy2(
        model_dir / "srm_xgboost.json",
        tmp_path / "srm_xgboost.json",
    )

    config = json.loads(
        (
            model_dir / "srm_xgboost_config.json"
        ).read_text(encoding="utf-8")
    )

    config["best_iteration"] += 1

    (
        tmp_path / "srm_xgboost_config.json"
    ).write_text(
        json.dumps(config),
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="Model and configuration mismatch",
    ):

        ImageMLDetector(
            model_dir=tmp_path,
            feature_extractor="srm",
        )


# ==========================================
# 7. INVALID DETECTOR PARAMETERS
# ==========================================

def test_unsupported_feature_extractor(
    model_dir,
):

    with pytest.raises(ValueError):

        ImageMLDetector(
            model_dir=model_dir,
            feature_extractor="unknown",
        )


@pytest.mark.parametrize(
    "n_jobs",
    [0, -1, 1.5, True],
)
def test_invalid_cpu_threads(
    model_dir,
    n_jobs,
):

    with pytest.raises(ValueError):

        ImageMLDetector(
            model_dir=model_dir,
            feature_extractor="srm",
            n_jobs=n_jobs,
        )
