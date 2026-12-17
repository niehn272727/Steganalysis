"""Tests for Stage 3 Audio XGBoost Optimization."""

from pathlib import Path

import json
import numpy as np
import pytest
import soundfile as sf

from evaluation.interface import Prediction
from features.audio_features import extract_features
from inference.audio_detector import AudioDetector


ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = (
    ROOT / "models/audio_optimization/E4_weighted_ba"
)

MODEL_PATH = MODEL_DIR / "audio_xgboost.json"
CONFIG_PATH = MODEL_DIR / "audio_config.json"


@pytest.fixture(scope="module")
def detector():
    return AudioDetector(
        model_path=MODEL_PATH,
        config_path=CONFIG_PATH
    )


@pytest.fixture
def valid_audio(tmp_path):
    rng = np.random.default_rng(42)

    samples = rng.integers(
        -10000,
        10000,
        size=48000,
        dtype=np.int16
    )

    path = tmp_path / "valid_audio.wav"

    sf.write(
        str(path),
        samples,
        16000,
        subtype="PCM_16"
    )

    return path


def test_model_artifacts():
    assert MODEL_PATH.is_file()
    assert CONFIG_PATH.is_file()


def test_model_configuration(detector):
    assert detector.name == "Audio XGBoost E4_weighted_ba"
    assert detector.extended is False
    assert len(detector.feature_names) == 32

    assert detector.threshold == pytest.approx(
        0.5009183883666992
    )

    assert detector.model.n_features_in_ == 32


def test_feature_order(detector, valid_audio):
    features = extract_features(
        valid_audio,
        extended=False
    )

    assert list(features.keys()) == detector.feature_names

    assert np.isfinite(
        list(features.values())
    ).all()


def test_optimized_inference(detector, valid_audio):
    prediction = detector.predict(str(valid_audio))

    assert isinstance(prediction, Prediction)
    assert prediction.label in (0, 1)
    assert 0 <= prediction.score <= 1
    assert prediction.model_name == detector.name
    assert prediction.elapsed_sec >= 0

    assert prediction.label == int(
        prediction.score >= detector.threshold
    )


def test_threshold_override(detector, valid_audio):
    positive = detector.predict(
        str(valid_audio),
        threshold=0.0
    )

    negative = detector.predict(
        str(valid_audio),
        threshold=1.0
    )

    assert positive.label == 1

    assert negative.label == int(
        negative.score >= 1.0
    )


@pytest.mark.parametrize("threshold", [-0.1, 1.1])
def test_invalid_threshold(
    detector, valid_audio, threshold
):
    with pytest.raises(ValueError):
        detector.predict(
            str(valid_audio),
            threshold=threshold
        )


def test_invalid_audio(detector, tmp_path):
    path = tmp_path / "invalid.wav"

    sf.write(
        str(path),
        np.zeros(24000, dtype=np.int16),
        8000,
        subtype="PCM_16"
    )

    with pytest.raises(ValueError):
        detector.predict(str(path))


def test_missing_model(tmp_path):
    with pytest.raises(FileNotFoundError):
        AudioDetector(
            model_path=tmp_path / "missing.json",
            config_path=CONFIG_PATH
        )


def test_missing_config(tmp_path):
    with pytest.raises(FileNotFoundError):
        AudioDetector(
            model_path=MODEL_PATH,
            config_path=tmp_path / "missing.json"
        )


def test_invalid_config(tmp_path):
    config = json.loads(CONFIG_PATH.read_text())

    config["threshold"] = 1.5

    path = tmp_path / "invalid_config.json"
    path.write_text(json.dumps(config))

    with pytest.raises(ValueError):
        AudioDetector(
            model_path=MODEL_PATH,
            config_path=path
        )


def test_default_model_preserved():
    detector = AudioDetector()

    assert detector.threshold == pytest.approx(
        0.32919636368751526
    )

    assert detector.name == "Audio XGBoost baseline"