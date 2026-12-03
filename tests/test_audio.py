
import numpy as np
import pytest
import soundfile as sf

from evaluation.interface import Prediction
from features.audio_features import (
    entropy,
    read_audio,
    extract_features,
)
from inference.audio_detector import AudioDetector


@pytest.fixture
def valid_audio(tmp_path):
    rng = np.random.default_rng(42)

    samples = rng.integers(
        -10000,
        10000,
        size=48000,
        dtype=np.int16,
    )

    path = tmp_path / "valid_audio.wav"

    sf.write(
        str(path),
        samples,
        16000,
        subtype="PCM_16",
    )

    return path


def test_entropy():
    assert entropy([100, 0]) == pytest.approx(0.0)
    assert entropy([50, 50]) == pytest.approx(1.0)


def test_read_audio(valid_audio):
    samples, sr = read_audio(valid_audio)

    assert sr == 16000
    assert len(samples) == 48000


def test_baseline_features(valid_audio):
    features = extract_features(
        valid_audio,
        extended=False,
    )

    assert len(features) == 32
    assert np.isfinite(list(features.values())).all()


def test_extended_features(valid_audio):
    features = extract_features(
        valid_audio,
        extended=True,
    )

    assert len(features) == 64
    assert np.isfinite(list(features.values())).all()


def test_feature_consistency(valid_audio):
    baseline = extract_features(valid_audio)
    extended = extract_features(
        valid_audio,
        extended=True,
    )

    for name, value in baseline.items():
        assert extended[name] == pytest.approx(value)


def test_invalid_sample_rate(tmp_path):
    path = tmp_path / "invalid_rate.wav"

    sf.write(
        str(path),
        np.zeros(24000, dtype=np.int16),
        8000,
        subtype="PCM_16",
    )

    with pytest.raises(ValueError):
        read_audio(path)


def test_invalid_duration(tmp_path):
    path = tmp_path / "invalid_duration.wav"

    sf.write(
        str(path),
        np.zeros(16000, dtype=np.int16),
        16000,
        subtype="PCM_16",
    )

    with pytest.raises(ValueError):
        read_audio(path)


def test_invalid_channels(tmp_path):
    path = tmp_path / "stereo.wav"

    sf.write(
        str(path),
        np.zeros((48000, 2), dtype=np.int16),
        16000,
        subtype="PCM_16",
    )

    with pytest.raises(ValueError):
        read_audio(path)


def test_invalid_subtype(tmp_path):
    path = tmp_path / "float_audio.wav"

    sf.write(
        str(path),
        np.zeros(48000, dtype=np.float32),
        16000,
        subtype="FLOAT",
    )

    with pytest.raises(ValueError):
        read_audio(path)


def test_audio_inference(valid_audio):
    detector = AudioDetector()

    prediction = detector.predict(str(valid_audio))

    assert isinstance(prediction, Prediction)
    assert prediction.label in (0, 1)
    assert 0 <= prediction.score <= 1
    assert prediction.model_name == detector.name
    assert prediction.elapsed_sec >= 0

    expected_label = int(
        prediction.score >= detector.threshold
    )

    assert prediction.label == expected_label


def test_threshold_override(valid_audio):
    detector = AudioDetector()

    positive = detector.predict(
        str(valid_audio),
        threshold=0.0,
    )

    negative = detector.predict(
        str(valid_audio),
        threshold=1.0,
    )

    assert positive.label == 1
    assert negative.label == int(negative.score >= 1.0)
