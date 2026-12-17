import pytest

from inference.engine import (
    MODEL_REGISTRY,
    list_models,
    get_detector,
    get_threshold,
)


def test_audio_optimized_registry():
    info = MODEL_REGISTRY["audio_optimized"]
    assert info["modality"] == "audio"
    assert len(info["files"]) == 2


def test_audio_optimized_available():
    models = {
        m["id"]: m for m in list_models()
    }
    assert models["audio_optimized"]["available"]
    assert not models["audio_optimized"]["missing_files"]


def test_audio_optimized_threshold():
    assert get_threshold(
        "audio_optimized"
    ) == pytest.approx(
        0.5009183883666992, abs=1e-12, rel=0
    )


def test_audio_optimized_features():
    detector = get_detector("audio_optimized")
    assert len(detector.feature_names) == 32
    assert detector.extended is False


def test_audio_baseline_preserved():
    baseline = get_detector("audio")
    optimized = get_detector("audio_optimized")

    assert baseline is not optimized
    assert get_threshold("audio") == pytest.approx(
        0.32919636368751526, abs=1e-12, rel=0
    )
    assert baseline.feature_names == optimized.feature_names
