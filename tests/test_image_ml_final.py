from pathlib import Path

import pytest

from inference.engine import (
    MODEL_REGISTRY,
    get_detector,
    get_threshold,
    list_models,
)


@pytest.mark.parametrize(
    "model_id",
    ["spam_full", "srm_full"],
)
def test_full_model_registry(model_id):
    entry = MODEL_REGISTRY[model_id]

    assert entry["modality"] == "image"
    assert len(entry["files"]) == 2


@pytest.mark.parametrize(
    "model_id",
    ["spam_full", "srm_full"],
)
def test_full_model_available(model_id):
    models = {
        m["id"]: m for m in list_models()
    }

    assert models[model_id]["available"]
    assert models[model_id]["missing_files"] == []


@pytest.mark.parametrize(
    "model_id,expected",
    [
        ("spam_full", 0.6686973571777344),
        ("srm_full", 0.6683765053749084),
    ],
)
def test_full_model_threshold(model_id, expected):
    assert get_threshold(model_id) == pytest.approx(
        expected, abs=1e-12, rel=0
    )


@pytest.mark.parametrize(
    "model_id,dimension,iteration",
    [
        ("spam_full", 686, 998),
        ("srm_full", 34671, 999),
    ],
)
def test_full_model_features(
    model_id, dimension, iteration
):
    detector = get_detector(model_id)

    assert detector.feature_dimension == dimension
    assert detector.model.n_features_in_ == dimension
    assert detector.model.best_iteration == iteration


def test_srm_full_reuses_e0_checkpoint():
    detector = get_detector("srm_full")

    assert Path(detector.model_path).parent.name == (
        "E0_baseline_f1"
    )

    assert Path(detector.config_path).parent.name == (
        "E3_baseline_ba"
    )


@pytest.mark.parametrize(
    "full_id,pilot_id",
    [
        ("spam_full", "spam_optimized"),
        ("srm_full", "srm_optimized"),
    ],
)
def test_full_and_pilot_are_distinct(full_id, pilot_id):
    full = get_detector(full_id)
    pilot = get_detector(pilot_id)

    assert full is not pilot
    assert full.config_path != pilot.config_path
    assert full.model_path != pilot.model_path
