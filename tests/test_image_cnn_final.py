"""Regression tests for the deployed Stage 3 CNN."""

import json
from pathlib import Path

import pandas as pd
import pytest

from inference.engine import (
    MODEL_REGISTRY,
    get_detector,
    get_threshold,
    missing_files,
    predict_file,
)

from inference.stage3_view import load_stage3

ROOT = Path(__file__).resolve().parents[1]

MODEL_ID = "cnn_full"
THRESHOLD = 0.5282148122787476
TOLERANCE = 1e-3

OUTPUT = (
    ROOT / "results/final_integration"
    / "image_cnn/cnn_full"
)


def test_cnn_full_registry():
    assert MODEL_ID in MODEL_REGISTRY
    assert missing_files(MODEL_ID) == []


def test_cnn_full_checkpoint():
    detector = get_detector(MODEL_ID)

    assert detector is not None

    assert get_threshold(MODEL_ID) == pytest.approx(
        THRESHOLD, abs=1e-12, rel=0
    )


@pytest.mark.parametrize("filename", [
    "cover_3.pgm",
    "suniward_3.pgm",
])
def test_cnn_full_prediction(filename):
    path = ROOT / "data/demo_samples" / filename

    assert path.is_file()

    result = predict_file(path, MODEL_ID)

    assert result.label in (0, 1)
    assert 0 <= result.score <= 1

    assert result.label == int(
        result.score >= THRESHOLD
    )

    assert result.model_name == (
        MODEL_REGISTRY[MODEL_ID]["name"]
    )


def test_cnn_full_consistency():
    data = pd.read_csv(
        OUTPUT / "inference_consistency.csv"
    )

    assert len(data) == 4500
    assert data["sample_id"].is_unique

    assert data["true_label"].value_counts().to_dict() == {
        0: 1500,
        1: 3000,
    }

    differences = abs(
        data["benchmark_score"] - data["engine_score"]
    )

    assert (differences <= TOLERANCE).all()

    assert (
        (data["engine_score"] >= THRESHOLD).astype(int)
        == data["engine_label"]
    ).all()

    assert (
        (data["benchmark_score"] >= THRESHOLD).astype(int)
        == data["benchmark_label"]
    ).all()

    matches = (
        data["benchmark_label"] == data["engine_label"]
    )

    assert int(matches.sum()) == 4499


def test_cnn_full_threshold_crossing():
    data = pd.read_csv(
        OUTPUT / "inference_consistency.csv"
    )

    mismatches = data[
        data["benchmark_label"] != data["engine_label"]
    ]

    assert len(mismatches) == 1

    row = mismatches.iloc[0]

    assert row["sample_id"] == "img_8582_cover"
    assert row["true_label"] == 0
    assert row["benchmark_label"] == 0
    assert row["engine_label"] == 1

    assert (
        row["benchmark_score"]
        < THRESHOLD
        <= row["engine_score"]
    )

    assert abs(
        row["benchmark_score"] - THRESHOLD
    ) <= TOLERANCE

    assert abs(
        row["engine_score"] - THRESHOLD
    ) <= TOLERANCE


def test_cnn_full_deployment_assessment():
    summary = json.loads(
        (OUTPUT / "summary.json").read_text()
    )

    assessment = json.loads(
        (OUTPUT / "deployment_assessment.json").read_text()
    )

    assert summary["status"] == "FAIL"

    assert assessment["strict_consistency"] == "FAIL"

    assert assessment["deployment_status"] == (
        "PASS_WITH_WARNING"
    )

    assert assessment["threshold_modified"] is False

    assert assessment["acceptance_policy"] == (
        "post_hoc_deployment_assessment"
    )

    assert assessment["label_agreement"] == pytest.approx(
        4499 / 4500
    )

    assert assessment["near_threshold_mismatches"] == 1


def test_cnn_full_stage3_dashboard():
    data = load_stage3()

    model = next(
        m for m in data["models"]
        if m["model_id"] == MODEL_ID
    )

    assert model["verified"] is False
    assert model["deployment_status"] == "PASS_WITH_WARNING"

    assert model["test"]["balanced_accuracy"] == pytest.approx(
        0.7198333333333333
    )

    cpu = model["verification"]["engine_metrics"]

    assert cpu["balanced_accuracy"] == pytest.approx(
        0.7195
    )

    assert cpu["fp"] == model["test"]["fp"] + 1
    assert cpu["fn"] == model["test"]["fn"]
