"""Regression tests for final external Cover benchmarks."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results/final_integration/external"

MODELS = {
    "spam_full": ("image", 16, 34, 0.6686973571777344),
    "srm_full": ("image", 18, 32, 0.6683765053749084),
    "audio_optimized": ("audio", 22, 28, 0.5009183883666992),
    "cnn_full": ("image", 30, 20, 0.5282148122787476),
}

FIGURES = [
    "image_cover_comparison.png",
    "image_cover_confusion.png",
    "fpr_reduction.png",
    "audio_cover_comparison.png",
    "final_inference_time.png",
]


@pytest.mark.parametrize("model_id", MODELS)
def test_model_artifacts(model_id):
    for filename in [
        "predictions.csv",
        "metrics.csv",
        "summary.json",
    ]:
        assert (BASE / model_id / filename).is_file()


@pytest.mark.parametrize("model_id", MODELS)
def test_prediction_consistency(model_id):
    modality, tn, fp, threshold = MODELS[model_id]

    df = pd.read_csv(
        BASE / model_id / "predictions.csv"
    )

    assert len(df) == 50
    assert df["sample_id"].is_unique
    assert df["file_path"].is_unique
    assert set(df["label"]) == {0}
    assert set(df["modality"]) == {modality}
    assert set(df["model_id"]) == {model_id}
    assert set(df["split"]) == {"external_test"}

    assert np.isfinite(df["score"]).all()
    assert df["score"].between(0, 1).all()

    assert np.allclose(
        df["threshold"],
        threshold,
        atol=1e-12,
        rtol=0,
    )

    expected = (df["score"] >= threshold).astype(int)

    assert (expected == df["predicted_label"]).all()
    assert int((expected == 0).sum()) == tn
    assert int((expected == 1).sum()) == fp

    assert (
        df["correct"] == (expected == 0)
    ).all()


@pytest.mark.parametrize("model_id", MODELS)
def test_metrics_consistency(model_id):
    modality, tn, fp, threshold = MODELS[model_id]

    df = pd.read_csv(
        BASE / model_id / "predictions.csv"
    )

    metrics = pd.read_csv(
        BASE / model_id / "metrics.csv"
    ).iloc[0]

    assert metrics["model_id"] == model_id
    assert metrics["samples"] == 50
    assert metrics["tn"] == tn
    assert metrics["fp"] == fp
    assert np.isclose(metrics["threshold"], threshold)
    assert np.isclose(metrics["specificity"], tn / 50)
    assert np.isclose(metrics["fpr"], fp / 50)
    assert metrics["evaluation_scope"] == "cover_only"

    times = df["elapsed_ms"].to_numpy()

    assert np.isfinite(times).all()
    assert (times >= 0).all()

    assert np.isclose(
        metrics["mean_inference_ms"], np.mean(times)
    )

    assert np.isclose(
        metrics["median_inference_ms"], np.median(times)
    )

    assert np.isclose(
        metrics["p95_inference_ms"],
        np.percentile(times, 95)
    )


def test_common_image_samples():
    spam = pd.read_csv(
        BASE / "spam_full/predictions.csv"
    )

    srm = pd.read_csv(
        BASE / "srm_full/predictions.csv"
    )

    cnn = pd.read_csv(
        BASE / "cnn_full/predictions.csv"
    )

    cols = [
        "sample_id",
        "group_id",
        "file_path",
        "label",
    ]

    pd.testing.assert_frame_equal(
        spam[cols].sort_values(
            "sample_id"
        ).reset_index(drop=True),
        srm[cols].sort_values(
            "sample_id"
        ).reset_index(drop=True),
    )


    pd.testing.assert_frame_equal(
        spam[cols].sort_values(
            "sample_id"
        ).reset_index(drop=True),
        cnn[cols].sort_values(
            "sample_id"
        ).reset_index(drop=True),
    )


def test_combined_report():
    df = pd.read_csv(BASE / "all_metrics.csv")

    summary = json.loads(
        (BASE / "summary.json").read_text(
            encoding="utf-8"
        )
    )

    assert df["model_id"].is_unique
    assert (df["samples"] == 50).all()
    assert (df["tn"] + df["fp"] == 50).all()

    assert np.allclose(
        df["specificity"], df["tn"] / 50
    )

    assert np.allclose(
        df["fpr"], df["fp"] / 50
    )

    assert summary["unique_samples"] == 100
    assert summary["models_evaluated"] == len(df)
    assert summary["total_predictions"] == int(
        df["samples"].sum()
    )

    assert summary["evaluation_scope"] == "cover_only"
    assert summary["external_stego_available"] is False

    expected_models = {
        "spam",
        "spam_optimized",
        "spam_full",
        "srm",
        "srm_optimized",
        "srm_full",
        "cnn",
        "cnn_full",
        "audio",
        "audio_optimized",
    }

    actual_models = set(df["model_id"])

    assert actual_models == expected_models
    assert summary["models_evaluated"] == 10
    assert summary["total_predictions"] == 500
    assert summary["pending_models"] == []
    assert summary["status"] == "COMPLETE"


def test_fpr_reduction():
    df = pd.read_csv(
        BASE / "comparison.csv"
    ).set_index("model_id")

    expected = {
        "spam_optimized": (58, 29),
        "spam_full": (30, 15),
        "srm_optimized": (34, 17),
        "srm_full": (36, 18),
        "audio_optimized": (36, 18),
        "cnn_full": (46, 23),
    }

    for model_id, (pp, count) in expected.items():
        assert np.isclose(
            df.loc[model_id, "fpr_reduction_pp"], pp
        )

        assert (
            df.loc[model_id, "false_positives_reduced"]
            == count
        )


@pytest.mark.parametrize("filename", FIGURES)
def test_figure_integrity(filename):
    path = BASE / "figures" / filename

    assert path.is_file()

    with Image.open(path) as im:
        assert im.format == "PNG"
        assert im.width > 0
        assert im.height > 0
        im.verify()
