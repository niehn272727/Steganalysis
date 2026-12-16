"""Regression tests for the final benchmark artifacts."""

import csv
import json
import math
import re
from pathlib import Path

import pytest
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    balanced_accuracy_score,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
BASE = RESULTS / "final_integration/benchmark"


def read_csv(path):
    with path.open(
        encoding="utf-8-sig", newline=""
    ) as f:
        return list(csv.DictReader(f))


def read_json(name):
    with (BASE / name).open(
        encoding="utf-8"
    ) as f:
        return json.load(f)


def metrics_by_id():
    return {
        r["model_id"]: r
        for r in read_csv(BASE / "all_metrics.csv")
    }


def prediction_sources():
    report = (
        RESULTS / "system_benchmark"
        / "report/20261208T061153020437Z"
        / "all_metrics.csv"
    )

    sources = {}

    for row in read_csv(report):
        model_id = row["model_id"]

        sources[model_id] = (
            RESULTS / "system_benchmark"
            / model_id / row["run_id"]
            / "predictions.csv",
            "score",
            "predicted_label",
        )

    ml = RESULTS / "image_ml_optimization"
    cnn = RESULTS / "image_cnn"

    sources.update({
        "spam_optimized": (
            ml / "pilot/spam/E5_balanced_ba/predictions.csv",
            "stego_score",
            "predicted_label",
        ),
        "srm_optimized": (
            ml / "pilot/srm/E3_baseline_ba/predictions.csv",
            "stego_score",
            "predicted_label",
        ),
        "spam_full": (
            ml / "full/spam/E3_baseline_ba/predictions.csv",
            "stego_score",
            "predicted_label",
        ),
        "srm_full": (
            ml / "full/srm/E3_baseline_ba/predictions.csv",
            "stego_score",
            "predicted_label",
        ),
        "cnn_baseline_tv5": (
            cnn / "baseline_all_1000_tv5/test_predictions.csv",
            "score",
            "pred_label",
        ),
        "cnn_full": (
            cnn / "optimization/E1_balanced_full/test_predictions.csv",
            "score",
            "pred_label_ba",
        ),
        "audio_optimized": (
            RESULTS / "tables/audio/optimization"
            / "E4_weighted_ba/test_predictions.csv",
            "y_score",
            "y_pred",
        ),
    })

    return sources


MODEL_IDS = [
    "spam",
    "srm",
    "cnn",
    "audio",
    "audio_extended",
    "spam_optimized",
    "srm_optimized",
    "spam_full",
    "srm_full",
    "cnn_baseline_tv5",
    "cnn_full",
    "audio_optimized",
]


@pytest.mark.parametrize("model_id", MODEL_IDS)
def test_recompute_metrics(model_id):
    expected = metrics_by_id()[model_id]

    path, score_key, pred_key = (
        prediction_sources()[model_id]
    )

    rows = read_csv(path)

    y_true = [int(r["label"]) for r in rows]
    y_pred = [int(r[pred_key]) for r in rows]
    scores = [float(r[score_key]) for r in rows]

    threshold = float(expected["threshold"])

    assert len(rows) == int(expected["samples"])

    assert len({
        r["sample_id"] for r in rows
    }) == len(rows)

    assert set(y_true) == {0, 1}
    assert set(y_pred) <= {0, 1}

    assert all(
        math.isfinite(s) and 0 <= s <= 1
        for s in scores
    )

    for score, pred in zip(scores, y_pred):
        # CSV serialization can introduce tiny rounding
        # differences at the decision boundary.
        if abs(score - threshold) > 1e-7:
            assert pred == int(score >= threshold)

    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    for key, value in zip(
        ("tn", "fp", "fn", "tp"),
        (tn, fp, fn, tp)
    ):
        assert int(expected[key]) == value

    actual = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(
            y_true, y_pred, zero_division=0
        ),
        "recall": recall_score(
            y_true, y_pred, zero_division=0
        ),
        "f1": f1_score(
            y_true, y_pred, zero_division=0
        ),
        "roc_auc": roc_auc_score(y_true, scores),
        "balanced_accuracy": balanced_accuracy_score(
            y_true, y_pred
        ),
        "specificity": tn / (tn + fp),
        "fpr": fp / (tn + fp),
        "fnr": fn / (fn + tp),
        "detection_error": (
            fp / (tn + fp) + fn / (fn + tp)
        ) / 2,
    }

    for key, value in actual.items():
        tolerance = (
            1e-6 if key == "roc_auc" else 1e-8
        )

        assert math.isclose(
            float(expected[key]),
            float(value),
            abs_tol=tolerance,
            rel_tol=0,
        ), f"{model_id}: {key}"


def test_sample_audit():
    data = read_json("sample_audit_summary.json")
    rows = read_csv(BASE / "sample_audit.csv")

    assert data["status"] == "PASS"
    assert data["total_checks"] == 11
    assert data["passed"] == 11
    assert data["failed"] == 0
    assert len(rows) == 11

    for row in rows:
        assert row["status"] == "PASS"
        assert int(row["missing_samples"]) == 0
        assert int(row["extra_samples"]) == 0
        assert int(row["label_or_group_mismatches"]) == 0

        assert (
            int(row["common_samples"])
            == int(row["reference_samples"])
            == int(row["candidate_samples"])
        )


def test_comparison_groups():
    expected = {
        "image_pilot": (5, 81),
        "image_full": (4, 4500),
        "audio_full": (3, 3060),
    }

    all_rows = read_csv(BASE / "all_metrics.csv")

    assert len(all_rows) == 12

    assert len({
        r["model_id"] for r in all_rows
    }) == 12

    for group, (count, samples) in expected.items():
        rows = read_csv(
            BASE / f"{group}_comparison.csv"
        )

        assert len(rows) == count

        assert all(
            r["comparison_group"] == group
            and int(r["samples"]) == samples
            for r in rows
        )

        assert rows == [
            r for r in all_rows
            if r["comparison_group"] == group
        ]


def test_inference_consistency():
    summary = read_json("summary.json")

    rows = read_csv(
        BASE / "inference_consistency.csv"
    )

    assert len(rows) == 4

    verified = [
        r for r in rows if r["status"] == "PASS"
    ]

    pending = [
        r["model_id"]
        for r in rows if r["status"] != "PASS"
    ]

    assert len(verified) in (3, 4)

    for row in verified:
        n = int(row["total_samples"])

        assert int(row["score_matches"]) == n
        assert int(row["label_matches"]) == n

        assert (
            0 <= float(row["max_score_difference"])
            <= 1e-6
        )

    assert summary["pending_models"] == pending

    assert summary["verified_stage3_models"] == len(
        verified
    )

    assert summary["verified_predictions"] == sum(
        int(r["label_matches"]) for r in verified
    )

    assert summary["status"] == (
        "PARTIAL" if pending else "COMPLETE"
    )


def test_latency_records():
    summary = read_json("latency_summary.json")

    rows = read_csv(BASE / "latency_comparison.csv")

    assert len(rows) == summary["total_records"]

    assert len({
        (r["model_id"], r["measurement_scope"])
        for r in rows
    }) == len(rows)

    assert summary["classifier_only_timing_included"] is False
    assert summary["cross_scope_ranking_allowed"] is False

    for row in rows:
        if row["status"] == "MEASURED":
            for key in (
                "mean_inference_ms",
                "p95_inference_ms",
            ):
                value = float(row[key])
                assert math.isfinite(value)
                assert value >= 0

        else:
            assert row["mean_inference_ms"] == ""
            assert row["p95_inference_ms"] == ""

    for status in (
        "MEASURED", "PENDING", "NOT_AVAILABLE"
    ):
        assert summary[status.lower()] == sum(
            r["status"] == status for r in rows
        )


def test_external_cover_metrics():
    rows = read_csv(
        BASE / "external_cover_metrics.csv"
    )

    summary = read_json("summary.json")["external"]

    assert summary["evaluation_scope"] == "cover_only"
    assert summary["external_stego_available"] is False
    assert summary["unique_samples"] == 100

    assert len(rows) == summary["models_evaluated"]

    for row in rows:
        tn = int(row["tn"])
        fp = int(row["fp"])
        n = int(row["samples"])

        assert n == 50
        assert tn + fp == n

        assert float(row["fpr"]) == pytest.approx(
            fp / n
        )

        assert float(row["specificity"]) == pytest.approx(
            tn / n
        )

    assert summary["total_predictions"] == sum(
        int(r["samples"]) for r in rows
    )


FIGURES = [
    "01_image_pilot_metrics.png",
    "02_image_full_metrics.png",
    "03_audio_full_metrics.png",
    "04_image_full_balanced_accuracy.png",
    "05_image_full_fpr.png",
    "06_image_full_confusion.png",
    "07_audio_full_confusion.png",
    "08_stage3_inference_latency.png",
    "09_external_cover_fpr.png",
]


@pytest.mark.parametrize("filename", FIGURES)
def test_figure(filename):
    path = BASE / "figures" / filename

    with Image.open(path) as img:
        assert img.format == "PNG"
        assert img.width >= 1000
        assert img.height >= 1000

        dpi = img.info["dpi"]

        assert dpi[0] == pytest.approx(
            300, abs=1
        )

        assert dpi[1] == pytest.approx(
            300, abs=1
        )

        img.verify()


def test_final_report():
    text = (
        BASE / "final_benchmark_report.md"
    ).read_text(encoding="utf-8")

    headings = re.findall(
        r"^## \d+\.", text, re.MULTILINE
    )

    assert len(headings) == 11

    images = re.findall(
        r"!\[[^\]]*\]\(([^)]+)\)", text
    )

    assert len(images) == 9

    assert set(images) == {
        f"figures/{name}" for name in FIGURES
    }

    for path in images:
        assert (BASE / path).is_file()

    assert "External Stego evaluation is unavailable" in text

    assert "not classification accuracy" in text

    summary = read_json("summary.json")

    for model in summary["pending_models"]:
        assert model in text
