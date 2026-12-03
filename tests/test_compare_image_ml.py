"""Tests for the Image ML benchmark comparison pipeline."""

import copy

import numpy as np
import pandas as pd
import pytest

from benchmarks import compare_image_ml as benchmark


@pytest.fixture(scope="module")
def experiments():
    return benchmark.load_experiments()


# 1. Benchmark consistency

def test_valid_experiments(experiments):
    benchmark.validate_experiments(experiments)


def test_metadata_mismatch(experiments):
    data = copy.deepcopy(experiments)

    data["Full SRM"]["metadata"].loc[0, "group_id"] = "invalid"

    with pytest.raises(AssertionError):
        benchmark.validate_experiments(data)


def test_prediction_order_mismatch(experiments):
    data = copy.deepcopy(experiments)

    data["Full SRM"]["predictions"] = (
        data["Full SRM"]["predictions"]
        .iloc[::-1]
        .reset_index(drop=True)
    )

    with pytest.raises(AssertionError):
        benchmark.validate_experiments(data)


def test_hyperparameter_mismatch(experiments):
    data = copy.deepcopy(experiments)

    data["Full SRM"]["config"]["xgboost_parameters"]["n_jobs"] = 4

    with pytest.raises(ValueError, match="parameters"):
        benchmark.validate_experiments(data)


def test_threshold_selection_mismatch(experiments):
    data = copy.deepcopy(experiments)

    data["Full SRM"]["config"]["threshold_selection"] = "invalid"

    with pytest.raises(ValueError, match="Threshold"):
        benchmark.validate_experiments(data)


# 2. Invalid experiment artifacts

@pytest.mark.parametrize("score", [-0.1, 1.1, np.nan, np.inf])
def test_invalid_scores(experiments, score):
    data = copy.deepcopy(experiments)

    data["SPAM-686"]["predictions"].loc[0, "stego_score"] = score

    with pytest.raises(ValueError, match="scores"):
        benchmark.validate_experiments(data)


def test_metric_mismatch(experiments):
    data = copy.deepcopy(experiments)

    data["SPAM-686"]["metrics"]["test_metrics"]["accuracy"] = 0.99

    with pytest.raises(ValueError, match="Metric mismatch"):
        benchmark.validate_experiments(data)


def test_confusion_matrix_mismatch(experiments):
    data = copy.deepcopy(experiments)

    data["Full SRM"]["metrics"]["test_metrics"]["tp"] = 999

    with pytest.raises(ValueError, match="Confusion matrix"):
        benchmark.validate_experiments(data)


def test_failed_inference(experiments):
    data = copy.deepcopy(experiments)

    data["Full SRM"]["inference"]["status"] = "FAILED"

    with pytest.raises(ValueError, match="verification failed"):
        benchmark.validate_experiments(data)


def test_inference_consistency_mismatch(experiments):
    data = copy.deepcopy(experiments)

    data["Full SRM"]["inference"]["consistency_passed"] = 80

    with pytest.raises(ValueError, match="Inconsistent"):
        benchmark.validate_experiments(data)


def test_feature_dimension_mismatch(experiments):
    data = copy.deepcopy(experiments)

    data["Full SRM"]["extraction"]["feature_dimension"] = 686

    with pytest.raises(ValueError, match="dimension mismatch"):
        benchmark.validate_experiments(data)


# 3. Benchmark summary

def test_summary_models(experiments):
    summary = benchmark.build_summary(experiments)

    assert len(summary) == 2
    assert set(summary["model"]) == {"SPAM-686", "Full SRM"}


def test_summary_dimensions(experiments):
    summary = benchmark.build_summary(experiments).set_index("model")

    assert summary.loc["SPAM-686", "feature_dimension"] == 686
    assert summary.loc["Full SRM", "feature_dimension"] == 34671


def test_summary_accuracy(experiments):
    summary = benchmark.build_summary(experiments).set_index("model")

    assert summary.loc["SPAM-686", "accuracy"] == pytest.approx(54 / 81)
    assert summary.loc["Full SRM", "accuracy"] == pytest.approx(60 / 81)


def test_balanced_accuracy(experiments):
    summary = benchmark.build_summary(experiments)

    np.testing.assert_allclose(
        summary["balanced_accuracy"],
        1 - summary["detection_error"],
    )


def test_method_summary(experiments):
    summary = benchmark.build_method_summary(experiments)

    assert len(summary) == 6
    assert (summary["samples"] == 27).all()

    assert (
        summary["correct"] + summary["incorrect"]
        == summary["samples"]
    ).all()


def test_method_results(experiments):
    summary = benchmark.build_method_summary(experiments)

    summary = summary.set_index(["model", "method"])

    expected = {
        ("SPAM-686", "Cover"): 4,
        ("SPAM-686", "WOW"): 25,
        ("SPAM-686", "S-UNIWARD"): 25,
        ("Full SRM", "Cover"): 6,
        ("Full SRM", "WOW"): 27,
        ("Full SRM", "S-UNIWARD"): 27,
    }

    for key, correct in expected.items():
        assert summary.loc[key, "correct"] == correct


# 4. End-to-end benchmark regeneration

def test_benchmark_regeneration(tmp_path, monkeypatch):
    output_dir = tmp_path / "benchmark"

    monkeypatch.setattr(
        benchmark,
        "OUTPUT_DIR",
        output_dir,
    )

    benchmark.main()

    expected_files = {
        "benchmark_summary.csv",
        "embedding_method_summary.csv",
        "classification_comparison.png",
        "roc_comparison.png",
        "confusion_matrix_comparison.png",
        "detection_error_comparison.png",
        "execution_time_comparison.png",
        "feature_dimension_comparison.png",
        "embedding_method_comparison.png",
    }

    actual_files = {
        path.name for path in output_dir.iterdir()
    }

    assert actual_files == expected_files

    for path in output_dir.iterdir():
        assert path.stat().st_size > 0

    original_dir = benchmark.ROOT / "results/image_ml_comparison"

    for filename in [
        "benchmark_summary.csv",
        "embedding_method_summary.csv",
    ]:
        pd.testing.assert_frame_equal(
            pd.read_csv(output_dir / filename),
            pd.read_csv(original_dir / filename),
        )


def test_overwrite_protection(tmp_path, monkeypatch):
    output_dir = tmp_path / "existing"
    output_dir.mkdir()

    existing = output_dir / "benchmark_summary.csv"
    existing.write_text("original", encoding="utf-8")

    monkeypatch.setattr(
        benchmark,
        "OUTPUT_DIR",
        output_dir,
    )

    with pytest.raises(FileExistsError):
        benchmark.main()

    assert existing.read_text(encoding="utf-8") == "original"