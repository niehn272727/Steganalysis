"""Tests for class balancing and threshold optimization."""

import numpy as np
import pandas as pd
import pytest

from sklearn.metrics import balanced_accuracy_score, f1_score

import models.train_image_ml as pipeline


@pytest.fixture
def imbalanced_datasets():
    rng = np.random.default_rng(42)

    X = []
    y = []
    rows = []

    for split, count in [
        ("train", 12),
        ("val", 4),
        ("test", 4),
    ]:
        for i in range(count):
            group = f"{split}_{i}"

            for label, method in [
                (0, ""),
                (1, "WOW"),
                (1, "S-UNIWARD"),
            ]:
                vector = rng.random(686).astype(np.float32)

                if label == 1:
                    vector[:10] += 0.5

                X.append(vector)
                y.append(label)

                rows.append({
                    "file": f"{group}_{method or 'cover'}.pgm",
                    "modality": "image",
                    "label": label,
                    "group_id": group,
                    "source": "synthetic_test",
                    "embed_method": method,
                    "payload": 0.4 if label else 0,
                    "split": split,
                })

    return pipeline.prepare_splits(
        np.asarray(X, dtype=np.float32),
        np.asarray(y),
        pd.DataFrame(rows),
    )


@pytest.mark.parametrize("mode", ["baseline", "weighted"])
def test_preserve_training_samples(imbalanced_datasets, mode):
    result = pipeline.balance_training_data(
        imbalanced_datasets, mode
    )

    np.testing.assert_array_equal(
        result["train"]["X"],
        imbalanced_datasets["train"]["X"],
    )

    assert len(result["train"]["y"]) == 36


def test_balanced_class_counts(imbalanced_datasets):
    result = pipeline.balance_training_data(
        imbalanced_datasets, "balanced"
    )

    train = result["train"]

    assert len(train["y"]) == 24
    assert np.sum(train["y"] == 0) == 12
    assert np.sum(train["y"] == 1) == 12


def test_balanced_embedding_methods(imbalanced_datasets):
    result = pipeline.balance_training_data(
        imbalanced_datasets, "balanced"
    )

    metadata = result["train"]["metadata"]

    counts = metadata.loc[
        metadata.label == 1, "embed_method"
    ].value_counts().to_dict()

    assert counts == {"WOW": 6, "S-UNIWARD": 6}


def test_balanced_group_pairs(imbalanced_datasets):
    result = pipeline.balance_training_data(
        imbalanced_datasets, "balanced"
    )

    metadata = result["train"]["metadata"]

    assert metadata.group_id.nunique() == 12

    for _, group in metadata.groupby("group_id"):
        assert sorted(group.label.tolist()) == [0, 1]


@pytest.mark.parametrize("split", ["val", "test"])
def test_evaluation_data_unchanged(imbalanced_datasets, split):
    result = pipeline.balance_training_data(
        imbalanced_datasets, "balanced"
    )

    for key in ["X", "y"]:
        np.testing.assert_array_equal(
            result[split][key],
            imbalanced_datasets[split][key],
        )

    pd.testing.assert_frame_equal(
        result[split]["metadata"],
        imbalanced_datasets[split]["metadata"],
    )


def test_original_training_data_unchanged(imbalanced_datasets):
    pipeline.balance_training_data(
        imbalanced_datasets, "balanced"
    )

    assert len(imbalanced_datasets["train"]["y"]) == 36


def test_balancing_is_deterministic(imbalanced_datasets):
    first = pipeline.balance_training_data(
        imbalanced_datasets, "balanced"
    )

    second = pipeline.balance_training_data(
        imbalanced_datasets, "balanced"
    )

    np.testing.assert_array_equal(
        first["train"]["X"],
        second["train"]["X"],
    )

    pd.testing.assert_frame_equal(
        first["train"]["metadata"],
        second["train"]["metadata"],
    )


@pytest.mark.parametrize(
    "metric, scorer",
    [
        ("f1", f1_score),
        ("balanced_accuracy", balanced_accuracy_score),
    ],
)
def test_threshold_optimization(metric, scorer):
    y = np.array([0, 0, 0, 1, 1, 1])
    scores = np.array([0.1, 0.2, 0.3, 0.8, 0.9, 0.95])

    threshold = pipeline.select_experiment_threshold(
        y, scores, metric
    )

    predictions = (scores >= threshold).astype(int)

    assert 0 <= threshold <= 1
    assert scorer(y, predictions) == pytest.approx(1.0)


def test_balanced_accuracy_threshold_optimal():
    y = np.array([0, 1, 0, 1, 0, 1])
    scores = np.array([0.1, 0.2, 0.4, 0.6, 0.7, 0.9])

    threshold = pipeline.select_experiment_threshold(
        y, scores, "balanced_accuracy"
    )

    actual = balanced_accuracy_score(
        y, (scores >= threshold).astype(int)
    )

    expected = max(
        balanced_accuracy_score(
            y, (scores >= t).astype(int)
        )
        for t in np.r_[0, np.unique(scores), 1]
    )

    assert actual == pytest.approx(expected)


@pytest.mark.parametrize(
    "mode, expected_weight",
    [
        ("baseline", 1.0),
        ("weighted", 0.5),
        ("balanced", 1.0),
    ],
)
def test_training_class_weight(
    imbalanced_datasets,
    monkeypatch,
    mode,
    expected_weight,
):
    params = {
        **pipeline.XGB_PARAMS,
        "n_estimators": 10,
        "early_stopping_rounds": 3,
        "n_jobs": 2,
    }

    monkeypatch.setattr(pipeline, "XGB_PARAMS", params)

    data = pipeline.balance_training_data(
        imbalanced_datasets, mode
    )

    model, _, info = pipeline.train_model(
        data,
        balance_mode=mode,
        threshold_metric="balanced_accuracy",
    )

    assert info["scale_pos_weight"] == pytest.approx(
        expected_weight
    )

    weight = model.get_xgb_params().get("scale_pos_weight")

    if weight is None:
        weight = 1.0

    assert weight == pytest.approx(expected_weight)

    assert 0 <= info["threshold"] <= 1


@pytest.mark.parametrize(
    "y, scores",
    [
        ([0, 0, 1, 1], [0.5, 0.5, 0.5, 0.5]),
        ([0, 0, 1, 1], [0.0, 0.2, 0.8, 1.0]),
        ([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]),
        ([0, 1, 0, 1], [0.2, 0.2, 0.8, 0.8]),
        ([0, 0, 1, 1], [0.0, 0.0, 0.0, 0.0]),
        ([0, 0, 1, 1], [1.0, 1.0, 1.0, 1.0]),
    ],
    ids=[
        "identical_scores",
        "boundary_scores",
        "reversed_scores",
        "tied_scores",
        "all_zero",
        "all_one",
    ],
)
def test_threshold_edge_cases(y, scores):
    y = np.asarray(y)
    scores = np.asarray(scores)

    threshold = pipeline.select_experiment_threshold(
        y, scores, "balanced_accuracy"
    )

    actual = balanced_accuracy_score(
        y, (scores >= threshold).astype(int)
    )

    candidates = np.r_[0, np.unique(scores), 1]

    expected = max(
        balanced_accuracy_score(
            y, (scores >= t).astype(int)
        )
        for t in candidates
    )

    assert np.isfinite(threshold)
    assert 0 <= threshold <= 1
    assert actual == pytest.approx(expected)
