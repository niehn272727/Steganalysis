
"""
Automated tests for the SPAM-686 + XGBoost training pipeline.

All datasets and model artifacts are synthetic and temporary.
They must not be used for scientific evaluation.
"""

import json

import numpy as np
import pandas as pd
import pytest

from xgboost import XGBClassifier

import models.train_image_ml as pipeline

from features.spam import NUM_FEATURES


# ==========================================
# 1. TEST FIXTURES
# ==========================================

@pytest.fixture
def feature_dir(tmp_path):

    directory = tmp_path / "features"
    directory.mkdir()

    rng = np.random.default_rng(42)

    rows = []
    vectors = []
    group_index = 0

    for split, count in (
        ("train", 30),
        ("val", 10),
        ("test", 10),
    ):
        for _ in range(count):

            group_index += 1
            group_id = f"group_{group_index:04d}"

            for label in (0, 1):

                vector = rng.random(NUM_FEATURES)

                if label == 1:
                    vector[:10] += 0.5

                vector[:343] /= vector[:343].sum()
                vector[343:] /= vector[343:].sum()

                vectors.append(vector)

                rows.append({
                    "file": f"synthetic/{group_id}_{label}.png",
                    "modality": "image",
                    "label": label,
                    "group_id": group_id,
                    "source": "synthetic_test",
                    "embed_method": "synthetic" if label else "",
                    "payload": "0.4" if label else "",
                    "split": split,
                })

    X = np.asarray(vectors, dtype=np.float32)

    np.save(directory / "spam_features.npy", X)

    pd.DataFrame(rows).to_csv(
        directory / "spam_metadata.csv",
        index=False,
    )

    return directory


@pytest.fixture
def datasets(feature_dir):

    X, y, metadata = pipeline.load_training_data(
        feature_dir
    )

    return pipeline.prepare_splits(X, y, metadata)


@pytest.fixture
def trained(datasets, monkeypatch):

    params = {
        **pipeline.XGB_PARAMS,
        "n_estimators": 30,
        "early_stopping_rounds": 5,
        "n_jobs": 2,
    }

    monkeypatch.setattr(
        pipeline,
        "XGB_PARAMS",
        params,
    )

    model, history, info = pipeline.train_model(
        datasets
    )

    return model, history, info


# ==========================================
# 2. DATA VALIDATION TESTS
# ==========================================

def test_load_training_data(feature_dir):

    X, y, metadata = pipeline.load_training_data(
        feature_dir
    )

    assert X.shape == (100, 686)
    assert X.dtype == np.float32
    assert len(y) == len(metadata) == 100
    assert np.isfinite(X).all()
    assert set(y) == {0, 1}


def test_invalid_feature_dimension(feature_dir):

    np.save(
        feature_dir / "spam_features.npy",
        np.zeros((100, 100), dtype=np.float32),
    )

    with pytest.raises(ValueError):
        pipeline.load_training_data(feature_dir)


def test_sample_count_mismatch(feature_dir):

    np.save(
        feature_dir / "spam_features.npy",
        np.zeros((99, 686), dtype=np.float32),
    )

    with pytest.raises(ValueError):
        pipeline.load_training_data(feature_dir)


@pytest.mark.parametrize(
    "invalid_value",
    [np.nan, np.inf],
)
def test_nonfinite_features(
    feature_dir,
    invalid_value,
):

    path = feature_dir / "spam_features.npy"

    X = np.load(path)
    X[0, 0] = invalid_value

    np.save(path, X)

    with pytest.raises(ValueError):
        pipeline.load_training_data(feature_dir)


# ==========================================
# 3. DATASET SPLIT TESTS
# ==========================================

def test_prepare_splits(datasets):

    expected = {
        "train": 60,
        "val": 20,
        "test": 20,
    }

    groups = {}

    for split, count in expected.items():

        data = datasets[split]

        assert len(data["X"]) == count
        assert len(data["y"]) == count
        assert set(data["y"]) == {0, 1}

        groups[split] = set(
            data["metadata"]["group_id"]
        )

    assert groups["train"].isdisjoint(groups["val"])
    assert groups["train"].isdisjoint(groups["test"])
    assert groups["val"].isdisjoint(groups["test"])


def test_missing_class(feature_dir):

    X, y, metadata = pipeline.load_training_data(
        feature_dir
    )

    y[metadata["split"].eq("val").to_numpy()] = 0

    with pytest.raises(ValueError):
        pipeline.prepare_splits(X, y, metadata)


# ==========================================
# 4. TRAINING AND EVALUATION TESTS
# ==========================================

def test_train_model(trained):

    model, history, info = trained

    assert isinstance(model, XGBClassifier)
    assert model.n_features_in_ == NUM_FEATURES
    assert info["training_time_sec"] >= 0
    assert info["best_iteration"] >= 0

    assert "validation_0" in history
    assert "validation_1" in history


def test_validation_threshold(trained, datasets):

    model, _, info = trained

    val = datasets["val"]

    scores = model.predict_proba(
        val["X"]
    )[:, 1]

    expected = pipeline.choose_threshold_on_validation(
        val["y"],
        scores,
    )

    assert 0 <= info["threshold"] <= 1

    assert info["threshold"] == pytest.approx(
        expected
    )


def test_detection_error():

    metrics = {
        "tn": 80,
        "fp": 20,
        "fn": 10,
        "tp": 90,
    }

    result = pipeline.calculate_detection_error(
        metrics
    )

    assert result["fpr"] == pytest.approx(0.2)
    assert result["fnr"] == pytest.approx(0.1)

    assert result["detection_error"] == pytest.approx(
        0.15
    )


def test_evaluate_model(trained, datasets):

    model, _, info = trained

    metrics, predictions = pipeline.evaluate_model(
        model,
        datasets,
        info,
    )

    for key in (
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "fpr",
        "fnr",
        "detection_error",
    ):
        assert 0 <= metrics[key] <= 1

    assert len(predictions) == 20
    assert metrics["test_samples"] == 20

    assert sum(
        metrics[key]
        for key in ("tn", "fp", "fn", "tp")
    ) == 20

    expected_labels = (
        predictions["stego_score"] >= info["threshold"]
    ).astype(int)

    np.testing.assert_array_equal(
        predictions["predicted_label"],
        expected_labels,
    )


# ==========================================
# 5. ARTIFACT AND VISUALIZATION TESTS
# ==========================================

@pytest.fixture
def artifacts(trained, datasets, tmp_path):

    model, history, info = trained

    metrics, predictions = pipeline.evaluate_model(
        model,
        datasets,
        info,
    )

    model_dir = tmp_path / "models"
    result_dir = tmp_path / "results"

    pipeline.save_artifacts(
        model,
        datasets,
        history,
        info,
        metrics,
        predictions,
        model_dir,
        result_dir,
    )

    return model_dir, result_dir


def test_save_artifacts(artifacts):

    model_dir, result_dir = artifacts

    for filename in (
        "spam_xgboost.json",
        "spam_xgboost_config.json",
    ):
        path = model_dir / filename

        assert path.is_file()
        assert path.stat().st_size > 0

    for filename in (
        "metrics.json",
        "predictions.csv",
        "training_history.csv",
        "dataset_splits.csv",
    ):
        path = result_dir / filename

        assert path.is_file()
        assert path.stat().st_size > 0

    with (
        model_dir / "spam_xgboost_config.json"
    ).open() as f:
        config = json.load(f)

    assert config["feature_dimension"] == 686

    assert config["label_mapping"] == {
        "cover": 0,
        "stego": 1,
    }


def test_save_visualizations(
    trained,
    datasets,
    tmp_path,
):

    model, history, info = trained

    metrics, predictions = pipeline.evaluate_model(
        model,
        datasets,
        info,
    )

    pipeline.save_visualizations(
        model,
        datasets,
        history,
        info,
        metrics,
        predictions,
        tmp_path,
    )

    for filename in (
        "confusion_matrix.png",
        "roc_curve.png",
        "learning_curve.png",
        "feature_importance.png",
    ):
        path = tmp_path / filename

        assert path.is_file()
        assert path.stat().st_size > 0


def test_model_reload_consistency(
    artifacts,
    trained,
    datasets,
):

    model_dir, _ = artifacts

    original, _, _ = trained

    restored = XGBClassifier()

    restored.load_model(
        str(model_dir / "spam_xgboost.json")
    )

    X_test = datasets["test"]["X"]

    np.testing.assert_allclose(
        original.predict_proba(X_test),
        restored.predict_proba(X_test),
        rtol=1e-6,
        atol=1e-8,
    )

    assert restored.best_iteration == (
        original.best_iteration
    )


# ==========================================
# 6. OVERWRITE PROTECTION TEST
# ==========================================

def test_overwrite_protection(
    artifacts,
    feature_dir,
    monkeypatch,
):

    model_dir, result_dir = artifacts

    monkeypatch.setattr(
        "sys.argv",
        [
            "train_image_ml.py",
            "--feature-dir",
            str(feature_dir),
            "--model-dir",
            str(model_dir),
            "--result-dir",
            str(result_dir),
        ],
    )

    with pytest.raises(FileExistsError):
        pipeline.main()
