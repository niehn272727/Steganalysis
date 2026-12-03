"""
StegaDetect - Full SRM + XGBoost integration tests.

References:
    Fridrich and Kodovsky (2012).
    DOI: 10.1109/TIFS.2012.2190402

    https://github.com/uibk-uncover/sealwatch
    https://xgboost.readthedocs.io/

Synthetic features are used for software testing only.
They must not be used to evaluate steganalysis performance.
"""

import json
import sys

import numpy as np
import pandas as pd
import pytest

from xgboost import XGBClassifier

import models.train_image_ml as pipeline

from features.srm import (
    NUM_FEATURES,
    NUM_SUBMODELS,
    QS,
    DIRECTIONAL,
)


# ==========================================
# 1. TEST FIXTURES
# ==========================================

@pytest.fixture
def feature_dir(tmp_path):

    directory = tmp_path / "srm_features"
    directory.mkdir()

    rng = np.random.default_rng(42)

    rows = []
    vectors = []

    group_index = 0

    for split, count in (
        ("train", 12),
        ("val", 4),
        ("test", 4),
    ):

        for _ in range(count):

            group_index += 1

            group_id = f"group_{group_index:04d}"

            for label in (0, 1):

                vector = rng.random(
                    NUM_FEATURES,
                    dtype=np.float32,
                )

                # Artificial signal for software testing.
                if label == 1:
                    vector[:20] += 0.5

                vectors.append(vector)

                rows.append({
                    "file": (
                        f"synthetic/{group_id}_{label}.pgm"
                    ),
                    "modality": "image",
                    "label": label,
                    "group_id": group_id,
                    "source": "synthetic_test",
                    "embed_method": (
                        "synthetic" if label else ""
                    ),
                    "payload": "0.4" if label else "",
                    "split": split,
                })

    X = np.asarray(
        vectors,
        dtype=np.float32,
    )

    np.save(
        directory / "srm_features.npy",
        X,
    )

    pd.DataFrame(rows).to_csv(
        directory / "srm_metadata.csv",
        index=False,
    )

    return directory


@pytest.fixture
def datasets(feature_dir):

    X, y, metadata = pipeline.load_training_data(
        feature_dir,
        feature_extractor="srm",
    )

    return pipeline.prepare_splits(
        X,
        y,
        metadata,
    )


@pytest.fixture
def trained(datasets, monkeypatch):

    # Reduce computation for unit tests only.
    params = {
        **pipeline.XGB_PARAMS,
        "n_estimators": 10,
        "early_stopping_rounds": 3,
        "max_depth": 2,
        "max_bin": 16,
        "n_jobs": 2,
    }

    monkeypatch.setattr(
        pipeline,
        "XGB_PARAMS",
        params,
    )

    return pipeline.train_model(
        datasets,
        feature_extractor="srm",
        n_jobs=2,
    )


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
        feature_extractor="srm",
        n_jobs=2,
    )

    return model_dir, result_dir


# ==========================================
# 2. MODEL CONFIGURATION
# ==========================================

def test_srm_model_configuration():

    assert pipeline.get_model_name("srm") == (
        "Full SRM + XGBoost"
    )

    assert pipeline.get_model_name() == (
        "SPAM-686 + XGBoost"
    )

    spec = pipeline.get_feature_spec("srm")

    assert spec["dimension"] == NUM_FEATURES
    assert spec["dimension"] == 34671


# ==========================================
# 3. DATA VALIDATION
# ==========================================

def test_load_srm_training_data(feature_dir):

    X, y, metadata = pipeline.load_training_data(
        feature_dir,
        feature_extractor="srm",
    )

    assert X.shape == (40, 34671)
    assert X.dtype == np.float32

    assert len(X) == len(y) == len(metadata)
    assert np.isfinite(X).all()
    assert set(y) == {0, 1}

    assert metadata["split"].value_counts().to_dict() == {
        "train": 24,
        "val": 8,
        "test": 8,
    }


def test_invalid_srm_feature_dimension(feature_dir):

    np.save(
        feature_dir / "srm_features.npy",
        np.zeros((40, 686), dtype=np.float32),
    )

    with pytest.raises(
        ValueError,
        match="Expected feature matrix",
    ):

        pipeline.load_training_data(
            feature_dir,
            feature_extractor="srm",
        )


@pytest.mark.parametrize(
    "invalid_value",
    [np.nan, np.inf],
)
def test_nonfinite_srm_features(
    feature_dir,
    invalid_value,
):

    path = feature_dir / "srm_features.npy"

    X = np.load(path)

    X[0, 0] = invalid_value

    np.save(path, X)

    with pytest.raises(
        ValueError,
        match="NaN or infinite",
    ):

        pipeline.load_training_data(
            feature_dir,
            feature_extractor="srm",
        )


# ==========================================
# 4. CPU CONFIGURATION
# ==========================================

def test_cpu_configuration():

    original_params = pipeline.XGB_PARAMS.copy()

    params = pipeline.get_xgb_params(n_jobs=2)

    assert params["n_jobs"] == 2
    assert params["device"] == "cpu"

    assert pipeline.XGB_PARAMS == original_params

    model = pipeline.build_model(n_jobs=2)

    assert model.get_params()["n_jobs"] == 2

    with pytest.raises(ValueError):

        pipeline.get_xgb_params(n_jobs=0)


# ==========================================
# 5. TRAINING AND EVALUATION
# ==========================================

def test_train_srm_model(trained):

    model, history, info = trained

    assert isinstance(model, XGBClassifier)

    assert model.n_features_in_ == 34671

    assert info["training_time_sec"] >= 0
    assert info["best_iteration"] >= 0
    assert np.isfinite(info["best_score"])

    assert "validation_0" in history
    assert "validation_1" in history

    assert model.get_params()["n_jobs"] == 2


def test_srm_validation_threshold(
    trained,
    datasets,
):

    model, _, info = trained

    validation = datasets["val"]

    scores = model.predict_proba(
        validation["X"]
    )[:, 1]

    expected = pipeline.choose_threshold_on_validation(
        validation["y"],
        scores,
    )

    assert 0 <= info["threshold"] <= 1

    assert info["threshold"] == pytest.approx(
        expected
    )


def test_evaluate_srm_model(trained, datasets):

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

    assert len(predictions) == 8
    assert metrics["test_samples"] == 8

    assert predictions["split"].eq("test").all()

    assert sum(
        metrics[key]
        for key in ("tn", "fp", "fn", "tp")
    ) == 8

    assert metrics["detection_error"] == pytest.approx(
        (metrics["fpr"] + metrics["fnr"]) / 2
    )

    expected_labels = (
        predictions["stego_score"] >= info["threshold"]
    ).astype(int)

    np.testing.assert_array_equal(
        predictions["predicted_label"],
        expected_labels,
    )


# ==========================================
# 6. MODEL ARTIFACTS
# ==========================================

def test_save_srm_artifacts(artifacts):

    model_dir, result_dir = artifacts

    for filename in (
        "srm_xgboost.json",
        "srm_xgboost_config.json",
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

    config = json.loads(
        (
            model_dir / "srm_xgboost_config.json"
        ).read_text(encoding="utf-8")
    )

    assert config["model_name"] == (
        "Full SRM + XGBoost"
    )

    assert config["feature_extractor"] == "Full SRM"
    assert config["feature_backend"] == "Sealwatch"
    assert config["feature_dimension"] == 34671
    assert config["feature_dtype"] == "float32"

    assert config["srm_num_submodels"] == NUM_SUBMODELS

    assert config["srm_qs"] == [
        list(q) for q in QS
    ]

    assert config["srm_directional"] == DIRECTIONAL

    assert config["xgboost_parameters"]["n_jobs"] == 2

    assert config["references"]["srm"] == (
        "10.1109/TIFS.2012.2190402"
    )

    assert config["label_mapping"] == {
        "cover": 0,
        "stego": 1,
    }

    assert config["dataset_sizes"] == {
        "train": 24,
        "val": 8,
        "test": 8,
    }

    assert "spam_threshold_T" not in config

    assert not (
        model_dir / "spam_xgboost.json"
    ).exists()

    results = json.loads(
        (
            result_dir / "metrics.json"
        ).read_text(encoding="utf-8")
    )

    assert results["model_name"] == (
        "Full SRM + XGBoost"
    )


def test_srm_model_reload_consistency(
    artifacts,
    trained,
    datasets,
):

    model_dir, _ = artifacts

    original, _, _ = trained

    restored = XGBClassifier()

    restored.load_model(
        str(model_dir / "srm_xgboost.json")
    )

    restored.set_params(
        device="cpu",
        n_jobs=2,
    )

    X_test = datasets["test"]["X"]

    assert restored.n_features_in_ == 34671

    assert restored.best_iteration == (
        original.best_iteration
    )

    np.testing.assert_allclose(
        original.predict_proba(X_test),
        restored.predict_proba(X_test),
        rtol=1e-6,
        atol=1e-8,
    )


# ==========================================
# 7. VISUALIZATION
# ==========================================

def test_save_srm_visualizations(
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
        feature_extractor="srm",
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


# ==========================================
# 8. OVERWRITE PROTECTION
# ==========================================

def test_srm_overwrite_protection(
    artifacts,
    feature_dir,
    monkeypatch,
):

    model_dir, result_dir = artifacts

    original_files = {
        path: path.read_bytes()
        for directory in (model_dir, result_dir)
        for path in directory.iterdir()
        if path.is_file()
    }

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_image_ml.py",
            "--feature-dir",
            str(feature_dir),
            "--model-dir",
            str(model_dir),
            "--result-dir",
            str(result_dir),
            "--feature-extractor",
            "srm",
            "--n-jobs",
            "2",
        ],
    )

    with pytest.raises(FileExistsError):

        pipeline.main()

    for path, content in original_files.items():

        assert path.read_bytes() == content