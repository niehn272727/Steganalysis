"""Evaluate Full SRM E3 by reusing the trained E0 baseline model."""

import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from features.extract_image_features import load_metadata
from features.extract_srm_checkpoint import sha256_file
from models.srm_external_data import SRMCheckpointStore
from models.train_image_ml import (
    select_experiment_threshold,
    calculate_detection_error,
)
from evaluation.metrics import evaluate_binary, predict_labels


ROOT = Path(__file__).resolve().parents[1]

FEATURE_DIR = ROOT / "data/processed/image_ml_srm_full_checkpoints"
METADATA_PATH = ROOT / "data/processed/image_ml_full_input/image_metadata.csv"

E0_MODEL_DIR = ROOT / "models/image_ml_optimization/full/srm/E0_baseline_f1"
E0_RESULT_DIR = ROOT / "results/image_ml_optimization/full/srm/E0_baseline_f1"

E3_MODEL_DIR = ROOT / "models/image_ml_optimization/full/srm/E3_baseline_ba"
E3_RESULT_DIR = ROOT / "results/image_ml_optimization/full/srm/E3_baseline_ba"


def predict_batches(model, store, indices):
    scores = []
    elapsed = 0.0

    for X, _ in store.iter_batches(indices):
        start = time.perf_counter()
        batch_scores = model.predict_proba(X)[:, 1]
        elapsed += time.perf_counter() - start
        scores.append(batch_scores)

    scores = np.concatenate(scores)

    if not np.isfinite(scores).all():
        raise ValueError("Prediction contains non-finite values")

    return scores, elapsed


def main():
    for directory in (E3_MODEL_DIR, E3_RESULT_DIR):
        if directory.exists() and any(directory.iterdir()):
            raise FileExistsError(
                f"E3 output directory is not empty: {directory}"
            )

    e0_model_path = E0_MODEL_DIR / "srm_xgboost.json"
    e0_config_path = E0_MODEL_DIR / "srm_xgboost_config.json"
    e0_metrics_path = E0_RESULT_DIR / "metrics.json"

    for path in (e0_model_path, e0_config_path, e0_metrics_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    print("Loading and validating SRM checkpoint store...")
    store = SRMCheckpointStore(FEATURE_DIR)

    if sha256_file(METADATA_PATH) != store.config["metadata_sha256"]:
        raise ValueError("Source metadata checksum mismatch")

    pd.testing.assert_frame_equal(
        load_metadata(METADATA_PATH),
        store.metadata,
    )

    datasets = store.datasets(balance_mode="baseline")
    y_val = datasets["val"]["y"]
    y_test = datasets["test"]["y"]

    print("Loading E0 model (no training)...")
    model = XGBClassifier()
    model.load_model(str(e0_model_path))

    e0_config = json.loads(e0_config_path.read_text(encoding="utf-8"))
    e0_report = json.loads(e0_metrics_path.read_text(encoding="utf-8"))

    if model.best_iteration != e0_config["best_iteration"]:
        raise ValueError("Loaded model best_iteration differs from E0 config")

    print("Predicting Validation...")
    val_scores, val_time = predict_batches(
        model, store, datasets["val"]["X"]
    )

    threshold = select_experiment_threshold(
        y_val,
        val_scores,
        metric="balanced_accuracy",
    )

    val_metrics = evaluate_binary(
        y_val, val_scores, threshold=threshold
    )
    val_metrics.update(calculate_detection_error(val_metrics))
    val_metrics["balanced_accuracy"] = 1.0 - val_metrics["detection_error"]

    print(f"E3 threshold: {threshold:.10f}")
    print("Predicting Test...")
    test_scores, inference_time = predict_batches(
        model, store, datasets["test"]["X"]
    )

    metrics = evaluate_binary(
        y_test, test_scores, threshold=threshold
    )
    metrics.update(calculate_detection_error(metrics))
    metrics["balanced_accuracy"] = 1.0 - metrics["detection_error"]
    metrics["test_samples"] = int(len(y_test))
    metrics["total_inference_time_sec"] = float(inference_time)
    metrics["average_inference_time_ms"] = float(
        inference_time * 1000 / len(y_test)
    )

    predictions = datasets["test"]["metadata"].copy()
    predictions["true_label"] = y_test
    predictions["predicted_label"] = predict_labels(
        test_scores, threshold=threshold
    )
    predictions["stego_score"] = test_scores
    predictions["correct"] = (
        predictions["true_label"] == predictions["predicted_label"]
    )

    E3_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    E3_RESULT_DIR.mkdir(parents=True, exist_ok=True)

    # Preserve the exact trained E0 model; E3 changes only its threshold.
    shutil.copy2(
        e0_model_path,
        E3_MODEL_DIR / "srm_xgboost.json",
    )

    config = dict(e0_config)
    config.update({
        "classification_threshold": float(threshold),
        "threshold_selection": "maximum validation balanced accuracy",
        "threshold_metric": "balanced_accuracy",
        "experiment": "E3_baseline_ba",
        "model_reused_from": "E0_baseline_f1",
        "training_reused": True,
        "retraining_performed": False,
    })

    (E3_MODEL_DIR / "srm_xgboost_config.json").write_text(
        json.dumps(config, indent=4, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )

    report = {
        "model_name": e0_report["model_name"],
        "experiment": "E3_baseline_ba",
        "model_reused_from": "E0_baseline_f1",
        "training_reused": True,
        "retraining_performed": False,
        "training_time_sec": e0_report["training_time_sec"],
        "best_iteration": e0_report["best_iteration"],
        "best_validation_logloss": e0_report["best_validation_logloss"],
        "validation_metrics": val_metrics,
        "test_metrics": metrics,
        "balance_mode": "baseline",
        "threshold_metric": "balanced_accuracy",
        "scale_pos_weight": e0_report["scale_pos_weight"],
        "threshold_selection_data": "Validation only",
        "test_used_for_threshold_selection": False,
        "validation_prediction_time_sec": float(val_time),
    }

    (E3_RESULT_DIR / "metrics.json").write_text(
        json.dumps(report, indent=4, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )

    predictions.to_csv(
        E3_RESULT_DIR / "predictions.csv",
        index=False,
    )

    shutil.copy2(
        E0_RESULT_DIR / "training_history.csv",
        E3_RESULT_DIR / "training_history.csv",
    )

    print("\n========== E3 RESULTS ==========")
    print(f"Threshold: {threshold:.10f}")

    for key in (
        "accuracy", "precision", "recall", "f1",
        "roc_auc", "fpr", "fnr", "detection_error",
        "balanced_accuracy",
    ):
        print(f"{key}: {metrics[key]:.6f}")

    print(f"Best iteration: {model.best_iteration}")
    print(f"Test samples: {metrics['test_samples']}")
    print(f"Model reused from: E0_baseline_f1")
    print(f"Results: {E3_RESULT_DIR}")
    print("STATUS: SUCCESS")


if __name__ == "__main__":
    main()
