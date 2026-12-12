"""External-memory XGBoost training for Full SRM."""

import argparse
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from features.extract_image_features import load_metadata
from features.extract_srm_checkpoint import sha256_file

from models.srm_external_data import (
    SRMCheckpointStore,
    SRMDataIter,
)

from models.train_image_ml import (
    get_xgb_params,
    select_experiment_threshold,
    calculate_detection_error,
    save_artifacts,
    save_visualizations,
    evaluate_binary,
    predict_labels,
)


def predict_batches(model, store, indices):
    scores = []
    elapsed = 0.0

    for X, _ in store.iter_batches(indices):
        start = time.perf_counter()
        scores.append(model.predict_proba(X)[:, 1])
        elapsed += time.perf_counter() - start

    scores = np.concatenate(scores)

    if not np.isfinite(scores).all():
        raise ValueError("Invalid prediction scores")

    return scores, elapsed


def run(args):
    pipeline_start = time.perf_counter()

    for directory in (args.model_dir, args.result_dir):
        if directory.exists() and any(directory.iterdir()):
            raise FileExistsError(
                f"Output directory is not empty: {directory}"
            )

    store = SRMCheckpointStore(args.feature_dir)

    if sha256_file(args.metadata) != store.config["metadata_sha256"]:
        raise ValueError("Source metadata checksum mismatch")

    pd.testing.assert_frame_equal(
        load_metadata(args.metadata),
        store.metadata,
    )

    datasets = store.datasets(args.balance_mode)

    y_train = datasets["train"]["y"]
    y_val = datasets["val"]["y"]
    y_test = datasets["test"]["y"]

    n_cover = int(np.sum(y_train == 0))
    n_stego = int(np.sum(y_train == 1))

    weight = (
        n_cover / n_stego
        if args.balance_mode == "weighted"
        else 1.0
    )

    params = get_xgb_params(args.n_jobs)

    rounds = params.pop("n_estimators")
    early_stopping = params.pop("early_stopping_rounds")

    params["nthread"] = params.pop("n_jobs")
    params["seed"] = params.pop("random_state")
    params["scale_pos_weight"] = weight
    params["max_bin"] = 256
    params["max_cached_hist_node"] = 2

    if args.smoke:
        rounds = 3

    print("Balance mode:", args.balance_mode)
    print("Threshold metric:", args.threshold_metric)
    print("Scale positive weight:", weight)
    print("Boosting rounds:", rounds)
    print("Smoke test:", args.smoke)

    history = {}

    with tempfile.TemporaryDirectory(
        prefix="srm_external_", dir="/tmp"
    ) as tmp:

        training_start = time.perf_counter()

        train_iter = SRMDataIter(
            store,
            datasets["train"]["X"],
            f"{tmp}/train"
        )

        val_iter = SRMDataIter(
            store,
            datasets["val"]["X"],
            f"{tmp}/val"
        )

        print("Building external Train matrix...", flush=True)

        dtrain = xgb.DMatrix(
            train_iter,
            nthread=args.n_jobs,
        )

        print("Building external Validation matrix...", flush=True)

        dval = xgb.DMatrix(
            val_iter,
            nthread=args.n_jobs,
        )

        assert dtrain.num_row() == len(y_train)
        assert dval.num_row() == len(y_val)
        assert dtrain.num_col() == store.dimension
        assert dval.num_col() == store.dimension

        matrix_time = time.perf_counter() - training_start

        print("Matrix preparation seconds:", matrix_time)
        print("Training XGBoost...", flush=True)

        fit_start = time.perf_counter()

        booster = xgb.train(
            params,
            dtrain,
            num_boost_round=rounds,
            evals=[
                (dtrain, "validation_0"),
                (dval, "validation_1"),
            ],
            evals_result=history,
            early_stopping_rounds=early_stopping,
            verbose_eval=10 if args.smoke else 50,
        )

        fit_time = time.perf_counter() - fit_start

        training_time = time.perf_counter() - training_start

        best_iteration = int(booster.best_iteration)
        best_score = float(booster.best_score)

        temporary_model = Path(tmp) / "booster.json"

        booster.save_model(str(temporary_model))

        model = xgb.XGBClassifier(n_jobs=args.n_jobs)
        model.load_model(str(temporary_model))

        assert model.best_iteration == best_iteration

        del booster, dval, dtrain
        del val_iter, train_iter

    print("Selecting threshold on Validation...")

    val_scores, _ = predict_batches(
        model, store, datasets["val"]["X"]
    )

    assert len(val_scores) == len(y_val)

    threshold = select_experiment_threshold(
        y_val,
        val_scores,
        metric=args.threshold_metric,
    )

    val_metrics = evaluate_binary(
        y_val, val_scores, threshold=threshold
    )

    training_info = {
        "training_time_sec": float(training_time),
        "best_iteration": best_iteration,
        "best_score": best_score,
        "threshold": float(threshold),
        "validation_metrics": val_metrics,
        "balance_mode": args.balance_mode,
        "threshold_metric": args.threshold_metric,
        "scale_pos_weight": float(weight),
        "train_cover": n_cover,
        "train_stego": n_stego,
    }

    print("Evaluating held-out Test...")

    test_scores, inference_time = predict_batches(
        model, store, datasets["test"]["X"]
    )

    assert len(test_scores) == len(y_test)

    metrics = evaluate_binary(
        y_test,
        test_scores,
        threshold=threshold,
    )

    metrics.update(calculate_detection_error(metrics))

    metrics["test_samples"] = int(len(y_test))

    metrics["total_inference_time_sec"] = float(
        inference_time
    )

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
        predictions["true_label"]
        == predictions["predicted_label"]
    )

    save_artifacts(
        model,
        datasets,
        history,
        training_info,
        metrics,
        predictions,
        args.model_dir,
        args.result_dir,
        feature_extractor="srm",
        n_jobs=args.n_jobs,
    )

    save_visualizations(
        model,
        datasets,
        history,
        training_info,
        metrics,
        predictions,
        args.result_dir,
        feature_extractor="srm",
    )

    config_path = (
        args.model_dir / "srm_xgboost_config.json"
    )

    config = json.loads(config_path.read_text())

    config["training_backend"] = "xgb.train"
    config["data_backend"] = "DMatrix External Memory"
    config["smoke_test"] = args.smoke
    config["source_metadata_sha256"] = store.config[
        "metadata_sha256"
    ]
    config["checkpoint_manifest_sha256"] = sha256_file(
        store.root / "manifest.json"
    )
    config["external_memory_parameters"] = {
        "max_bin": 256,
        "max_cached_hist_node": 2,
        "cache_location": "/tmp",
    }

    config["xgboost_parameters"]["n_estimators"] = rounds

    config_path.write_text(
        json.dumps(config, indent=4),
        encoding="utf-8",
    )

    metrics_path = args.result_dir / "metrics.json"

    report = json.loads(metrics_path.read_text())

    report.update({
        "training_backend": "external_memory",
        "smoke_test": args.smoke,
        "matrix_preparation_time_sec": matrix_time,
        "boosting_time_sec": fit_time,
        "total_pipeline_time_sec": (
            time.perf_counter() - pipeline_start
        ),
    })

    metrics_path.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8",
    )

    print("\n========== RESULTS ==========")

    for key in [
        "accuracy", "precision", "recall", "f1",
        "roc_auc", "fpr", "fnr", "detection_error"
    ]:
        print(f"{key}: {metrics[key]:.6f}")

    print("Balanced accuracy:",
          1 - metrics["detection_error"])

    print("Best iteration:", best_iteration)
    print("Threshold:", threshold)
    print("Training seconds:", training_time)
    print("STATUS: SUCCESS")


def main():
    parser = argparse.ArgumentParser()

    for name in [
        "feature-dir",
        "metadata",
        "model-dir",
        "result-dir",
    ]:
        parser.add_argument(
            f"--{name}", type=Path, required=True
        )

    parser.add_argument(
        "--balance-mode",
        choices=["baseline", "weighted", "balanced"],
        default="baseline",
    )

    parser.add_argument(
        "--threshold-metric",
        choices=["f1", "balanced_accuracy"],
        default="f1",
    )

    parser.add_argument(
        "--n-jobs", type=int, default=2
    )

    parser.add_argument(
        "--smoke", action="store_true"
    )

    args = parser.parse_args()

    if args.n_jobs < 1:
        parser.error("--n-jobs must be positive")

    run(args)


if __name__ == "__main__":
    main()
