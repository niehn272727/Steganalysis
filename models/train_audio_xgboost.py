
"""Audio XGBoost training and benchmark - StegaDetect TV4."""

import argparse
import json
import platform
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb

from evaluation.metrics import (
    evaluate_binary,
    choose_threshold_on_validation,
    roc_points,
)


SEED = 42

PAYLOADS = [0.1, 0.2, 0.4]


def save_json(path, data):
    path.write_text(
        json.dumps(data, indent=2),
        encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--features", required=True)
    parser.add_argument("--output", required=True)

    args = parser.parse_args()

    start = time.perf_counter()

    feature_path = Path(args.features)
    output = Path(args.output)

    output.mkdir(parents=True, exist_ok=True)

    # 1. Load feature table and configuration
    df = pd.read_csv(feature_path)

    feature_info = json.loads(
        feature_path.with_suffix(".json").read_text()
    )

    all_features = feature_info["feature_names"]

    baseline_features = [
        name for name in all_features
        if not name.startswith(("mfcc_", "spectral_"))
        and name not in [
            "low_freq_ratio",
            "high_freq_ratio"
        ]
    ]

    configurations = {
        "baseline": baseline_features,
        "extended": all_features
    }

    train = df[df["split"] == "train"].copy()
    val = df[df["split"] == "val"].copy()
    test = df[df["split"] == "test"].copy()

    for part in (train, val, test):
        if set(part["label"]) != {0, 1}:
            raise ValueError(
                "Each split must contain both classes"
            )

    # 2. Handle class imbalance
    negatives = int((train["label"] == 0).sum())
    positives = int((train["label"] == 1).sum())

    class_weight = negatives / positives

    params = {
        "n_estimators": 200,
        "max_depth": 4,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "tree_method": "hist",
        "scale_pos_weight": class_weight,
        "random_state": SEED,
        "n_jobs": 4,
    }

    print("=" * 55)
    print("AUDIO XGBOOST TRAINING")
    print("=" * 55)
    print("Train:", len(train))
    print("Validation:", len(val))
    print("Test:", len(test))
    print("Scale positive weight:", class_weight)

    models = {}
    configs = {}
    validation_rows = []

    # 3. Train both configurations
    # Model selection uses validation only
    for name, columns in configurations.items():

        print(f"\nTraining: {name}")
        print("Features:", len(columns))

        t0 = time.perf_counter()

        model = xgb.XGBClassifier(**params)

        model.fit(
            train[columns],
            train["label"],
            eval_set=[
                (val[columns], val["label"])
            ],
            verbose=False
        )

        training_sec = time.perf_counter() - t0

        val_scores = model.predict_proba(
            val[columns]
        )[:, 1]

        threshold = choose_threshold_on_validation(
            val["label"],
            val_scores
        )

        val_metrics = evaluate_binary(
            val["label"],
            val_scores,
            threshold
        )

        model.save_model(
            output / f"audio_{name}.json"
        )

        config = {
            "model_name": f"Audio XGBoost {name}",
            "feature_names": columns,
            "extended": name == "extended",
            "threshold": float(threshold),
            "training_sec": float(training_sec),
            "validation_metrics": val_metrics,
            "parameters": params
        }

        save_json(
            output / f"config_{name}.json",
            config
        )

        models[name] = model
        configs[name] = config

        validation_rows.append({
            "model": name,
            "feature_count": len(columns),
            "training_sec": training_sec,
            **val_metrics
        })

        print(
            "Validation AUC:",
            round(val_metrics["roc_auc"], 4)
        )

        print(
            "Validation F1:",
            round(val_metrics["f1"], 4)
        )

        print("Threshold:", round(threshold, 4))
        print("Training seconds:", round(training_sec, 3))

    validation_df = pd.DataFrame(validation_rows)

    validation_df.to_csv(
        output / "validation_metrics.csv",
        index=False
    )

    # 4. Select best model BEFORE test evaluation
    best_name = max(
        configs,
        key=lambda name:
            configs[name]["validation_metrics"]["roc_auc"]
    )

    print("\nSelected model:", best_name)

    models[best_name].save_model(
        output / "audio_xgboost.json"
    )

    save_json(
        output / "audio_config.json",
        configs[best_name]
    )

    # 5. Final test benchmark
    test_rows = []
    prediction_rows = []

    fig, ax = plt.subplots(figsize=(7, 6))

    for name, model in models.items():

        config = configs[name]
        columns = config["feature_names"]
        threshold = config["threshold"]

        t0 = time.perf_counter()

        scores = model.predict_proba(
            test[columns]
        )[:, 1]

        prediction_sec = time.perf_counter() - t0

        evaluated = test.copy()
        evaluated["score"] = scores

        evaluated["prediction"] = (
            scores >= threshold
        ).astype(int)

        overall = evaluate_binary(
            evaluated["label"],
            evaluated["score"],
            threshold
        )

        test_rows.append({
            "model": name,
            "payload": "overall",
            "n_samples": len(evaluated),
            **overall
        })

        # Compare cover vs each payload separately
        for payload in PAYLOADS:

            subset = evaluated[
                (evaluated["label"] == 0)
                | np.isclose(
                    evaluated["payload"],
                    payload
                )
            ]

            metrics = evaluate_binary(
                subset["label"],
                subset["score"],
                threshold
            )

            test_rows.append({
                "model": name,
                "payload": str(payload),
                "n_samples": len(subset),
                **metrics
            })

        # Save individual predictions
        for row in evaluated.to_dict("records"):

            prediction_rows.append({
                "model": name,
                "sample_id": row["sample_id"],
                "group_id": row["group_id"],
                "label": row["label"],
                "payload": row["payload"],
                "score": row["score"],
                "prediction": row["prediction"],
                "threshold": threshold
            })

        fpr, tpr, _ = roc_points(
            evaluated["label"],
            evaluated["score"]
        )

        ax.plot(
            fpr,
            tpr,
            label=(
                f"{name} "
                f"(AUC={overall['roc_auc']:.3f})"
            )
        )

        configs[name]["test_prediction_sec"] = (
            prediction_sec
        )

    # 6. ROC curve
    ax.plot(
        [0, 1],
        [0, 1],
        "--",
        label="Random classifier"
    )

    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Audio Steganalysis - ROC Curve")
    ax.legend()
    ax.grid(alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        output / "roc_curve.png",
        dpi=180
    )

    plt.close(fig)

    # 7. Save benchmark tables
    results = pd.DataFrame(test_rows)

    results.to_csv(
        output / "test_metrics.csv",
        index=False
    )

    pd.DataFrame(prediction_rows).to_csv(
        output / "test_predictions.csv",
        index=False
    )

    # 8. Payload comparison chart
    payload_results = results[
        results["payload"] != "overall"
    ]

    chart_data = payload_results.pivot(
        index="payload",
        columns="model",
        values="roc_auc"
    )

    ax = chart_data.plot(
        kind="bar",
        figsize=(8, 5),
        rot=0
    )

    ax.axhline(0.5, linestyle="--")
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Payload (bit/sample)")
    ax.set_ylabel("ROC-AUC")
    ax.set_title("Audio Detection by Payload")

    plt.tight_layout()

    plt.savefig(
        output / "payload_auc.png",
        dpi=180
    )

    plt.close()

    # 9. Feature importance of selected model
    importance = pd.DataFrame({
        "feature": configs[best_name]["feature_names"],
        "importance": models[best_name].feature_importances_
    }).sort_values(
        "importance",
        ascending=False
    )

    importance.to_csv(
        output / "feature_importance.csv",
        index=False
    )

    ax = importance.head(15).sort_values(
        "importance"
    ).plot.barh(
        x="feature",
        y="importance",
        legend=False,
        figsize=(8, 6)
    )

    ax.set_title(
        f"Top 15 Features - {best_name}"
    )

    plt.tight_layout()

    plt.savefig(
        output / "feature_importance.png",
        dpi=180
    )

    plt.close()

    # 10. Resource and experiment summary
    summary = {
        "selected_model": best_name,
        "selection_metric": "validation_roc_auc",
        "train_samples": len(train),
        "validation_samples": len(val),
        "test_samples": len(test),
        "feature_extraction_sec": feature_info["elapsed_sec"],
        "total_training_benchmark_sec":
            time.perf_counter() - start,
        "platform": platform.platform(),
        "processor": platform.machine(),
        "xgboost_version": xgb.__version__,
        "configurations": configs
    }

    save_json(
        output / "experiment_summary.json",
        summary
    )

    print("\n" + "=" * 55)
    print("FINAL TEST RESULTS")
    print("=" * 55)

    print(
        results[[
            "model",
            "payload",
            "n_samples",
            "accuracy",
            "precision",
            "recall",
            "f1",
            "roc_auc"
        ]].round(4).to_string(index=False)
    )

    print("\nSelected model:", best_name)

    print(
        "Total seconds:",
        round(time.perf_counter() - start, 3)
    )

    print("Results saved to:", output)


if __name__ == "__main__":
    main()
