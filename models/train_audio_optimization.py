"""Stage 3 Audio XGBoost Optimization - StegaDetect TV4."""

import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.metrics import (
    ConfusionMatrixDisplay,
    roc_auc_score,
    roc_curve,
)

from xgboost import XGBClassifier

from evaluation.metrics import (
    evaluate_binary,
    choose_threshold_on_validation,
)


SEED = 42

ROOT = Path("runs/audio_optimization")

FEATURE_PATH = Path(
    "data/processed/audio_full_features.csv"
)

BALANCED_PATH = ROOT / "balanced_train.csv"

REFERENCE_CONFIG = (
    ROOT / "stage2_reference/audio_config.json"
)


def save_json(path, data):
    path.write_text(
        json.dumps(data, indent=2),
        encoding="utf-8"
    )


def calculate_metrics(y, scores, threshold):
    metrics = evaluate_binary(
        y, scores, threshold
    )

    tn = metrics["tn"]
    fp = metrics["fp"]

    specificity = tn / (tn + fp)

    metrics["specificity"] = specificity
    metrics["fpr"] = fp / (tn + fp)

    metrics["balanced_accuracy"] = (
        metrics["recall"] + specificity
    ) / 2

    metrics["n_samples"] = len(y)

    return {
        k: v.item() if isinstance(v, np.generic) else v
        for k, v in metrics.items()
    }


def choose_ba_threshold(y, scores):
    fpr, tpr, thresholds = roc_curve(
        y, scores, drop_intermediate=False
    )

    valid = (
        np.isfinite(thresholds)
        & (thresholds >= 0)
        & (thresholds <= 1)
    )

    fpr = fpr[valid]
    tpr = tpr[valid]
    thresholds = thresholds[valid]

    ba = (tpr + 1 - fpr) / 2

    best = np.flatnonzero(
        np.isclose(ba, ba.max(), atol=1e-12, rtol=0)
    )

    # Tie-break: prefer higher recall.
    idx = best[np.argmax(tpr[best])]

    return float(thresholds[idx])


def save_confusion(metrics, path, title):
    matrix = np.array([
        [metrics["tn"], metrics["fp"]],
        [metrics["fn"], metrics["tp"]]
    ])

    fig, ax = plt.subplots(figsize=(5, 4))

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=["Cover", "Stego"]
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        colorbar=False
    )

    ax.set_title(title)

    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def evaluate_payloads(test, scores, threshold, name):
    rows = []

    for payload in [0.1, 0.2, 0.4]:
        mask = (
            (test["label"] == 0)
            | (test["payload"] == payload)
        ).to_numpy()

        metrics = calculate_metrics(
            test.loc[mask, "label"].to_numpy(),
            scores[mask],
            threshold
        )

        rows.append({
            "experiment": name,
            "payload": payload,
            **metrics
        })

    return rows


def main():
    ROOT.mkdir(parents=True, exist_ok=True)

    reference = json.loads(
        REFERENCE_CONFIG.read_text()
    )

    feature_names = reference["feature_names"]
    base_params = reference["parameters"]

    df = pd.read_csv(FEATURE_PATH)

    train = df[df["split"] == "train"].copy()
    val = df[df["split"] == "val"].copy()
    test = df[df["split"] == "test"].copy()

    balanced_ids = pd.read_csv(BALANCED_PATH)

    assert balanced_ids["sample_id"].is_unique
    assert set(balanced_ids["sample_id"]).issubset(
        set(train["sample_id"])
    )

    balanced = train.merge(
        balanced_ids[["sample_id"]],
        on="sample_id",
        validate="one_to_one"
    )

    assert len(balanced) == 7112
    assert len(train) == 14224
    assert len(val) == 2984
    assert len(test) == 3060

    assert len(feature_names) == 32
    assert balanced["label"].value_counts()[0] == 3556
    assert balanced["label"].value_counts()[1] == 3556

    assert not set(train["group_id"]) & set(val["group_id"])
    assert not set(train["group_id"]) & set(test["group_id"])
    assert not set(val["group_id"]) & set(test["group_id"])

    assert np.isfinite(
        df[feature_names].to_numpy()
    ).all()

    X_val = val[feature_names].to_numpy()
    y_val = val["label"].to_numpy()

    X_test = test[feature_names].to_numpy()
    y_test = test["label"].to_numpy()

    weight = (
        (train["label"] == 0).sum()
        / (train["label"] == 1).sum()
    )

    setups = [
        (
            "original",
            train,
            1.0,
            "E0_baseline_f1",
            "E3_baseline_ba"
        ),
        (
            "weighted",
            train,
            float(weight),
            "E1_weighted_f1",
            "E4_weighted_ba"
        ),
        (
            "balanced",
            balanced,
            1.0,
            "E2_balanced_f1",
            "E5_balanced_ba"
        ),
    ]

    candidates = []
    validation_rows = []

    print("=" * 65)
    print("STAGE 3 - AUDIO XGBOOST OPTIMIZATION")
    print("=" * 65)

    print("Features:", len(feature_names))
    print("Original train:", len(train))
    print("Balanced train:", len(balanced))
    print("Validation:", len(val))
    print("Test:", len(test))
    print("Random seed:", SEED)

    # Phase 1: train and select using validation only.

    for mode, data, class_weight, f1_name, ba_name in setups:

        print("\n" + "=" * 65)
        print("TRAINING:", mode.upper())
        print("Samples:", len(data))
        print("Scale positive weight:", class_weight)

        params = {
            **base_params,
            "scale_pos_weight": class_weight,
            "random_state": SEED
        }

        model = XGBClassifier(**params)

        start = time.perf_counter()

        model.fit(
            data[feature_names].to_numpy(),
            data["label"].to_numpy()
        )

        training_sec = time.perf_counter() - start

        val_scores = model.predict_proba(X_val)[:, 1]

        thresholds = [
            (
                f1_name,
                "f1",
                choose_threshold_on_validation(
                    y_val, val_scores
                )
            ),
            (
                ba_name,
                "balanced_accuracy",
                choose_ba_threshold(
                    y_val, val_scores
                )
            )
        ]

        for name, method, threshold in thresholds:

            metrics = calculate_metrics(
                y_val, val_scores, threshold
            )

            validation_rows.append({
                "experiment": name,
                "training_mode": mode,
                "train_samples": len(data),
                "scale_pos_weight": class_weight,
                "threshold_method": method,
                **metrics
            })

            candidates.append({
                "name": name,
                "model": model,
                "mode": mode,
                "method": method,
                "params": params,
                "threshold": threshold,
                "validation": metrics,
                "training_sec": training_sec,
                "train_samples": len(data)
            })

            print(
                f"{name}: "
                f"Threshold={threshold:.6f} | "
                f"BA={metrics['balanced_accuracy']:.4f} | "
                f"FPR={metrics['fpr']:.4f} | "
                f"AUC={metrics['roc_auc']:.4f}"
            )

    # Freeze model selection before evaluating test.
    # Primary: validation balanced accuracy.
    # Tie-break: validation recall, then ROC-AUC.

    selected = max(
        candidates,
        key=lambda c: (
            c["validation"]["balanced_accuracy"],
            c["validation"]["recall"],
            c["validation"]["roc_auc"]
        )
    )

    save_json(
        ROOT / "selection.json",
        {
            "selected_experiment": selected["name"],
            "selection_split": "validation",
            "selection_metric": "balanced_accuracy",
            "tie_break": ["recall", "roc_auc"],
            "validation_metrics": selected["validation"]
        }
    )

    pd.DataFrame(validation_rows).to_csv(
        ROOT / "validation_metrics.csv",
        index=False
    )

    print("\n" + "=" * 65)
    print("SELECTED ON VALIDATION:", selected["name"])
    print("=" * 65)

    # Phase 2: final test benchmark.

    test_rows = []
    payload_rows = []

    fig, ax = plt.subplots(figsize=(7, 5))
    plotted_modes = set()

    for candidate in candidates:

        name = candidate["name"]
        model = candidate["model"]
        threshold = candidate["threshold"]

        out = ROOT / name
        out.mkdir(parents=True, exist_ok=True)

        scores = model.predict_proba(X_test)[:, 1]

        metrics = calculate_metrics(
            y_test, scores, threshold
        )

        test_rows.append({
            "experiment": name,
            "training_mode": candidate["mode"],
            "train_samples": candidate["train_samples"],
            "scale_pos_weight":
                candidate["params"]["scale_pos_weight"],
            "threshold_method": candidate["method"],
            **metrics
        })

        config = {
            "model_name": f"Audio XGBoost {name}",
            "feature_names": feature_names,
            "extended": False,
            "threshold": threshold,
            "training_sec": candidate["training_sec"],
            "validation_metrics": candidate["validation"],
            "parameters": candidate["params"],
            "experiment": name,
            "threshold_method": candidate["method"],
            "train_samples": candidate["train_samples"],
            "random_seed": SEED
        }

        model.save_model(
            str(out / "audio_xgboost.json")
        )

        save_json(
            out / "audio_config.json",
            config
        )

        save_json(
            out / "metrics.json",
            {
                "validation": candidate["validation"],
                "test": metrics
            }
        )

        predictions = test[
            [
                "sample_id",
                "group_id",
                "cover_id",
                "label",
                "payload"
            ]
        ].copy()

        predictions["y_score"] = scores

        predictions["y_pred"] = (
            scores >= threshold
        ).astype(int)

        predictions["threshold"] = threshold

        predictions.to_csv(
            out / "test_predictions.csv",
            index=False
        )

        save_confusion(
            metrics,
            out / "confusion_matrix.png",
            name
        )

        payload_rows.extend(
            evaluate_payloads(
                test, scores, threshold, name
            )
        )

        mode = candidate["mode"]

        if mode not in plotted_modes:

            fpr, tpr, _ = roc_curve(
                y_test, scores
            )

            auc = roc_auc_score(
                y_test, scores
            )

            ax.plot(
                fpr, tpr,
                label=f"{mode} (AUC={auc:.4f})"
            )

            plotted_modes.add(mode)

    ax.plot(
        [0, 1], [0, 1],
        linestyle="--",
        label="Random classifier"
    )

    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Audio Optimization - Test ROC")
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        ROOT / "roc_comparison.png",
        dpi=200
    )

    plt.close(fig)

    results = pd.DataFrame(test_rows)

    results.to_csv(
        ROOT / "test_metrics.csv",
        index=False
    )

    pd.DataFrame(payload_rows).to_csv(
        ROOT / "payload_metrics.csv",
        index=False
    )

    print("\n===== FINAL TEST BENCHMARK =====")

    columns = [
        "experiment",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "balanced_accuracy",
        "specificity",
        "fpr",
        "threshold"
    ]

    print(
        results[columns].round(4).to_string(
            index=False
        )
    )

    print("\nSelected model:", selected["name"])
    print("Results saved to:", ROOT)
    print("TRAINING AND BENCHMARK COMPLETED")


if __name__ == "__main__":
    main()