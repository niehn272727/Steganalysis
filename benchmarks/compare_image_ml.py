"""
StegaDetect - Image ML Benchmark Comparison.

Compare SPAM-686 and Full SRM using the same
XGBoost classifier and held-out test dataset.

All experimental metrics are loaded from saved artifacts.

References:
    SPAM:
    DOI: 10.1109/TIFS.2010.2045842

    Spatial Rich Models:
    DOI: 10.1109/TIFS.2012.2190402

    XGBoost:
    DOI: 10.1145/2939672.2939785

    https://scikit-learn.org/stable/modules/model_evaluation.html
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.metrics import (
    roc_curve,
    roc_auc_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)


# ==========================================
# 1. CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

OUTPUT_DIR = ROOT / "results" / "image_ml_comparison"

MODELS = {
    "SPAM-686": {
        "result_dir": (
            ROOT / "results/image_ml_spam_benchmark"
        ),
        "feature_stats": (
            ROOT
            / "results/image_ml_spam_benchmark"
            / "spam_extraction_stats.json"
        ),
        "config": (
            ROOT
            / "models/image_ml_spam_benchmark"
            / "spam_xgboost_config.json"
        ),
    },
    "Full SRM": {
        "result_dir": (
            ROOT / "results/image_ml_srm_pilot"
        ),
        "feature_stats": (
            ROOT
            / "results/image_ml_srm_pilot"
            / "srm_extraction_stats.json"
        ),
        "config": (
            ROOT
            / "models/image_ml_srm_pilot"
            / "srm_xgboost_config.json"
        ),
    },
}

COLORS = ["#4472C4", "#21918C"]

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "figure.dpi": 120,
    "savefig.dpi": 300,
})


# ==========================================
# 2. LOAD EXPERIMENT ARTIFACTS
# ==========================================

def load_json(path):

    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_experiments():

    experiments = {}

    for name, paths in MODELS.items():

        directory = paths["result_dir"]

        experiments[name] = {
            "metrics": load_json(
                directory / "metrics.json"
            ),
            "extraction": load_json(
                paths["feature_stats"]
            ),
            "inference": load_json(
                directory / "inference_verification.json"
            ),
            "config": load_json(
                paths["config"]
            ),
            "predictions": pd.read_csv(
                directory / "predictions.csv",
                keep_default_na=False,
            ),
            "metadata": pd.read_csv(
                directory / "dataset_splits.csv",
                keep_default_na=False,
            ),
        }

    return experiments


# ==========================================
# 3. BENCHMARK VALIDATION
# ==========================================

def validate_experiments(experiments):

    spam = experiments["SPAM-686"]
    srm = experiments["Full SRM"]

    pd.testing.assert_frame_equal(
        spam["metadata"],
        srm["metadata"],
    )

    columns = [
        "sample_id",
        "file",
        "group_id",
        "split",
        "embed_method",
        "true_label",
    ]

    pd.testing.assert_frame_equal(
        spam["predictions"][columns],
        srm["predictions"][columns],
    )

    if (
        spam["config"]["xgboost_parameters"]
        != srm["config"]["xgboost_parameters"]
    ):
        raise ValueError(
            "XGBoost parameters do not match."
        )

    if (
        spam["config"]["threshold_selection"]
        != srm["config"]["threshold_selection"]
    ):
        raise ValueError(
            "Threshold selection methods do not match."
        )

    metadata = spam["metadata"]

    if (
        metadata.groupby("group_id")["split"]
        .nunique().max() != 1
    ):
        raise ValueError(
            "Group-based data leakage detected."
        )

    for name, data in experiments.items():

        df = data["predictions"]
        metrics = data["metrics"]["test_metrics"]
        config = data["config"]
        extraction = data["extraction"]
        inference = data["inference"]

        if not (df["split"] == "test").all():
            raise ValueError(
                f"{name}: Non-test samples detected."
            )

        if df["sample_id"].duplicated().any():
            raise ValueError(
                f"{name}: Duplicate test sample IDs."
            )

        if len(df) != metrics["test_samples"]:
            raise ValueError(
                f"{name}: Test sample count mismatch."
            )

        test_metadata = metadata[
            metadata["split"] == "test"
        ]

        pd.testing.assert_frame_equal(
            df[["sample_id", "label"]].reset_index(drop=True),
            test_metadata[["sample_id", "label"]]
            .reset_index(drop=True),
        )

        y_true = df["true_label"].to_numpy()
        y_pred = df["predicted_label"].to_numpy()
        scores = df["stego_score"].to_numpy()

        if not np.isin(y_true, [0, 1]).all():
            raise ValueError("Invalid ground truth labels.")

        if not np.isin(y_pred, [0, 1]).all():
            raise ValueError("Invalid predicted labels.")

        np.testing.assert_array_equal(
            y_true,
            df["label"].to_numpy(),
        )

        if (
            not np.isfinite(scores).all()
            or not ((scores >= 0) & (scores <= 1)).all()
        ):
            raise ValueError("Invalid prediction scores.")

        threshold = config["classification_threshold"]

        np.testing.assert_array_equal(
            y_pred,
            (scores >= threshold).astype(int),
        )

        calculated = {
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
        }

        for key, value in calculated.items():

            if not np.isclose(
                value, metrics[key], atol=1e-8
            ):
                raise ValueError(
                    f"{name}: Metric mismatch: {key}"
                )

        tn, fp, fn, tp = confusion_matrix(
            y_true, y_pred, labels=[0, 1]
        ).ravel()

        for key, value in zip(
            ["tn", "fp", "fn", "tp"],
            [tn, fp, fn, tp],
        ):
            if value != metrics[key]:
                raise ValueError(
                    f"{name}: Confusion matrix mismatch."
                )

        if inference["status"] != "SUCCESS":
            raise ValueError(
                f"{name}: Inference verification failed."
            )

        if inference["consistency_passed"] != len(df):
            raise ValueError(
                f"{name}: Inconsistent predictions."
            )

        if inference["consistency_failed"] != 0:
            raise ValueError(
                f"{name}: Inference mismatches detected."
            )

        if inference["cpu_threads"] != 2:
            raise ValueError(
                f"{name}: Unexpected CPU configuration."
            )

        if (
            config["xgboost_parameters"]["n_jobs"]
            != inference["cpu_threads"]
        ):
            raise ValueError(
                f"{name}: CPU configuration mismatch."
            )

        if (
            extraction["feature_dimension"]
            != config["feature_dimension"]
        ):
            raise ValueError(
                f"{name}: Feature dimension mismatch."
            )

        if extraction["total_images"] != len(metadata):
            raise ValueError(
                f"{name}: Extraction sample count mismatch."
            )

        print(f"{name}: Validation PASSED")

    print("Benchmark consistency: PASSED")


# ==========================================
# 4. BUILD SUMMARY TABLE
# ==========================================

def build_summary(experiments):

    rows = []

    for name, data in experiments.items():

        metrics = data["metrics"]
        test = metrics["test_metrics"]
        val = metrics["validation_metrics"]
        ext = data["extraction"]
        inf = data["inference"]

        rows.append({
            "model": name,
            "total_images": ext["total_images"],
            "test_samples": test["test_samples"],
            "feature_dimension": ext["feature_dimension"],
            "feature_storage_mb": (
                ext["feature_storage_bytes"] / 1_000_000
            ),
            "cpu_threads": inf["cpu_threads"],
            "threshold": test["threshold"],
            "best_iteration": metrics["best_iteration"],
            "validation_auc": val["roc_auc"],
            "validation_f1": val["f1"],
            "accuracy": test["accuracy"],
            "precision": test["precision"],
            "recall": test["recall"],
            "f1": test["f1"],
            "roc_auc": test["roc_auc"],
            "tn": test["tn"],
            "fp": test["fp"],
            "fn": test["fn"],
            "tp": test["tp"],
            "fpr": test["fpr"],
            "fnr": test["fnr"],
            "detection_error": test["detection_error"],
            "balanced_accuracy": (
                1 - test["detection_error"]
            ),
            "training_time_sec": (
                metrics["training_time_sec"]
            ),
            "extraction_time_ms": ext["average_time_ms"],
            "classifier_time_ms": (
                test["average_inference_time_ms"]
            ),
            "end_to_end_time_ms": (
                inf["average_inference_time_ms"]
            ),
            "median_inference_ms": (
                inf["median_inference_time_ms"]
            ),
            "p95_inference_ms": (
                inf["p95_inference_time_ms"]
            ),
            "consistency_rate": inf["consistency_rate"],
        })

    return pd.DataFrame(rows)


# ==========================================
# 5. SAVE FIGURE
# ==========================================

def save_figure(fig, filename):

    fig.tight_layout()

    path = OUTPUT_DIR / filename

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print("Saved:", path.name)


# ==========================================
# 6. CLASSIFICATION METRICS
# ==========================================

def plot_classification(summary):

    metrics = [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
    ]

    labels = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1-score",
        "ROC-AUC",
    ]

    x = np.arange(len(metrics))
    width = 0.35

    fig, ax = plt.subplots(figsize=(11, 6))

    for i, row in summary.iterrows():

        values = [
            row[key] * 100 for key in metrics
        ]

        bars = ax.bar(
            x + (i - 0.5) * width,
            values,
            width,
            label=row["model"],
            color=COLORS[i],
        )

        ax.bar_label(
            bars,
            fmt="%.2f",
            padding=3,
            fontsize=9,
        )

    ax.set_xticks(x, labels)
    ax.set_ylim(0, 115)
    ax.set_ylabel("Metric value (%)")

    ax.set_title(
        "Classification Performance on the Pilot Test Set"
    )

    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    save_figure(
        fig,
        "classification_comparison.png",
    )


# ==========================================
# 7. ROC CURVE COMPARISON
# ==========================================

def plot_roc(experiments):

    fig, ax = plt.subplots(figsize=(7, 7))

    for i, (name, data) in enumerate(
        experiments.items()
    ):

        df = data["predictions"]

        fpr, tpr, _ = roc_curve(
            df["true_label"],
            df["stego_score"],
        )

        auc = roc_auc_score(
            df["true_label"],
            df["stego_score"],
        )

        ax.plot(
            fpr,
            tpr,
            color=COLORS[i],
            linewidth=2,
            label=f"{name} (AUC = {auc:.4f})",
        )

    ax.plot(
        [0, 1],
        [0, 1],
        "--",
        color="gray",
        label="Random classifier",
    )

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve Comparison")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.2)

    save_figure(
        fig,
        "roc_comparison.png",
    )


# ==========================================
# 8. CONFUSION MATRIX COMPARISON
# ==========================================

def plot_confusion_matrices(experiments):

    fig, axes = plt.subplots(
        1, 2, figsize=(11, 5)
    )

    for ax, (name, data) in zip(
        axes, experiments.items()
    ):

        df = data["predictions"]

        cm = confusion_matrix(
            df["true_label"],
            df["predicted_label"],
            labels=[0, 1],
        )

        display = ConfusionMatrixDisplay(
            confusion_matrix=cm,
            display_labels=["Cover", "Stego"],
        )

        display.plot(
            ax=ax,
            cmap="Blues",
            colorbar=False,
            values_format="d",
            im_kw={"vmin": 0, "vmax": 54},
        )

        ax.set_title(name + " + XGBoost")

    fig.suptitle(
        "Confusion Matrix Comparison"
    )

    save_figure(
        fig,
        "confusion_matrix_comparison.png",
    )


# ==========================================
# 9. DETECTION ERROR COMPARISON
# ==========================================

def plot_detection_error(summary):

    metrics = [
        "fpr",
        "fnr",
        "detection_error",
    ]

    labels = ["FPR", "FNR", "PE"]

    x = np.arange(len(metrics))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 6))

    for i, row in summary.iterrows():

        values = [
            row[key] * 100 for key in metrics
        ]

        bars = ax.bar(
            x + (i - 0.5) * width,
            values,
            width,
            color=COLORS[i],
            label=row["model"],
        )

        ax.bar_label(
            bars,
            fmt="%.2f",
            padding=3,
        )

    ax.set_xticks(x, labels)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Error rate (%)")
    ax.set_title("Detection Error Comparison")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    save_figure(
        fig,
        "detection_error_comparison.png",
    )


# ==========================================
# 10. EXECUTION TIME COMPARISON
# ==========================================

def plot_execution_time(summary):

    specifications = [
        (
            "training_time_sec",
            "Training time",
            "Seconds",
        ),
        (
            "extraction_time_ms",
            "Feature extraction",
            "Milliseconds / image",
        ),
        (
            "classifier_time_ms",
            "Classifier only",
            "Milliseconds / image",
        ),
        (
            "end_to_end_time_ms",
            "End-to-end inference",
            "Milliseconds / image",
        ),
    ]

    fig, axes = plt.subplots(
        2, 2, figsize=(11, 9)
    )

    for ax, (key, title, unit) in zip(
        axes.flat, specifications
    ):

        bars = ax.bar(
            summary["model"],
            summary[key],
            color=COLORS,
            width=0.5,
        )

        ax.bar_label(
            bars,
            fmt="%.4f",
            padding=4,
        )

        ax.set_ylim(
            0, summary[key].max() * 1.25
        )

        ax.set_title(title)
        ax.set_ylabel(unit)
        ax.grid(axis="y", alpha=0.2)

    fig.suptitle(
        "Computational Cost Comparison"
    )

    save_figure(
        fig,
        "execution_time_comparison.png",
    )


# ==========================================
# 11. FEATURE DIMENSION AND STORAGE
# ==========================================

def plot_feature_dimension(summary):

    fig, axes = plt.subplots(
        1, 2, figsize=(11, 5)
    )

    specifications = [
        (
            "feature_dimension",
            "Feature vector dimension",
            "Number of features",
            "%.0f",
        ),
        (
            "feature_storage_mb",
            "Feature matrix storage",
            "MB (decimal)",
            "%.2f",
        ),
    ]

    for ax, (key, title, unit, fmt) in zip(
        axes, specifications
    ):

        bars = ax.bar(
            summary["model"],
            summary[key],
            color=COLORS,
            width=0.5,
        )

        ax.bar_label(
            bars,
            fmt=fmt,
            padding=4,
        )

        ax.set_ylim(
            0, summary[key].max() * 1.25
        )

        ax.set_title(title)
        ax.set_ylabel(unit)
        ax.grid(axis="y", alpha=0.2)

    save_figure(
        fig,
        "feature_dimension_comparison.png",
    )


# ==========================================
# 12. EMBEDDING METHOD ANALYSIS
# ==========================================

def build_method_summary(experiments):

    rows = []

    for name, data in experiments.items():

        df = data["predictions"]

        for method in ["Cover", "WOW", "S-UNIWARD"]:

            if method == "Cover":

                subset = df[
                    df["true_label"] == 0
                ]

                expected_label = 0

            else:

                subset = df[
                    (df["true_label"] == 1)
                    & (df["embed_method"] == method)
                ]

                expected_label = 1

            if subset.empty:
                raise ValueError(
                    f"Missing samples for {method}."
                )

            correct = int(
                (
                    subset["predicted_label"]
                    == expected_label
                ).sum()
            )

            rows.append({
                "model": name,
                "method": method,
                "samples": len(subset),
                "correct": correct,
                "incorrect": len(subset) - correct,
                "correct_classification_rate": (
                    correct / len(subset)
                ),
            })

    return pd.DataFrame(rows)


def plot_embedding_methods(method_summary):

    methods = [
        "Cover",
        "WOW",
        "S-UNIWARD",
    ]

    x = np.arange(len(methods))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))

    for i, name in enumerate(MODELS):

        subset = (
            method_summary[
                method_summary["model"] == name
            ]
            .set_index("method")
            .loc[methods]
        )

        values = (
            subset["correct_classification_rate"]
            .to_numpy() * 100
        )

        bars = ax.bar(
            x + (i - 0.5) * width,
            values,
            width,
            label=name,
            color=COLORS[i],
        )

        ax.bar_label(
            bars,
            fmt="%.2f",
            padding=3,
        )

    ax.set_xticks(
        x,
        [
            "Cover\n(Specificity)",
            "WOW\n(Recall)",
            "S-UNIWARD\n(Recall)",
        ],
    )

    ax.set_ylim(0, 115)
    ax.set_ylabel("Correct classification rate (%)")

    ax.set_title(
        "Performance by Image Class and Embedding Method"
    )

    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    save_figure(
        fig,
        "embedding_method_comparison.png",
    )


# ==========================================
# 13. MAIN PIPELINE
# ==========================================

def main():

    print("=" * 60)
    print("STEGADETECT - IMAGE ML BENCHMARK")
    print("=" * 60)

    if OUTPUT_DIR.exists() and any(
        OUTPUT_DIR.iterdir()
    ):
        raise FileExistsError(
            f"Output directory is not empty: {OUTPUT_DIR}"
        )

    print("\n[1/5] Loading experiments...")

    experiments = load_experiments()

    print("\n[2/5] Validating benchmark conditions...")

    validate_experiments(experiments)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("\n[3/5] Building benchmark tables...")

    summary = build_summary(experiments)

    summary.to_csv(
        OUTPUT_DIR / "benchmark_summary.csv",
        index=False,
    )

    method_summary = build_method_summary(
        experiments
    )

    method_summary.to_csv(
        OUTPUT_DIR / "embedding_method_summary.csv",
        index=False,
    )

    print("\n[4/5] Generating visualizations...")

    plot_classification(summary)
    plot_roc(experiments)
    plot_confusion_matrices(experiments)
    plot_detection_error(summary)
    plot_execution_time(summary)
    plot_feature_dimension(summary)
    plot_embedding_methods(method_summary)

    print("\n[5/5] Benchmark results...")

    columns = [
        "model",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "detection_error",
        "end_to_end_time_ms",
    ]

    print(
        summary[columns].to_string(
            index=False
        )
    )

    print("\nEmbedding method analysis:")

    print(
        method_summary.to_string(
            index=False
        )
    )

    print("\nOutput directory:", OUTPUT_DIR)

    print("=" * 60)
    print("BENCHMARK COMPLETED SUCCESSFULLY")
    print("=" * 60)


if __name__ == "__main__":
    main()
