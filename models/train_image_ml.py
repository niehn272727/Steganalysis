
"""
StegaDetect - Image Steganalysis using Machine Learning.

Feature extractors: SPAM-686 and Full SRM (Sealwatch).
Classifier: XGBoost.
Labels: Cover = 0, Stego = 1.

References:
https://github.com/uibk-uncover/sealwatch
https://xgboost.readthedocs.io/en/stable/python/sklearn_estimator.html
https://scikit-learn.org/stable/modules/model_evaluation.html

SPAM reference:
Pevny, Bas and Fridrich (2010).
DOI: 10.1109/TIFS.2010.2045842

SRM reference:
Fridrich and Kodovsky (2012).
DOI: 10.1109/TIFS.2012.2190402
"""

import argparse
import json
import time

from pathlib import Path
from importlib.metadata import version

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from xgboost import XGBClassifier
from sklearn.metrics import ConfusionMatrixDisplay

from features.spam import NUM_FEATURES

from features.extract_image_features import (
    load_metadata,
    get_feature_spec,
)

from evaluation.metrics import (
    evaluate_binary,
    choose_threshold_on_validation,
    predict_labels,
    roc_points,
)


# ==========================================
# 1. CONFIGURATION
# ==========================================

ROOT_DIR = Path(__file__).resolve().parents[1]

DEFAULT_FEATURE_DIR = (
    ROOT_DIR / "data" / "processed" / "image_ml"
)

DEFAULT_MODEL_DIR = (
    ROOT_DIR / "models" / "image_ml"
)

DEFAULT_RESULT_DIR = (
    ROOT_DIR / "results" / "image_ml"
)

MODEL_NAME = "SPAM-686 + XGBoost"


def get_model_name(feature_extractor="spam"):
    spec = get_feature_spec(feature_extractor)
    return f"{spec['name']} + XGBoost"


def get_xgb_params(n_jobs=None):
    params = XGB_PARAMS.copy()

    if n_jobs is not None:
        if n_jobs < 1:
            raise ValueError("n_jobs must be positive.")

        params["n_jobs"] = n_jobs

    return params

RANDOM_STATE = 42

LABEL_MAPPING = {
    "cover": 0,
    "stego": 1,
}

XGB_PARAMS = {
    "objective": "binary:logistic",
    "n_estimators": 1000,
    "max_depth": 4,
    "learning_rate": 0.03,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "eval_metric": "logloss",
    "early_stopping_rounds": 50,
    "tree_method": "hist",
    "device": "cpu",
    "random_state": RANDOM_STATE,
    "n_jobs": 4,
}


def build_model(n_jobs=None):
    """Initialize the XGBoost binary classifier."""
    return XGBClassifier(**get_xgb_params(n_jobs))

# ==========================================
# 2. DATA LOADING AND VALIDATION
# ==========================================

def load_training_data(feature_dir, feature_extractor="spam"):
    """Load extracted features and corresponding metadata."""

    spec = get_feature_spec(feature_extractor)
    dimension = spec["dimension"]

    feature_dir = Path(feature_dir)

    feature_path = feature_dir / f"{feature_extractor}_features.npy"
    metadata_path = feature_dir / f"{feature_extractor}_metadata.csv"

    if not feature_path.is_file():
        raise FileNotFoundError(
            f"Feature matrix not found: {feature_path}"
        )

    # Reuse the validated metadata loader.
    metadata = load_metadata(metadata_path)

    X = np.load(feature_path, allow_pickle=False)

    if X.ndim != 2 or X.shape[1] != dimension:
        raise ValueError(
            f"Expected feature matrix (N, {dimension}), "
            f"got {X.shape}"
        )

    if len(X) != len(metadata):
        raise ValueError(
            "Feature matrix and metadata row counts do not match."
        )

    if X.dtype != np.float32:
        raise ValueError(
            f"Expected float32 features, got {X.dtype}"
        )

    if not np.isfinite(X).all():
        raise ValueError(
            "Feature matrix contains NaN or infinite values."
        )

    y = metadata["label"].to_numpy(dtype=np.int32)

    return X, y, metadata


def prepare_splits(X, y, metadata):
    """Use predefined dataset splits without resplitting."""

    datasets = {}

    for split in ("train", "val", "test"):
        mask = metadata["split"].eq(split).to_numpy()

        X_split = X[mask]
        y_split = y[mask]

        if len(X_split) == 0:
            raise ValueError(
                f"The {split} dataset is empty."
            )

        if set(np.unique(y_split)) != {0, 1}:
            raise ValueError(
                f"The {split} dataset must contain "
                "both Cover and Stego samples."
            )

        datasets[split] = {
            "X": X_split,
            "y": y_split,
            "metadata": metadata.loc[mask].reset_index(
                drop=True
            ),
        }

        print(
            f"{split.upper():5s} | "
            f"Total: {len(y_split):6d} | "
            f"Cover: {np.sum(y_split == 0):6d} | "
            f"Stego: {np.sum(y_split == 1):6d}"
        )

    return datasets

# ==========================================
# 3. MODEL TRAINING
# ==========================================


def balance_training_data(datasets, balance_mode="baseline"):
    """Apply balancing to Train only."""
    if balance_mode != "balanced":
        return datasets

    train = datasets["train"]
    metadata = train["metadata"]
    y = train["y"]

    rng = np.random.default_rng(RANDOM_STATE)
    cover_idx = np.flatnonzero(y == 0)

    groups = metadata.iloc[cover_idx]["group_id"].tolist()
    if len(set(groups)) != len(groups):
        raise ValueError("Expected one Cover per training group.")

    rng.shuffle(groups)
    methods = ("WOW", "S-UNIWARD")
    selected = []

    for i, group in enumerate(groups):
        method = methods[i % 2]
        mask = (
            metadata["group_id"].eq(group)
            & metadata["embed_method"].eq(method)
            & metadata["label"].eq(1)
        )
        candidates = np.flatnonzero(mask.to_numpy())

        if len(candidates) != 1:
            raise ValueError(
                f"Expected one {method} sample in group {group}"
            )

        selected.append(int(candidates[0]))

    indices = np.sort(
        np.concatenate([cover_idx, selected])
    )

    result = dict(datasets)
    result["train"] = {
        "X": train["X"][indices],
        "y": y[indices],
        "metadata": metadata.iloc[indices].reset_index(drop=True),
    }

    print("Balanced training dataset:")
    print(result["train"]["metadata"]["label"].value_counts())
    return result


def select_experiment_threshold(y_val, scores, metric="f1"):
    """Select threshold using validation data only."""
    if metric == "f1":
        return choose_threshold_on_validation(y_val, scores)

    from sklearn.metrics import roc_curve

    fpr, tpr, thresholds = roc_curve(
        y_val, scores, drop_intermediate=False
    )

    valid = np.isfinite(thresholds)
    thresholds = thresholds[valid]
    balanced = (tpr[valid] + 1.0 - fpr[valid]) / 2.0

    best = np.flatnonzero(
        np.isclose(balanced, balanced.max(), rtol=0, atol=1e-12)
    )

    # Break ties by choosing the threshold nearest 0.5.
    idx = best[np.argmin(np.abs(thresholds[best] - 0.5))]
    return float(thresholds[idx])


def train_model(
    datasets,
    feature_extractor="spam",
    n_jobs=None,
    balance_mode="baseline",
    threshold_metric="f1",
):
    """Train XGBoost with validation-based early stopping."""

    X_train = datasets["train"]["X"]
    y_train = datasets["train"]["y"]

    X_val = datasets["val"]["X"]
    y_val = datasets["val"]["y"]

    model_name = get_model_name(feature_extractor)

    model = (
        build_model()
        if n_jobs is None
        else build_model(n_jobs=n_jobs)
    )

    n_cover = int(np.sum(y_train == 0))
    n_stego = int(np.sum(y_train == 1))

    scale_pos_weight = (
        n_cover / n_stego
        if balance_mode == "weighted"
        else 1.0
    )

    if balance_mode == "weighted":
        model.set_params(scale_pos_weight=scale_pos_weight)

    print(f"Balance mode: {balance_mode}")
    print(f"Scale positive weight: {scale_pos_weight:.6f}")
    print(f"Threshold metric: {threshold_metric}")
    print("\nTraining XGBoost classifier...")
    print(f"Model: {model_name}")

    start_time = time.perf_counter()

    model.fit(
        X_train,
        y_train,
        eval_set=[
            (X_train, y_train),
            (X_val, y_val),
        ],
        verbose=50,
    )

    training_time = time.perf_counter() - start_time

    # Select the classification threshold on validation only.
    val_scores = model.predict_proba(X_val)[:, 1]

    threshold = select_experiment_threshold(
        y_val,
        val_scores,
        metric=threshold_metric,
    )

    val_metrics = evaluate_binary(
        y_val,
        val_scores,
        threshold=threshold,
    )

    history = model.evals_result()

    training_info = {
        "training_time_sec": float(training_time),
        "best_iteration": int(model.best_iteration),
        "best_score": float(model.best_score),
        "threshold": float(threshold),
        "validation_metrics": val_metrics,
        "balance_mode": balance_mode,
        "threshold_metric": threshold_metric,
        "scale_pos_weight": float(scale_pos_weight),
        "train_cover": n_cover,
        "train_stego": n_stego,
    }

    print("\nTraining completed.")
    print(f"Training time: {training_time:.4f} seconds")
    print(f"Best iteration: {model.best_iteration}")
    print(f"Best validation log loss: {model.best_score}")
    print(f"Selected threshold: {threshold:.6f}")
    print(f"Validation F1: {val_metrics['f1']:.6f}")

    return model, history, training_info

# ==========================================
# 4. MODEL EVALUATION
# ==========================================

def calculate_detection_error(metrics):
    """Calculate steganalysis-specific error metrics."""

    tn = metrics["tn"]
    fp = metrics["fp"]
    fn = metrics["fn"]
    tp = metrics["tp"]

    if (fp + tn) == 0 or (fn + tp) == 0:
        raise ValueError(
            "Both Cover and Stego classes are required."
        )

    false_positive_rate = fp / (fp + tn)
    false_negative_rate = fn / (fn + tp)

    detection_error = 0.5 * (
        false_positive_rate + false_negative_rate
    )

    return {
        "fpr": float(false_positive_rate),
        "fnr": float(false_negative_rate),
        "detection_error": float(detection_error),
    }


def evaluate_model(model, datasets, training_info):
    """Evaluate the trained model on the held-out test set."""

    X_test = datasets["test"]["X"]
    y_test = datasets["test"]["y"]

    threshold = training_info["threshold"]

    print("\nEvaluating on the held-out test set...")

    start_time = time.perf_counter()

    y_score = model.predict_proba(X_test)[:, 1]

    inference_time = time.perf_counter() - start_time

    y_pred = predict_labels(
        y_score,
        threshold=threshold,
    )

    # Reuse the shared evaluation module.
    metrics = evaluate_binary(
        y_test,
        y_score,
        threshold=threshold,
    )

    # Add steganalysis-specific metrics.
    metrics.update(
        calculate_detection_error(metrics)
    )

    metrics["test_samples"] = int(len(y_test))

    metrics["total_inference_time_sec"] = float(
        inference_time
    )

    metrics["average_inference_time_ms"] = float(
        inference_time * 1000 / len(y_test)
    )

    # Preserve metadata for reproducible evaluation.
    predictions = datasets["test"]["metadata"].copy()

    predictions["true_label"] = y_test
    predictions["predicted_label"] = y_pred
    predictions["stego_score"] = y_score

    predictions["correct"] = (
        y_test == y_pred
    )

    print("\n========== TEST RESULTS ==========")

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
        print(f"{key:25s}: {metrics[key]:.6f}")

    print(
        f"Average inference time: "
        f"{metrics['average_inference_time_ms']:.4f} ms"
    )

    print("==================================")

    return metrics, predictions

# ==========================================
# 5. RESULT VISUALIZATION
# ==========================================

def save_visualizations(
    model,
    datasets,
    history,
    training_info,
    metrics,
    predictions,
    result_dir,
    feature_extractor="spam",
):
    """Generate evaluation figures for the research report."""

    model_name = get_model_name(feature_extractor)
    spec = get_feature_spec(feature_extractor)

    from xgboost import plot_importance

    result_dir = Path(result_dir)
    result_dir.mkdir(parents=True, exist_ok=True)

    y_test = datasets["test"]["y"]

    y_score = predictions["stego_score"].to_numpy()
    y_pred = predictions["predicted_label"].to_numpy()

    # --------------------------------------
    # 5.1. Confusion Matrix
    # --------------------------------------

    fig, ax = plt.subplots(figsize=(6, 5))

    ConfusionMatrixDisplay.from_predictions(
        y_test,
        y_pred,
        labels=[0, 1],
        display_labels=["Cover", "Stego"],
        cmap="Blues",
        ax=ax,
    )

    ax.set_title(f"Confusion Matrix\n{model_name}")

    fig.tight_layout()

    fig.savefig(
        result_dir / "confusion_matrix.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    # --------------------------------------
    # 5.2. ROC Curve
    # --------------------------------------

    fpr, tpr, _ = roc_points(y_test, y_score)

    fig, ax = plt.subplots(figsize=(7, 6))

    ax.plot(
        fpr,
        tpr,
        linewidth=2,
        label=f"AUC = {metrics['roc_auc']:.4f}",
    )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="gray",
        label="Random classifier",
    )

    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC Curve\n{model_name}")

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)

    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        result_dir / "roc_curve.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    # --------------------------------------
    # 5.3. Learning Curve
    # --------------------------------------

    train_loss = history["validation_0"]["logloss"]
    val_loss = history["validation_1"]["logloss"]

    iterations = np.arange(1, len(train_loss) + 1)

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(
        iterations,
        train_loss,
        label="Training Log Loss",
    )

    ax.plot(
        iterations,
        val_loss,
        label="Validation Log Loss",
    )

    ax.axvline(
        training_info["best_iteration"] + 1,
        color="gray",
        linestyle="--",
        label="Best iteration",
    )

    ax.set_xlabel("Boosting Round")
    ax.set_ylabel("Log Loss")
    ax.set_title(f"Learning Curve\n{model_name}")

    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        result_dir / "learning_curve.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    # --------------------------------------
    # 5.4. Feature Importance
    # --------------------------------------

    best_booster = model.get_booster()[
        :training_info["best_iteration"] + 1
    ]

    fig, ax = plt.subplots(figsize=(9, 8))

    if best_booster.get_score(importance_type="gain"):
        plot_importance(
            best_booster,
            importance_type="gain",
            max_num_features=20,
            show_values=False,
            ax=ax,
        )

        ax.set_xlabel("Average Gain")
        ax.set_ylabel(f"{spec['name']} Feature Index")

    else:
        ax.text(
            0.5,
            0.5,
            "No feature splits available",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )

    ax.set_title(
        f"Top 20 Important Features\n{model_name}"
    )

    fig.tight_layout()

    fig.savefig(
        result_dir / "feature_importance.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print("\nVisualizations saved successfully:")

    for filename in (
        "confusion_matrix.png",
        "roc_curve.png",
        "learning_curve.png",
        "feature_importance.png",
    ):
        print(f"  - {result_dir / filename}")

# ==========================================
# 6. SAVE MODEL AND EXPERIMENT RESULTS
# ==========================================

def save_artifacts(
    model,
    datasets,
    history,
    training_info,
    metrics,
    predictions,
    model_dir,
    result_dir,
    feature_extractor="spam",
    n_jobs=None,
):
    """Save trained model and reproducible experiment artifacts."""

    spec = get_feature_spec(feature_extractor)
    model_name = get_model_name(feature_extractor)

    model_dir = Path(model_dir)
    result_dir = Path(result_dir)

    model_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)

    # --------------------------------------
    # 6.1. Save trained XGBoost model
    # --------------------------------------

    model_path = model_dir / f"{feature_extractor}_xgboost.json"

    model.save_model(str(model_path))

    # --------------------------------------
    # 6.2. Save model configuration
    # --------------------------------------

    config = {
        "model_name": model_name,
        "modality": "image",
        "classifier": "XGBClassifier",
        "feature_extractor": spec["name"],
        "feature_backend": "Sealwatch",
        "feature_dimension": spec["dimension"],
        "feature_dtype": "float32",
        **(
            {"spam_threshold_T": 3}
            if feature_extractor == "spam"
            else {
                "srm_qs": spec["parameters"]["qs"],
                "srm_directional": spec["parameters"]["directional"],
                "srm_num_submodels": spec["parameters"]["num_submodels"],
            }
        ),
        "label_mapping": LABEL_MAPPING,
        "classification_threshold": training_info["threshold"],
        "threshold_selection": (
            "maximum validation F1"
            if training_info.get("threshold_metric", "f1") == "f1"
            else "maximum validation balanced accuracy"
        ),
        "balance_mode": training_info.get("balance_mode", "baseline"),
        "scale_pos_weight": training_info.get("scale_pos_weight", 1.0),
        "train_class_counts": {
            "cover": int(np.sum(datasets["train"]["y"] == 0)),
            "stego": int(np.sum(datasets["train"]["y"] == 1)),
        },
        "best_iteration": training_info["best_iteration"],
        "random_state": RANDOM_STATE,
        "xgboost_parameters": {
            **get_xgb_params(n_jobs),
            "scale_pos_weight": training_info.get(
                "scale_pos_weight", 1.0
            ),
        },
        "library_versions": {
            "numpy": version("numpy"),
            "pandas": version("pandas"),
            "scikit_learn": version("scikit-learn"),
            "xgboost": version("xgboost"),
            "sealwatch": version("sealwatch"),
            "pillow": version("Pillow"),
        },
        "dataset_sizes": {
            split: int(len(datasets[split]["y"]))
            for split in ("train", "val", "test")
        },
        "references": {
            feature_extractor: (
                "10.1109/TIFS.2010.2045842"
                if feature_extractor == "spam"
                else "10.1109/TIFS.2012.2190402"
            ),
            "sealwatch": (
                "https://github.com/uibk-uncover/sealwatch"
            ),
            "xgboost": (
                "https://xgboost.readthedocs.io/"
            ),
        },
    }

    config_path = model_dir / f"{feature_extractor}_xgboost_config.json"

    with config_path.open("w", encoding="utf-8") as f:
        json.dump(
            config,
            f,
            indent=4,
            ensure_ascii=False,
            allow_nan=False,
        )

    # --------------------------------------
    # 6.3. Save evaluation metrics
    # --------------------------------------

    experiment_results = {
        "model_name": model_name,
        "training_time_sec": training_info[
            "training_time_sec"
        ],
        "best_iteration": training_info[
            "best_iteration"
        ],
        "best_validation_logloss": training_info[
            "best_score"
        ],
        "validation_metrics": training_info[
            "validation_metrics"
        ],
        "test_metrics": metrics,
        "balance_mode": training_info.get("balance_mode", "baseline"),
        "threshold_metric": training_info.get("threshold_metric", "f1"),
        "scale_pos_weight": training_info.get("scale_pos_weight", 1.0),
    }

    metrics_path = result_dir / "metrics.json"

    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(
            experiment_results,
            f,
            indent=4,
            ensure_ascii=False,
            allow_nan=False,
        )

    # --------------------------------------
    # 6.4. Save individual test predictions
    # --------------------------------------

    predictions_path = result_dir / "predictions.csv"

    predictions.to_csv(
        predictions_path,
        index=False,
    )

    # --------------------------------------
    # 6.5. Save training history
    # --------------------------------------

    train_loss = history["validation_0"]["logloss"]
    val_loss = history["validation_1"]["logloss"]

    history_df = pd.DataFrame({
        "iteration": np.arange(1, len(train_loss) + 1),
        "train_logloss": train_loss,
        "validation_logloss": val_loss,
    })

    history_path = result_dir / "training_history.csv"

    history_df.to_csv(
        history_path,
        index=False,
    )

    # --------------------------------------
    # 6.6. Save dataset split information
    # --------------------------------------

    split_metadata = pd.concat(
        [
            datasets[split]["metadata"]
            for split in ("train", "val", "test")
        ],
        ignore_index=True,
    )

    split_path = result_dir / "dataset_splits.csv"

    split_metadata.to_csv(
        split_path,
        index=False,
    )

    print("\n========== SAVED ARTIFACTS ==========")

    for path in (
        model_path,
        config_path,
        metrics_path,
        predictions_path,
        history_path,
        split_path,
    ):
        print(f"  - {path}")

    print("=====================================")

# ==========================================
# 7. MAIN TRAINING PIPELINE
# ==========================================

def main():
    parser = argparse.ArgumentParser(
        description=(
            "StegaDetect - Train SPAM / Full SRM + XGBoost "
            "for image steganalysis."
        )
    )

    parser.add_argument(
        "--feature-dir",
        type=Path,
        default=DEFAULT_FEATURE_DIR,
        help="Directory containing extracted image features.",
    )

    parser.add_argument(
        "--model-dir",
        type=Path,
        default=DEFAULT_MODEL_DIR,
        help="Directory for trained model and configuration.",
    )

    parser.add_argument(
        "--result-dir",
        type=Path,
        default=DEFAULT_RESULT_DIR,
        help="Directory for metrics and visualizations.",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting existing experiment artifacts.",
    )

    parser.add_argument(
        "--feature-extractor",
        choices=["spam", "srm"],
        default="spam",
    )

    parser.add_argument(
        "--n-jobs",
        type=int,
        default=None,
        help="Number of CPU threads for XGBoost",
    )

    parser.add_argument(
        "--balance-mode",
        choices=["baseline", "balanced", "weighted"],
        default="baseline",
    )

    parser.add_argument(
        "--threshold-metric",
        choices=["f1", "balanced_accuracy"],
        default="f1",
    )

    args = parser.parse_args()

    if args.n_jobs is not None and args.n_jobs < 1:
        parser.error("--n-jobs must be positive")

    spec = get_feature_spec(args.feature_extractor)
    model_name = get_model_name(args.feature_extractor)

    if args.feature_extractor == "srm":
        if args.feature_dir == DEFAULT_FEATURE_DIR:
            parser.error("Specify a separate SRM --feature-dir")

        if args.model_dir == DEFAULT_MODEL_DIR:
            parser.error("Specify a separate SRM --model-dir")

        if args.result_dir == DEFAULT_RESULT_DIR:
            parser.error("Specify a separate SRM --result-dir")

    # --------------------------------------
    # 7.1. Protect previous experiment results
    # --------------------------------------

    model_files = [
        f"{args.feature_extractor}_xgboost.json",
        f"{args.feature_extractor}_xgboost_config.json",
    ]

    result_files = [
        "metrics.json",
        "predictions.csv",
        "training_history.csv",
        "dataset_splits.csv",
        "confusion_matrix.png",
        "roc_curve.png",
        "learning_curve.png",
        "feature_importance.png",
    ]

    existing_files = [
        args.model_dir / filename
        for filename in model_files
        if (args.model_dir / filename).exists()
    ]

    existing_files.extend([
        args.result_dir / filename
        for filename in result_files
        if (args.result_dir / filename).exists()
    ])

    if existing_files and not args.overwrite:
        paths = "\n".join(
            str(path) for path in existing_files
        )

        raise FileExistsError(
            "Experiment artifacts already exist:\n"
            f"{paths}\n"
            "Use a new output directory or --overwrite."
        )

    # --------------------------------------
    # 7.2. Experiment information
    # --------------------------------------

    pipeline_start = time.perf_counter()

    print("=" * 60)
    print("STEGADETECT - IMAGE MACHINE LEARNING")
    print("=" * 60)

    print(f"Model: {model_name}")
    print(f"Feature dimension: {spec['dimension']}")
    print(f"CPU threads: {get_xgb_params(args.n_jobs)['n_jobs']}")
    print(f"Random seed: {RANDOM_STATE}")
    print(f"XGBoost version: {version('xgboost')}")
    print(f"Sealwatch version: {version('sealwatch')}")
    print(f"Feature directory: {args.feature_dir}")
    print(f"Model directory: {args.model_dir}")
    print(f"Result directory: {args.result_dir}")

    # --------------------------------------
    # 7.3. Load and validate data
    # --------------------------------------

    print("\n[1/6] Loading training data...")

    X, y, metadata = load_training_data(
        args.feature_dir,
        feature_extractor=args.feature_extractor,
    )

    print(f"Feature matrix: {X.shape}")
    print(f"Feature dtype: {X.dtype}")
    print(f"Total samples: {len(y)}")

    # --------------------------------------
    # 7.4. Prepare predefined splits
    # --------------------------------------

    print("\n[2/6] Preparing dataset splits...")

    datasets = prepare_splits(
        X,
        y,
        metadata,
    )

    # --------------------------------------
    # 7.5. Train model
    # --------------------------------------

    print("\n[3/6] Training model...")

    datasets = balance_training_data(
        datasets,
        balance_mode=args.balance_mode,
    )

    model, history, training_info = train_model(
        datasets,
        feature_extractor=args.feature_extractor,
        n_jobs=args.n_jobs,
        balance_mode=args.balance_mode,
        threshold_metric=args.threshold_metric,
    )

    # --------------------------------------
    # 7.6. Evaluate model
    # --------------------------------------

    print("\n[4/6] Evaluating model...")

    metrics, predictions = evaluate_model(
        model,
        datasets,
        training_info,
    )

    # --------------------------------------
    # 7.7. Save experiment artifacts
    # --------------------------------------

    print("\n[5/6] Saving experiment artifacts...")

    save_artifacts(
        model,
        datasets,
        history,
        training_info,
        metrics,
        predictions,
        args.model_dir,
        args.result_dir,
        feature_extractor=args.feature_extractor,
        n_jobs=args.n_jobs,
    )

    # --------------------------------------
    # 7.8. Generate visualizations
    # --------------------------------------

    print("\n[6/6] Generating visualizations...")

    save_visualizations(
        model,
        datasets,
        history,
        training_info,
        metrics,
        predictions,
        args.result_dir,
        feature_extractor=args.feature_extractor,
    )

    total_time = time.perf_counter() - pipeline_start

    print("\n" + "=" * 60)
    print("TRAINING PIPELINE COMPLETED SUCCESSFULLY")
    print("=" * 60)

    print(f"Model: {model_name}")
    print(f"Test Accuracy: {metrics['accuracy']:.6f}")
    print(f"Test Precision: {metrics['precision']:.6f}")
    print(f"Test Recall: {metrics['recall']:.6f}")
    print(f"Test F1: {metrics['f1']:.6f}")
    print(f"Test ROC-AUC: {metrics['roc_auc']:.6f}")
    print(f"Detection Error: {metrics['detection_error']:.6f}")
    print(f"Total pipeline time: {total_time:.4f} seconds")
    print("=" * 60)


if __name__ == "__main__":
    main()
