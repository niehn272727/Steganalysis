
"""Generate StegaDetect system benchmark reports."""

import argparse
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.metrics import (
    confusion_matrix,
    roc_curve,
    roc_auc_score,
)

from evaluation.metrics import evaluate_binary


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results/system_benchmark"

RUNS = {
    "spam": "20261208T034321394503Z",
    "srm": "20261208T034334319347Z",
    "audio": "20261208T035340572930Z",
    "audio_extended": "20261208T035804373168Z",
}

NAMES = {
    "spam": "SPAM-686 + XGBoost",
    "srm": "SRM + XGBoost",
    "cnn": "Yedroudj-Net",
    "audio": "Audio Baseline",
    "audio_extended": "Audio Extended",
}

COLORS = {
    "spam": "#2563eb",
    "srm": "#16a34a",
    "cnn": "#9333ea",
    "audio": "#0891b2",
    "audio_extended": "#ea580c",
}


def load_run(model_id, run_id):
    folder = BASE / model_id / run_id

    metrics = pd.read_csv(folder / "metrics.csv")
    pred = pd.read_csv(folder / "predictions.csv")

    expected = 81 if model_id in (
        "spam", "srm", "cnn"
    ) else 3060

    assert len(metrics) == 1
    assert len(pred) == expected
    assert pred["sample_id"].is_unique
    assert pred["split"].eq("test").all()
    assert pred["model_id"].eq(model_id).all()
    assert pred["label"].isin([0, 1]).all()
    assert pred["predicted_label"].isin([0, 1]).all()
    assert np.isfinite(pred["score"]).all()
    assert pred["score"].between(0, 1).all()
    assert np.isfinite(pred["elapsed_ms"]).all()
    assert pred["elapsed_ms"].ge(0).all()

    threshold = float(metrics.iloc[0]["threshold"])

    assert np.allclose(
        pred["threshold"], threshold,
        atol=1e-6, rtol=0
    )

    predicted = (
        pred["score"] >= threshold
    ).astype(int)

    assert predicted.eq(pred["predicted_label"]).all()

    calculated = evaluate_binary(
        pred["label"].tolist(),
        pred["score"].tolist(),
        threshold=threshold,
    )

    for key in [
        "accuracy", "precision", "recall",
        "f1", "roc_auc", "tn", "fp", "fn", "tp"
    ]:
        assert np.isclose(
            calculated[key],
            metrics.iloc[0][key],
            atol=1e-6,
            rtol=0
        ), f"{model_id}: metric mismatch: {key}"

    metrics["run_id"] = run_id
    metrics["display_name"] = NAMES[model_id]

    print(f"{model_id}: {len(pred)} samples - PASS")

    return metrics, pred


def check_common_samples(predictions, models):
    reference = None

    columns = [
        "sample_id", "group_id", "cover_id",
        "label", "embed_method", "payload"
    ]

    for model in models:
        current = (
            predictions[model][columns]
            .sort_values("sample_id")
            .reset_index(drop=True)
        )

        if reference is None:
            reference = current
        else:
            pd.testing.assert_frame_equal(
                reference, current,
                check_dtype=False
            )

    print("Common test samples: PASS")


def save_figure(fig, path):
    fig.tight_layout()
    fig.savefig(
        path,
        dpi=200,
        bbox_inches="tight"
    )
    plt.close(fig)


def plot_metrics(metrics, modality, output):
    columns = [
        "accuracy", "precision", "recall",
        "f1", "roc_auc",
        "balanced_accuracy", "specificity"
    ]

    labels = [
        "Accuracy", "Precision", "Recall",
        "F1", "ROC-AUC", "Balanced Acc.",
        "Specificity"
    ]

    x = np.arange(len(columns))
    width = 0.8 / len(metrics)

    fig, ax = plt.subplots(figsize=(12, 6))

    for i, (_, row) in enumerate(metrics.iterrows()):
        offset = (i - (len(metrics)-1)/2) * width

        ax.bar(
            x + offset,
            row[columns].astype(float).values,
            width,
            label=row["display_name"],
            color=COLORS[row["model_id"]]
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Metric value")
    ax.set_title(f"{modality.title()} classification metrics")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    save_figure(
        fig,
        output / f"{modality}_metrics.png"
    )


def plot_confusion(predictions, models, modality, output):
    fig, axes = plt.subplots(
        1, len(models),
        figsize=(5 * len(models), 4.5),
        squeeze=False
    )

    vmax = max(
        confusion_matrix(
            predictions[m]["label"],
            predictions[m]["predicted_label"],
            labels=[0, 1]
        ).max()
        for m in models
    )

    for ax, model in zip(axes[0], models):
        df = predictions[model]

        cm = confusion_matrix(
            df["label"],
            df["predicted_label"],
            labels=[0, 1]
        )

        ax.imshow(
            cm, cmap="Blues",
            vmin=0, vmax=vmax
        )

        for i in range(2):
            for j in range(2):
                ax.text(
                    j, i, str(cm[i, j]),
                    ha="center", va="center",
                    fontsize=16,
                    color=(
                        "white"
                        if cm[i, j] > vmax / 2
                        else "black"
                    )
                )

        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Cover", "Stego"])
        ax.set_yticklabels(["Cover", "Stego"])
        ax.set_xlabel("Predicted label")
        ax.set_ylabel("True label")
        ax.set_title(NAMES[model])

    save_figure(
        fig,
        output / f"{modality}_confusion_matrix.png"
    )


def plot_roc(predictions, models, modality, output):
    fig, ax = plt.subplots(figsize=(7, 6))

    for model in models:
        df = predictions[model]

        fpr, tpr, _ = roc_curve(
            df["label"], df["score"]
        )

        auc = roc_auc_score(
            df["label"], df["score"]
        )

        ax.plot(
            fpr, tpr,
            linewidth=2,
            color=COLORS[model],
            label=f"{NAMES[model]} (AUC={auc:.4f})"
        )

    ax.plot(
        [0, 1], [0, 1],
        "--", color="gray",
        label="Random classifier"
    )

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"{modality.title()} ROC curves")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.2)

    save_figure(
        fig,
        output / f"{modality}_roc.png"
    )


def plot_latency(metrics, modality, output):
    columns = [
        "mean_inference_ms",
        "median_inference_ms",
        "p95_inference_ms"
    ]

    x = np.arange(len(metrics))
    width = 0.25

    fig, ax = plt.subplots(figsize=(9, 5))

    for i, (column, name) in enumerate(
        zip(columns, ["Mean", "Median", "P95"])
    ):
        ax.bar(
            x + (i - 1) * width,
            metrics[column],
            width,
            label=name
        )

    ax.set_xticks(x)
    ax.set_xticklabels(
        metrics["display_name"],
        rotation=15
    )
    ax.set_ylabel("Time (ms/sample)")
    ax.set_title(f"{modality.title()} inference latency")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    save_figure(
        fig,
        output / f"{modality}_latency.png"
    )


def embedding_summary(predictions, models):
    rows = []

    for model in models:
        df = predictions[model]

        for method, group in df.groupby("embed_method"):
            assert group["label"].nunique() == 1

            correct = int(
                group["label"]
                .eq(group["predicted_label"])
                .sum()
            )

            label = int(group["label"].iloc[0])

            rows.append({
                "model_id": model,
                "model_name": NAMES[model],
                "embed_method": method,
                "label": label,
                "samples": len(group),
                "correct": correct,
                "rate": correct / len(group),
                "metric": (
                    "specificity"
                    if label == 0 else "recall"
                ),
            })

    return pd.DataFrame(rows)


def payload_summary(predictions, models):
    rows = []

    for model in models:
        df = predictions[model]
        cover = df[df["label"] == 0]

        for payload, stego in (
            df[df["label"] == 1].groupby("payload")
        ):
            paired_cover = cover[
                cover["cover_id"].isin(stego["cover_id"])
            ]

            assert paired_cover["cover_id"].is_unique
            assert stego["cover_id"].is_unique
            assert len(paired_cover) == len(stego)
            assert set(paired_cover["cover_id"]) == set(
                stego["cover_id"]
            )

            subset = pd.concat(
                [paired_cover, stego],
                ignore_index=True
            )

            threshold = float(df["threshold"].iloc[0])

            result = evaluate_binary(
                subset["label"].tolist(),
                subset["score"].tolist(),
                threshold=threshold
            )

            result.update({
                "model_id": model,
                "model_name": NAMES[model],
                "payload": payload,
                "cover_samples": len(paired_cover),
                "stego_samples": len(stego),
                "samples": len(subset),
            })

            rows.append(result)

    return pd.DataFrame(rows)


def plot_embedding(summary, output):
    pivot = summary.pivot(
        index="embed_method",
        columns="model_name",
        values="rate"
    )

    ax = pivot.plot.bar(figsize=(9, 5))
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Specificity / Recall")
    ax.set_xlabel("Embedding method")
    ax.set_title("Image detection by embedding method")
    ax.tick_params(axis="x", rotation=0)
    ax.grid(axis="y", alpha=0.2)

    save_figure(
        ax.figure,
        output / "image_embedding.png"
    )


def plot_payload(summary, output):
    fig, ax = plt.subplots(figsize=(8, 5))

    for model, df in summary.groupby("model_id"):
        df = df.sort_values("payload")

        ax.plot(
            df["payload"],
            df["roc_auc"],
            marker="o",
            linewidth=2,
            color=COLORS[model],
            label=NAMES[model]
        )

    ax.axhline(
        0.5, linestyle="--",
        color="gray"
    )
    ax.set_xticks([0.1, 0.2, 0.4])
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Payload (bit/sample)")
    ax.set_ylabel("ROC-AUC")
    ax.set_title("Audio detection by payload")
    ax.legend()
    ax.grid(alpha=0.2)

    save_figure(
        fig,
        output / "audio_payload.png"
    )


def write_report(metrics, runs, output):
    lines = [
        "# StegaDetect System Benchmark",
        "",
        "Generated: " + datetime.now(
            timezone.utc
        ).isoformat(),
        "",
        "## Selected benchmark runs",
        "",
    ]

    for model, run in runs.items():
        lines.append(f"- {model}: {run}")

    lines += [
        "",
        "## Evaluation protocol",
        "",
        "- Cover = 0; Stego = 1.",
        "- Thresholds are fixed from validation.",
        "- Image models use the same 81 test images.",
        "- Audio models use the same 3060 test samples.",
        "- Image and audio are evaluated separately.",
        "- Model training-set sizes may differ.",
        "- Inference timing includes input validation.",
        "",
    ]

    for modality in ["image", "audio"]:
        lines += [
            f"## {modality.title()} results",
            "",
            "| Model | Samples | Accuracy | F1 | AUC | Balanced Acc. | Mean ms |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]

        for _, row in metrics[
            metrics["modality"] == modality
        ].iterrows():
            lines.append(
                f"| {row['display_name']} "
                f"| {int(row['samples'])} "
                f"| {row['accuracy']:.4f} "
                f"| {row['f1']:.4f} "
                f"| {row['roc_auc']:.4f} "
                f"| {row['balanced_accuracy']:.4f} "
                f"| {row['mean_inference_ms']:.4f} |"
            )

        lines.append("")

    lines += [
        "## Limitations",
        "",
        "- Image test subset: 27 Cover and 54 Stego.",
        "- Audio test set: 765 Cover and 2295 Stego.",
        "- Always predicting Stego gives 66.67% image accuracy",
        "  and 75% audio accuracy.",
        "- Accuracy alone is insufficient.",
        "- Latency may vary with system load.",
        "- Results do not establish real-world generalization.",
        "- Audio payload subsets reuse matched Cover samples.",
        "- Payload subsets are not independent test sets.",
        "",
    ]

    if "cnn" not in runs:
        lines += [
            "## Pending work",
            "",
            "- CNN checkpoint integration and benchmark.",
            "- This report is preliminary.",
            "",
        ]

    (output / "benchmark_report.md").write_text(
        "\n".join(lines),
        encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--cnn-run",
        default=None,
        help="Explicit CNN benchmark run ID"
    )

    args = parser.parse_args()

    runs = RUNS.copy()

    if args.cnn_run:
        runs["cnn"] = args.cnn_run

    metrics_list = []
    predictions = {}

    for model, run in runs.items():
        metrics, pred = load_run(model, run)
        metrics_list.append(metrics)
        predictions[model] = pred

    all_metrics = pd.concat(
        metrics_list,
        ignore_index=True
    )

    image_models = [
        m for m in ["spam", "srm", "cnn"]
        if m in runs
    ]

    audio_models = [
        "audio", "audio_extended"
    ]

    check_common_samples(predictions, image_models)
    check_common_samples(predictions, audio_models)

    run_id = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S%fZ"
    )

    output = BASE / "report" / run_id
    figures = output / "figures"

    figures.mkdir(parents=True, exist_ok=False)

    all_metrics.to_csv(
        output / "all_metrics.csv",
        index=False
    )

    for modality, models in [
        ("image", image_models),
        ("audio", audio_models)
    ]:
        metrics = all_metrics[
            all_metrics["modality"] == modality
        ].copy()

        metrics.to_csv(
            output / f"{modality}_metrics.csv",
            index=False
        )

        plot_metrics(metrics, modality, figures)

        plot_confusion(
            predictions, models,
            modality, figures
        )

        plot_roc(
            predictions, models,
            modality, figures
        )

        plot_latency(
            metrics, modality, figures
        )

    embedding = embedding_summary(
        predictions, image_models
    )

    embedding.to_csv(
        output / "embedding_summary.csv",
        index=False
    )

    payload = payload_summary(
        predictions, audio_models
    )

    payload.to_csv(
        output / "payload_summary.csv",
        index=False
    )

    plot_embedding(embedding, figures)
    plot_payload(payload, figures)

    write_report(all_metrics, runs, output)

    print("\n=== REPORT GENERATED ===")
    print(all_metrics[[
        "display_name",
        "samples",
        "accuracy",
        "f1",
        "roc_auc",
        "balanced_accuracy",
        "mean_inference_ms"
    ]].to_string(index=False))

    print("\nOutput:", output)
    print("REPORT COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()
