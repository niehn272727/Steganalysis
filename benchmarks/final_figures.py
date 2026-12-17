"""Generate final benchmark figures for the research report."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results/final_integration/benchmark"
OUTPUT = BASE / "figures"

NAMES = {
    "spam": "SPAM Baseline",
    "srm": "SRM Baseline",
    "cnn": "CNN Baseline",
    "spam_optimized": "SPAM Pilot E5",
    "srm_optimized": "SRM Pilot E3",
    "spam_full": "SPAM Full E3",
    "srm_full": "SRM Full E3",
    "cnn_full": "CNN Full E1*",
    "cnn_baseline_tv5": "CNN Baseline TV5",
    "audio": "Audio Baseline",
    "audio_extended": "Audio Extended",
    "audio_optimized": "Audio E4",
}

COLORS = [
    "#4477AA",
    "#228833",
    "#CC6677",
    "#AA3377",
    "#EEAA33",
    "#66CCEE",
]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def read_csv(name):
    with (BASE / name).open(
        encoding="utf-8-sig", newline=""
    ) as f:
        return list(csv.DictReader(f))


def save(fig, filename):
    path = OUTPUT / filename

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)
    print("SAVED:", filename)


def name(row):
    return NAMES.get(
        row["model_id"], row["model_id"]
    )


def research_note(fig, rows):
    cnn = next(
        (r for r in rows if r["model_id"] == "cnn_full"),
        None,
    )

    if cnn is None:
        return

    status = cnn.get("status")

    if status == "deployment_with_warning":
        note = (
            "* CNN Full E1: original GPU metrics; "
            "CPU deployment PASS_WITH_WARNING (4499/4500 labels)."
        )
    elif status == "research_only":
        note = (
            "* CNN Full E1: research result; "
            "integrated inference pending."
        )
    else:
        note = "* CNN Full E1: original GPU metrics."

    fig.text(
        0.5, 0.01,
        note,
        ha="center",
        fontsize=9,
    )


def metric_comparison(rows, title, filename):
    metrics = [
        ("accuracy", "Accuracy"),
        ("precision", "Precision"),
        ("recall", "Recall"),
        ("f1", "F1"),
        ("roc_auc", "ROC-AUC"),
        ("balanced_accuracy", "BA"),
    ]

    x = np.arange(len(metrics))
    width = 0.8 / len(rows)

    fig, ax = plt.subplots(figsize=(12, 6))

    for i, row in enumerate(rows):
        values = [
            float(row[key]) * 100
            for key, _ in metrics
        ]

        offset = (
            i - (len(rows) - 1) / 2
        ) * width

        bars = ax.bar(
            x + offset,
            values,
            width,
            label=name(row),
            color=COLORS[i % len(COLORS)],
            edgecolor="#333333",
            linewidth=0.3,
        )

        if row.get("status") in (
            "research_only", "deployment_with_warning"
        ):
            for bar in bars:
                bar.set_hatch("//")

    ax.set_xticks(x)
    ax.set_xticklabels(
        [label for _, label in metrics]
    )

    ax.set_ylim(0, 110)
    ax.set_ylabel("Metric (%)")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12),
        ncol=3,
        frameon=False,
    )

    research_note(fig, rows)
    fig.tight_layout(rect=(0, 0.05, 1, 1))

    save(fig, filename)


def single_metric(
    rows, key, title, filename, color,
    note=None
):
    fig, ax = plt.subplots(figsize=(10, 5))

    values = [
        float(r[key]) * 100 for r in rows
    ]

    bars = ax.barh(
        [name(r) for r in rows],
        values,
        color=color,
        edgecolor="#333333",
        linewidth=0.5,
    )

    for bar, row in zip(bars, rows):
        if row.get("status") in (
            "research_only", "deployment_with_warning"
        ):
            bar.set_hatch("//")

    ax.bar_label(
        bars,
        labels=[f"{v:.2f}%" for v in values],
        padding=4,
    )

    ax.set_xlim(0, 112)
    ax.set_xlabel("Percentage (%)")
    ax.set_title(title)
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)

    if note is None:
        research_note(fig, rows)
    else:
        fig.text(
            0.5, 0.01,
            note,
            ha="center",
            fontsize=9,
        )

    fig.tight_layout(rect=(0, 0.05, 1, 1))

    save(fig, filename)


def confusion_matrices(rows, title, filename):
    cols = 2
    nrows = (len(rows) + cols - 1) // cols

    fig, axes = plt.subplots(
        nrows, cols,
        figsize=(10, nrows * 4.2),
        squeeze=False,
    )

    vmax = max(
        int(r[k])
        for r in rows
        for k in ("tn", "fp", "fn", "tp")
    )

    for ax, row in zip(axes.flat, rows):
        matrix = np.array([
            [int(row["tn"]), int(row["fp"])],
            [int(row["fn"]), int(row["tp"])],
        ])

        ax.imshow(
            matrix,
            cmap="Blues",
            vmin=0,
            vmax=vmax,
        )

        for i in range(2):
            for j in range(2):
                value = matrix[i, j]

                ax.text(
                    j, i, f"{value:,}",
                    ha="center",
                    va="center",
                    fontsize=14,
                    color=(
                        "white"
                        if value > vmax * 0.55
                        else "black"
                    ),
                )

        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])

        ax.set_xticklabels(["Cover", "Stego"])
        ax.set_yticklabels(["Cover", "Stego"])

        ax.set_xlabel("Predicted label")
        ax.set_ylabel("True label")
        ax.set_title(name(row))

    for ax in list(axes.flat)[len(rows):]:
        ax.axis("off")

    fig.suptitle(title, fontsize=15)
    research_note(fig, rows)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))

    save(fig, filename)


def latency_figure():
    rows = [
        r for r in read_csv("latency_comparison.csv")
        if r["measurement_scope"]
        == "stage3_inference_verification"
        and r["status"] == "MEASURED"
    ]

    if not rows:
        raise ValueError("No Stage 3 timing records")

    x = np.arange(len(rows))

    mean = [
        float(r["mean_inference_ms"])
        for r in rows
    ]

    p95 = [
        float(r["p95_inference_ms"])
        for r in rows
    ]

    fig, ax = plt.subplots(figsize=(10, 5.5))

    b1 = ax.bar(
        x - 0.18, mean, 0.36,
        label="Mean",
        color="#4477AA",
    )

    b2 = ax.bar(
        x + 0.18, p95, 0.36,
        label="P95",
        color="#EEAA33",
    )

    ax.bar_label(b1, fmt="%.2f", padding=3)
    ax.bar_label(b2, fmt="%.2f", padding=3)

    ax.set_xticks(x)
    ax.set_xticklabels([name(r) for r in rows])

    ax.set_ylim(0, max(mean + p95) * 1.2)
    ax.set_ylabel("Milliseconds per sample")
    ax.set_title("Stage 3 Inference Verification Latency")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)

    fig.text(
        0.5, 0.01,
        "Historical verification runs; "
        "not a controlled simultaneous speed test.\n"
        "* CNN Full E1: CPU inference; "
        "deployment PASS_WITH_WARNING.",
        ha="center",
        fontsize=9,
    )

    fig.tight_layout(rect=(0, 0.09, 1, 1))

    save(fig, "08_stage3_inference_latency.png")


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    pilot = read_csv("image_pilot_comparison.csv")
    image = read_csv("image_full_comparison.csv")
    audio = read_csv("audio_full_comparison.csv")
    external = read_csv("external_cover_metrics.csv")

    metric_comparison(
        pilot,
        "Image Pilot Comparison - 81 Test Samples",
        "01_image_pilot_metrics.png",
    )

    metric_comparison(
        image,
        "Image Full Comparison - 4,500 Test Samples",
        "02_image_full_metrics.png",
    )

    metric_comparison(
        audio,
        "Audio Full Comparison - 3,060 Test Samples",
        "03_audio_full_metrics.png",
    )

    single_metric(
        image,
        "balanced_accuracy",
        "Image Full - Balanced Accuracy",
        "04_image_full_balanced_accuracy.png",
        "#4477AA",
    )

    single_metric(
        image,
        "fpr",
        "Image Full - False Positive Rate",
        "05_image_full_fpr.png",
        "#CC6677",
    )

    confusion_matrices(
        image,
        "Image Full - Confusion Matrices",
        "06_image_full_confusion.png",
    )

    confusion_matrices(
        audio,
        "Audio Full - Confusion Matrices",
        "07_audio_full_confusion.png",
    )

    latency_figure()

    single_metric(
        external,
        "fpr",
        "External Cover FPR - 50 Samples per Configuration",
        "09_external_cover_fpr.png",
        "#CC6677",
        note=(
            "* CNN Full E1: CPU inference; "
            "deployment PASS_WITH_WARNING."
        ),
    )

    print("\nFINAL FIGURES GENERATED: 9")


if __name__ == "__main__":
    main()
