"""Generate final external Cover benchmark figures."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results/final_integration/external"
OUT = BASE / "figures"


def save(fig, filename):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    path = OUT / filename
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", path)


def generate_figures():
    image = pd.read_csv(BASE / "image_metrics.csv")
    audio = pd.read_csv(BASE / "audio_metrics.csv")
    comparison = pd.read_csv(BASE / "comparison.csv")
    all_metrics = pd.read_csv(BASE / "all_metrics.csv")

    # 1. External Image Cover comparison
    fig, ax = plt.subplots(figsize=(12, 6))

    x = np.arange(len(image))

    a = ax.bar(
        x - 0.18,
        image["specificity"] * 100,
        0.36,
        label="Specificity",
        color="#16a34a",
    )

    b = ax.bar(
        x + 0.18,
        image["fpr"] * 100,
        0.36,
        label="False Positive Rate",
        color="#dc2626",
    )

    ax.bar_label(a, fmt="%.0f%%", padding=3)
    ax.bar_label(b, fmt="%.0f%%", padding=3)

    ax.set_xticks(
        x, image["display_name"],
        rotation=20, ha="right"
    )

    ax.set_ylim(0, 115)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("External Image Cover - BOWS2 (n=50)")
    ax.legend()

    save(fig, "image_cover_comparison.png")

    # 2. Image Cover prediction counts
    fig, ax = plt.subplots(figsize=(12, 6))

    a = ax.bar(
        x, image["tn"],
        label="True Negative",
        color="#16a34a",
    )

    b = ax.bar(
        x, image["fp"],
        bottom=image["tn"],
        label="False Positive",
        color="#dc2626",
    )

    ax.bar_label(
        a,
        labels=[str(v) if v else "" for v in image["tn"]],
        label_type="center",
        color="white",
    )

    ax.bar_label(
        b,
        labels=[str(v) if v else "" for v in image["fp"]],
        label_type="center",
        color="white",
    )

    ax.set_xticks(
        x, image["display_name"],
        rotation=20, ha="right"
    )

    ax.set_ylim(0, 58)
    ax.set_ylabel("Number of Cover samples")
    ax.set_title("External Image - Correct and False Alarms")
    ax.legend()

    save(fig, "image_cover_confusion.png")

    # 3. FPR reduction against baseline
    names = all_metrics.set_index(
        "model_id"
    )["display_name"].to_dict()

    comparison["name"] = comparison["model_id"].map(names)

    fig, ax = plt.subplots(figsize=(10, 5))

    values = comparison["fpr_reduction_pp"]

    bars = ax.barh(
        comparison["name"],
        values,
        color=[
            "#2563eb" if v >= 0 else "#dc2626"
            for v in values
        ],
    )

    ax.bar_label(bars, fmt="%.1f pp", padding=4)
    ax.axvline(0, color="#64748b")
    ax.set_xlim(
        min(0, values.min()) - 10,
        max(0, values.max()) + 15,
    )

    ax.set_xlabel("FPR reduction (percentage points)")
    ax.set_title("External Cover - Reduction vs Baseline")
    ax.invert_yaxis()

    save(fig, "fpr_reduction.png")

    # 4. Audio Cover comparison
    fig, ax = plt.subplots(figsize=(8, 5))

    x_audio = np.arange(len(audio))

    a = ax.bar(
        x_audio - 0.18,
        audio["specificity"] * 100,
        0.36,
        label="Specificity",
        color="#16a34a",
    )

    b = ax.bar(
        x_audio + 0.18,
        audio["fpr"] * 100,
        0.36,
        label="False Positive Rate",
        color="#dc2626",
    )

    ax.bar_label(a, fmt="%.0f%%", padding=3)
    ax.bar_label(b, fmt="%.0f%%", padding=3)
    ax.set_xticks(x_audio, audio["display_name"])
    ax.set_ylim(0, 115)
    ax.set_ylabel("Percentage (%)")
    ax.set_title(
        "External Audio Cover - LibriSpeech test-clean (n=50)"
    )
    ax.legend()

    save(fig, "audio_cover_comparison.png")

    # 5. Final models inference latency
    final = all_metrics[
        all_metrics["stage"] == "final"
    ].copy()

    fig, ax = plt.subplots(figsize=(10, 5))

    x_final = np.arange(len(final))

    a = ax.bar(
        x_final - 0.18,
        final["mean_inference_ms"],
        0.36,
        label="Mean",
        color="#2563eb",
    )

    b = ax.bar(
        x_final + 0.18,
        final["p95_inference_ms"],
        0.36,
        label="P95",
        color="#94a3b8",
    )

    ax.bar_label(a, fmt="%.2f", padding=3)
    ax.bar_label(b, fmt="%.2f", padding=3)

    ax.set_xticks(
        x_final,
        final["display_name"],
        rotation=15,
        ha="right",
    )

    ax.set_ylim(
        0, final["p95_inference_ms"].max() * 1.25
    )

    ax.set_ylabel("Milliseconds per sample")
    ax.set_title("Final Models - External Inference Time")
    ax.legend()

    save(fig, "final_inference_time.png")

    print("\nFINAL EXTERNAL FIGURES: PASS")


if __name__ == "__main__":
    generate_figures()
