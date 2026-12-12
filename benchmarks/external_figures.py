"""Generate figures for external Cover pilot benchmarks."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results/external_benchmark"
OUT = BASE / "figures"

NAMES = {
    "spam": "SPAM E0",
    "srm": "SRM E0",
    "cnn": "Yedroudj-Net",
    "spam_optimized": "SPAM E5",
    "srm_optimized": "SRM E3",
}


def save(fig, filename):
    path = OUT / filename
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", path)


def generate_figures():
    OUT.mkdir(parents=True, exist_ok=True)

    image = pd.read_csv(
        BASE / "image_cover/metrics.csv"
    ).set_index("model_id")

    audio = pd.read_csv(
        BASE / "audio_cover/metrics.csv"
    )

    internal_audio = pd.read_csv(
        ROOT / "results/system_benchmark/report"
        / "20261208T061153020437Z/audio_metrics.csv"
    )

    image = image.loc[list(NAMES)]
    names = list(NAMES.values())
    x = np.arange(len(names))

    # 1. Image Cover comparison
    fig, ax = plt.subplots(figsize=(10, 5))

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
    ax.set_xticks(x, names)
    ax.set_ylim(0, 115)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("External Image Cover Pilot - BOWS2 (n=50)")
    ax.legend()

    save(fig, "image_cover_comparison.png")

    # 2. Before and after optimization
    fig, ax = plt.subplots(figsize=(8, 5))

    before = [
        image.loc["spam", "fpr"] * 100,
        image.loc["srm", "fpr"] * 100,
    ]

    after = [
        image.loc["spam_optimized", "fpr"] * 100,
        image.loc["srm_optimized", "fpr"] * 100,
    ]

    x2 = np.arange(2)

    a = ax.bar(
        x2 - 0.18, before, 0.36,
        label="Baseline E0",
        color="#64748b",
    )

    b = ax.bar(
        x2 + 0.18, after, 0.36,
        label="Optimized",
        color="#2563eb",
    )

    ax.bar_label(a, fmt="%.0f%%", padding=3)
    ax.bar_label(b, fmt="%.0f%%", padding=3)
    ax.set_xticks(x2, ["SPAM E0 vs E5", "SRM E0 vs E3"])
    ax.set_ylim(0, 115)
    ax.set_ylabel("False Positive Rate (%)")
    ax.set_title("External Cover - Before and After Optimization")
    ax.legend()

    save(fig, "image_optimization_comparison.png")

    # 3. Inference time
    fig, ax = plt.subplots(figsize=(10, 5))

    a = ax.bar(
        x - 0.18,
        image["mean_inference_ms"],
        0.36,
        label="Mean",
        color="#2563eb",
    )

    b = ax.bar(
        x + 0.18,
        image["p95_inference_ms"],
        0.36,
        label="P95",
        color="#94a3b8",
    )

    ax.bar_label(a, fmt="%.1f", padding=3)
    ax.bar_label(b, fmt="%.1f", padding=3)
    ax.set_xticks(x, names)
    ax.set_ylabel("Milliseconds per image")
    ax.set_ylim(
        0, image["p95_inference_ms"].max() * 1.2
    )
    ax.set_title("External Image Inference Time")
    ax.legend()

    save(fig, "image_inference_time.png")

    # 4. Audio Cover comparison
    row = internal_audio[
        internal_audio["model_id"] == "audio"
    ].iloc[0]

    internal_fpr = row["fp"] / (row["tn"] + row["fp"])
    external_fpr = audio.iloc[0]["fpr"]

    fig, ax = plt.subplots(figsize=(8, 5))

    bars = ax.bar(
        ["Internal dev-clean\n(n=765 Cover)",
         "External test-clean\n(n=50 Cover)"],
        [internal_fpr * 100, external_fpr * 100],
        color=["#64748b", "#2563eb"],
        width=0.5,
    )

    ax.bar_label(bars, fmt="%.2f%%", padding=4)
    ax.set_ylim(0, 110)
    ax.set_ylabel("False Positive Rate (%)")
    ax.set_title("Audio XGBoost - Internal vs External Cover")

    save(fig, "audio_cover_comparison.png")

    print("EXTERNAL FIGURES: COMPLETED")


if __name__ == "__main__":
    generate_figures()
