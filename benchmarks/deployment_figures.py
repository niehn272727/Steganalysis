"""Generate figures for deployed Image ML configurations."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from inference.optimization_view import (
    OPTIMIZATION_DIR,
    load_optimization,
)


def generate_figures():
    data = load_optimization()

    if data is None:
        raise FileNotFoundError("Missing optimization summary")

    groups = data["groups"]

    # Figure 1: Before and after deployment
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    metrics = [
        "test_specificity",
        "test_recall",
        "test_balanced_accuracy",
    ]

    labels = [
        "Cover Recall",
        "Stego Recall",
        "Balanced Accuracy",
    ]

    x = np.arange(len(metrics))
    width = 0.35

    for ax, (feature, group) in zip(axes, groups.items()):
        baseline = group["baseline"]
        optimized = group["optimized"]

        for row, offset, color in [
            (baseline, -width / 2, "#94a3b8"),
            (optimized, width / 2, "#2563eb"),
        ]:
            bars = ax.bar(
                x + offset,
                [row[m] for m in metrics],
                width,
                label=row["experiment"],
                color=color,
            )

            ax.bar_label(bars, fmt="%.3f", padding=3)

        ax.set_title(
            f"{feature}: E0 vs {optimized['experiment']}"
        )
        ax.set_xticks(x, labels)
        ax.set_ylim(0, 1.15)
        ax.legend()
        ax.grid(axis="y", alpha=0.2)

    fig.suptitle("System V3 - Deployed Model Comparison")
    fig.tight_layout()

    fig.savefig(
        OPTIMIZATION_DIR / "deployment_before_after.png",
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(fig)

    # Figure 2: Confusion matrices
    fig, axes = plt.subplots(2, 2, figsize=(10, 9))

    for i, (feature, group) in enumerate(groups.items()):
        for j, key in enumerate(["baseline", "optimized"]):
            row = group[key]

            matrix = np.array([
                [row["test_tn"], row["test_fp"]],
                [row["test_fn"], row["test_tp"]],
            ], dtype=int)

            ax = axes[i, j]

            ax.imshow(
                matrix,
                cmap="Blues",
                vmin=0,
                vmax=54,
            )

            for r in range(2):
                for c in range(2):
                    value = matrix[r, c]

                    ax.text(
                        c, r, str(value),
                        ha="center",
                        va="center",
                        fontsize=15,
                        color="white" if value > 27 else "black",
                    )

            ax.set_title(
                f"{feature} - {row['experiment']}"
            )

            ax.set_xticks([0, 1], ["Cover", "Stego"])
            ax.set_yticks([0, 1], ["Cover", "Stego"])
            ax.set_xlabel("Predicted label")
            ax.set_ylabel("True label")

    fig.suptitle("System V3 - Deployed Confusion Matrices")
    fig.tight_layout()

    fig.savefig(
        OPTIMIZATION_DIR / "deployment_confusion_matrix.png",
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(fig)

    for feature, group in groups.items():
        row = group["optimized"]

        print(
            feature,
            row["experiment"],
            "BA:", round(row["test_balanced_accuracy"], 6),
        )

    print("DEPLOYMENT FIGURES GENERATED")


if __name__ == "__main__":
    generate_figures()
