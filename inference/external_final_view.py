"""Final external Cover benchmark dashboard."""

import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

EXTERNAL_FINAL_DIR = (
    ROOT / "results/final_integration/external"
)

EXTERNAL_FINAL_FIGURE_DIR = (
    EXTERNAL_FINAL_DIR / "figures"
)

EXTERNAL_FINAL_FIGURES = [
    (
        "image_cover_comparison.png",
        "So sanh External Image Cover"
    ),
    (
        "image_cover_confusion.png",
        "External Image - TN va FP"
    ),
    (
        "audio_cover_comparison.png",
        "So sanh External Audio Cover"
    ),
    (
        "fpr_reduction.png",
        "Muc giam False Positive Rate"
    ),
    (
        "final_inference_time.png",
        "Thoi gian inference Stage 3"
    ),
]

STAGE_NAMES = {
    "spam": "Baseline",
    "srm": "Baseline",
    "cnn": "Baseline",
    "audio": "Baseline",
    "spam_optimized": "Pilot",
    "srm_optimized": "Pilot",
    "spam_full": "Stage 3",
    "srm_full": "Stage 3",
    "cnn_full": "Stage 3",
    "audio_optimized": "Stage 3",
}


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def read_metrics(path):
    rows = read_csv(path)

    for row in rows:

        for key in ("samples", "tn", "fp"):
            row[key] = int(row[key])

        for key in ("threshold", "specificity", "fpr"):
            row[key] = float(row[key])

        for key in (
            "mean_inference_ms",
            "median_inference_ms",
            "p95_inference_ms",
            "total_time_sec",
        ):
            value = row.get(key)
            row[key] = float(value) if value else None

            if row[key] is not None:
                if not math.isfinite(row[key]) or row[key] < 0:
                    raise ValueError(f"Invalid timing: {key}")

        if row["evaluation_scope"] != "cover_only":
            raise ValueError("Unexpected evaluation scope")

        n = row["samples"]

        if n <= 0 or min(row["tn"], row["fp"]) < 0:
            raise ValueError("Invalid sample counts")

        if row["tn"] + row["fp"] != n:
            raise ValueError("Invalid Cover confusion counts")

        if not 0 <= row["threshold"] <= 1:
            raise ValueError("Invalid threshold")

        for key, expected in (
            ("specificity", row["tn"] / n),
            ("fpr", row["fp"] / n),
        ):
            if not math.isclose(
                row[key], expected,
                abs_tol=1e-8, rel_tol=0
            ):
                raise ValueError(f"Metric mismatch: {key}")

        row["stage_name"] = STAGE_NAMES[row["model_id"]]

    return rows


def load_external_final():
    base = EXTERNAL_FINAL_DIR

    with (base / "summary.json").open(
        encoding="utf-8"
    ) as f:
        summary = json.load(f)

    rows = read_metrics(base / "all_metrics.csv")

    by_id = {
        row["model_id"]: row
        for row in rows
    }

    if len(by_id) != len(rows):
        raise ValueError("Duplicate model IDs")

    image = [
        row for row in rows
        if row["modality"] == "image"
    ]

    audio = [
        row for row in rows
        if row["modality"] == "audio"
    ]

    if len(image) + len(audio) != len(rows):
        raise ValueError("Invalid modality")

    if summary["evaluation_scope"] != "cover_only":
        raise ValueError("Invalid summary scope")

    if summary["external_stego_available"]:
        raise ValueError("Expected Cover-only evaluation")

    if summary["models_evaluated"] != len(rows):
        raise ValueError("Model count mismatch")

    if summary["total_predictions"] != sum(
        row["samples"] for row in rows
    ):
        raise ValueError("Prediction count mismatch")

    for modality, group in (
        ("image", image),
        ("audio", audio),
    ):
        expected = summary[f"{modality}_cover_samples"]

        if any(row["samples"] != expected for row in group):
            raise ValueError("Sample count mismatch")

    if summary["unique_samples"] != (
        summary["image_cover_samples"]
        + summary["audio_cover_samples"]
    ):
        raise ValueError("Unique sample count mismatch")

    if set(summary["pending_models"]) & set(by_id):
        raise ValueError("Pending model already evaluated")

    comparison = read_csv(base / "comparison.csv")

    for row in comparison:
        baseline = by_id[row["baseline"]]
        model = by_id[row["model_id"]]

        if baseline["modality"] != model["modality"]:
            raise ValueError("Comparison modality mismatch")

        row["name"] = model["display_name"]

        for key in (
            "baseline_fpr",
            "new_fpr",
            "fpr_reduction_pp",
        ):
            row[key] = float(row[key])

        row["false_positives_reduced"] = int(
            row["false_positives_reduced"]
        )

        expected_reduction = (
            baseline["fpr"] - model["fpr"]
        ) * 100

        for key, expected in (
            ("baseline_fpr", baseline["fpr"]),
            ("new_fpr", model["fpr"]),
            ("fpr_reduction_pp", expected_reduction),
        ):
            if not math.isclose(
                row[key], expected,
                abs_tol=1e-8, rel_tol=0
            ):
                raise ValueError("FPR comparison mismatch")

        if row["false_positives_reduced"] != (
            baseline["fp"] - model["fp"]
        ):
            raise ValueError("FP reduction mismatch")

    figures = [
        {
            "filename": filename,
            "title": title,
            "available": (
                EXTERNAL_FINAL_FIGURE_DIR / filename
            ).is_file(),
        }
        for filename, title in EXTERNAL_FINAL_FIGURES
    ]

    return {
        "summary": summary,
        "models": rows,
        "image": image,
        "audio": audio,
        "comparison": comparison,
        "figures": figures,
    }
