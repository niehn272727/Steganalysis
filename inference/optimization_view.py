"""Image ML optimization benchmark dashboard."""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

OPTIMIZATION_DIR = (
    ROOT / "results/image_ml_optimization/pilot/comparison"
)

OPTIMIZATION_FIGURES = [
    ("deployment_before_after.png", "So sánh cấu hình triển khai"),
    ("bias_comparison.png", "Đánh giá thiên lệch phân loại"),
    ("classification_comparison.png", "Chỉ số phân loại"),
    ("deployment_confusion_matrix.png", "Confusion Matrix triển khai"),
    ("training_time_comparison.png", "Thời gian huấn luyện"),
    ("validation_test_comparison.png", "Validation và Test"),
]

SELECTED = {
    "SPAM": "E5",
    "SRM": "E3",
}


def load_optimization():
    path = OPTIMIZATION_DIR / "experiment_summary.csv"

    if not path.is_file():
        return None

    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    for row in rows:
        for key in row:
            if key.startswith(("validation_", "test_")):
                row[key] = float(row[key])

        row["training_time_sec"] = float(
            row["training_time_sec"]
        )

        row["selected"] = (
            SELECTED.get(row["feature_extractor"])
            == row["experiment"]
        )

    groups = {}

    for feature, selected in SELECTED.items():
        experiments = [
            r for r in rows
            if r["feature_extractor"] == feature
        ]

        baseline = next(
            r for r in experiments
            if r["experiment"] == "E0"
        )

        optimized = next(
            r for r in experiments
            if r["experiment"] == selected
        )

        groups[feature] = {
            "rows": experiments,
            "baseline": baseline,
            "optimized": optimized,
            "improvement": (
                optimized["test_balanced_accuracy"]
                - baseline["test_balanced_accuracy"]
            ) * 100,
        }

    return {
        "version": "Image ML Optimization V3",
        "groups": groups,
        "figures": OPTIMIZATION_FIGURES,
    }
