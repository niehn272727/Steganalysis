"""Load verified benchmark results for the web dashboard."""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

REPORT_ID = "20261208T061153020437Z"

REPORT_DIR = (
    ROOT / "results" / "system_benchmark"
    / "report" / REPORT_ID
)

FIGURES = {
    "image": [
        ("image_metrics.png", "Chỉ số đánh giá"),
        ("image_roc.png", "ROC Curve"),
        ("image_confusion_matrix.png", "Confusion Matrix"),
        ("image_latency.png", "Thời gian xử lý"),
        ("image_embedding.png", "Đánh giá theo thuật toán nhúng"),
    ],
    "audio": [
        ("audio_metrics.png", "Chỉ số đánh giá"),
        ("audio_roc.png", "ROC Curve"),
        ("audio_confusion_matrix.png", "Confusion Matrix"),
        ("audio_latency.png", "Thời gian xử lý"),
        ("audio_payload.png", "Đánh giá theo payload"),
    ],
}


def load_benchmark():
    path = REPORT_DIR / "all_metrics.csv"

    if not path.is_file():
        return None

    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    numeric_fields = [
        "accuracy", "precision", "recall",
        "f1", "roc_auc", "balanced_accuracy",
        "specificity", "threshold",
        "mean_inference_ms", "p95_inference_ms",
    ]

    for row in rows:
        for field in numeric_fields:
            row[field] = float(row[field])

        for field in ["samples", "tn", "fp", "fn", "tp"]:
            row[field] = int(row[field])

    return {
        "version": "Baseline V2",
        "date": "08/12/2026",
        "image": [
            r for r in rows if r["modality"] == "image"
        ],
        "audio": [
            r for r in rows if r["modality"] == "audio"
        ],
        "figures": FIGURES,
    }
