"""External Cover pilot benchmark dashboard."""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

EXTERNAL_DIR = ROOT / "results/external_benchmark"
EXTERNAL_FIGURE_DIR = EXTERNAL_DIR / "figures"

EXTERNAL_FIGURES = [
    ("image_cover_comparison.png", "So sánh External Image"),
    ("image_optimization_comparison.png", "Trước và sau tối ưu"),
    ("image_inference_time.png", "Thời gian xử lý ảnh"),
    ("audio_cover_comparison.png", "Internal và External Audio"),
]

MODEL_NAMES = {
    "spam": "SPAM E0",
    "srm": "SRM E0",
    "cnn": "Yedroudj-Net",
    "spam_optimized": "SPAM E5",
    "srm_optimized": "SRM E3",
}


def read_metrics(path):
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    for row in rows:
        for key in ["samples", "tn", "fp", "speakers"]:
            if key in row:
                row[key] = int(row[key])

        for key in [
            "threshold",
            "specificity",
            "fpr",
            "mean_inference_ms",
            "p95_inference_ms",
        ]:
            if key in row:
                row[key] = float(row[key])

    return rows


def load_external():
    image_path = EXTERNAL_DIR / "image_cover/metrics.csv"
    audio_path = EXTERNAL_DIR / "audio_cover/metrics.csv"

    internal_path = (
        ROOT / "results/system_benchmark/report"
        / "20261208T061153020437Z/audio_metrics.csv"
    )

    if not all(
        p.is_file()
        for p in [image_path, audio_path, internal_path]
    ):
        return None

    image = read_metrics(image_path)
    audio_rows = read_metrics(audio_path)

    by_id = {r["model_id"]: r for r in image}

    image = [by_id[k] for k in MODEL_NAMES]

    for row in image:
        row["name"] = MODEL_NAMES[row["model_id"]]

    audio = next(
        r for r in audio_rows
        if r["model_id"] == "audio"
    )

    internal_audio = next(
        r for r in read_metrics(internal_path)
        if r["model_id"] == "audio"
    )

    internal_fpr = (
        internal_audio["fp"]
        / (internal_audio["tn"] + internal_audio["fp"])
    )

    return {
        "version": "External Cover Pilot",
        "image": image,
        "audio": audio,
        "image_samples": image[0]["samples"],
        "audio_samples": audio["samples"],
        "total_predictions": (
            sum(r["samples"] for r in image)
            + audio["samples"]
        ),
        "spam_reduction": (
            by_id["spam"]["fpr"]
            - by_id["spam_optimized"]["fpr"]
        ) * 100,
        "srm_reduction": (
            by_id["srm"]["fpr"]
            - by_id["srm_optimized"]["fpr"]
        ) * 100,
        "internal_audio_fpr": internal_fpr,
        "figures": EXTERNAL_FIGURES,
    }
