
"""StegaDetect - Unified system benchmark (TV5)."""

from __future__ import annotations

import argparse
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation.metrics import evaluate_binary
from inference.engine import (
    get_detector,
    get_threshold,
    missing_files,
    predict_file,
)
from inference.validate import validate_input

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/system_benchmark"

IMAGE_MODELS = {"spam", "srm", "cnn"}
AUDIO_MODELS = {"audio", "audio_extended"}


def load_test_data(modality):
    """Load and verify the selected test dataset."""

    if modality == "image":
        df = pd.read_csv(
            OUTPUT / "common_image_test.csv"
        )
        expected = 81

    elif modality == "audio":
        metadata = pd.read_csv(
            ROOT / "data/metadata/audio_metadata.csv"
        )

        splits = pd.read_csv(
            ROOT / "data/metadata/splits.csv"
        )

        splits = splits[
            (splits["modality"] == "audio")
            & (splits["split"] == "test")
        ]

        df = metadata.merge(
            splits,
            on=["sample_id", "group_id", "modality"],
            validate="one_to_one",
        )

        expected = 3060

    else:
        raise ValueError("Unknown modality")

    if len(df) != expected:
        raise ValueError("Unexpected test sample count")

    if df["sample_id"].duplicated().any():
        raise ValueError("Duplicate sample IDs")

    if not df["split"].eq("test").all():
        raise ValueError("Non-test samples detected")

    if not df["modality"].eq(modality).all():
        raise ValueError("Modality mismatch")

    if set(df["label"]) != {0, 1}:
        raise ValueError("Invalid labels")

    missing = [
        path for path in df["file_path"]
        if not (ROOT / path).is_file()
    ]

    if missing:
        raise FileNotFoundError(
            f"Missing dataset files: {len(missing)}"
        )

    return df.reset_index(drop=True)


def prepare_model(model_id):
    """Load model once before measuring inference."""

    if model_id == "audio_extended":
        from inference.audio_detector import AudioDetector

        detector = AudioDetector(
            model_path=ROOT / (
                "models/audio_experiments/audio_extended.json"
            ),
            config_path=ROOT / (
                "models/audio_experiments/config_extended.json"
            ),
        )

        def predict(path):
            if validate_input(str(path)) != "audio":
                raise ValueError("Expected audio input")

            return detector.predict(str(path))

        return detector.name, detector.threshold, predict

    missing = missing_files(model_id)

    if missing:
        raise FileNotFoundError(", ".join(missing))

    detector = get_detector(model_id)

    def predict(path):
        return predict_file(path, model_id)

    return detector.name, get_threshold(model_id), predict


def calculate_metrics(df, threshold):
    """Reuse shared evaluation metrics."""

    metrics = evaluate_binary(
        df["label"],
        df["score"],
        threshold=threshold,
    )

    tn = metrics["tn"]
    fp = metrics["fp"]
    fn = metrics["fn"]
    tp = metrics["tp"]

    specificity = tn / (tn + fp)
    fpr = fp / (tn + fp)
    fnr = fn / (fn + tp)

    metrics.update({
        "samples": len(df),
        "specificity": specificity,
        "balanced_accuracy": (
            specificity + metrics["recall"]
        ) / 2,
        "fpr": fpr,
        "fnr": fnr,
        "detection_error": (fpr + fnr) / 2,
        "mean_inference_ms": df["elapsed_ms"].mean(),
        "median_inference_ms": df["elapsed_ms"].median(),
        "p95_inference_ms": df["elapsed_ms"].quantile(0.95),
    })

    return metrics


def run_benchmark(model_id):
    modality = (
        "image" if model_id in IMAGE_MODELS
        else "audio"
    )

    print(f"\n=== BENCHMARK: {model_id} ===")

    df = load_test_data(modality)

    model_name, threshold, predict = prepare_model(
        model_id
    )

    print("Model:", model_name)
    print("Test samples:", len(df))
    print("Threshold:", threshold)

    # Warm-up: excluded from measured inference time.
    predict(ROOT / df.iloc[0]["file_path"])

    rows = []
    started = time.perf_counter()

    for i, row in enumerate(
        df.itertuples(index=False), start=1
    ):
        path = ROOT / row.file_path

        start = time.perf_counter()
        result = predict(path)
        elapsed_ms = (
            time.perf_counter() - start
        ) * 1000

        score = float(result.score)
        predicted_label = int(result.label)

        if not np.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Invalid score")

        if predicted_label != int(score >= threshold):
            raise ValueError("Threshold inconsistency")

        rows.append({
            "model_id": model_id,
            "model_name": model_name,
            "sample_id": row.sample_id,
            "group_id": row.group_id,
            "cover_id": row.cover_id,
            "modality": modality,
            "file_path": row.file_path,
            "split": row.split,
            "embed_method": row.embed_method,
            "payload": row.payload,
            "label": int(row.label),
            "predicted_label": predicted_label,
            "score": score,
            "threshold": threshold,
            "elapsed_ms": elapsed_ms,
            "correct": int(predicted_label == row.label),
        })

        if i % 100 == 0 or i == len(df):
            print(
                f"Progress: {i}/{len(df)}",
                flush=True,
            )

    predictions = pd.DataFrame(rows)

    metrics = calculate_metrics(
        predictions,
        threshold,
    )

    metrics.update({
        "model_id": model_id,
        "model_name": model_name,
        "modality": modality,
        "total_time_sec": time.perf_counter() - started,
        "benchmark_utc": datetime.now(
            timezone.utc
        ).isoformat(),
    })

    run_id = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S%fZ"
    )

    output_dir = OUTPUT / model_id / run_id
    output_dir.mkdir(parents=True, exist_ok=False)

    predictions.to_csv(
        output_dir / "predictions.csv",
        index=False,
    )

    pd.DataFrame([metrics]).to_csv(
        output_dir / "metrics.csv",
        index=False,
    )

    print("\n=== RESULTS ===")

    for key, value in metrics.items():
        if isinstance(value, (float, np.floating)):
            print(f"{key}: {value:.6f}")
        else:
            print(f"{key}: {value}")

    print("\nOutput:", output_dir)
    print("BENCHMARK COMPLETED SUCCESSFULLY")


def main():
    parser = argparse.ArgumentParser(
        description="StegaDetect system benchmark"
    )

    parser.add_argument(
        "--model",
        required=True,
        choices=sorted(IMAGE_MODELS | AUDIO_MODELS),
    )

    args = parser.parse_args()
    run_benchmark(args.model)


if __name__ == "__main__":
    main()
