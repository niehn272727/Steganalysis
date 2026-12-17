"""External Cover benchmark for final StegaDetect models."""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

from inference.engine import (
    MODEL_REGISTRY,
    get_detector,
    get_threshold,
    predict_file,
)

ROOT = Path(__file__).resolve().parents[1]
META = ROOT / "data/external/metadata"
OUT = ROOT / "results/final_integration/external"


def load_data(modality):
    df = pd.read_csv(META / f"{modality}_cover.csv")

    assert len(df) == 50
    assert df["sample_id"].is_unique
    assert df["file_path"].is_unique
    assert set(df["label"]) == {0}
    assert set(df["modality"]) == {modality}
    assert set(df["split"]) == {"external_test"}

    for path in df["file_path"]:
        if not (ROOT / path).is_file():
            raise FileNotFoundError(path)

    return df.sort_values("sample_id").reset_index(drop=True)


def benchmark(model_id):
    config = MODEL_REGISTRY[model_id]
    modality = config["modality"]
    df = load_data(modality)

    print("\n==========", model_id, "==========")
    print("Model:", config["name"])
    print("Modality:", modality)
    print("Samples:", len(df))

    get_detector(model_id)
    threshold = get_threshold(model_id)

    assert math.isfinite(threshold)
    assert 0 <= threshold <= 1

    print("Threshold:", threshold)

    # Warm-up, excluded from timing.
    predict_file(
        ROOT / df.iloc[0]["file_path"],
        model_id,
    )

    records = []
    started = time.perf_counter()

    for i, row in enumerate(df.to_dict("records"), 1):
        start = time.perf_counter()

        pred = predict_file(
            ROOT / row["file_path"],
            model_id,
        )

        elapsed_ms = (
            time.perf_counter() - start
        ) * 1000

        score = float(pred.score)
        label = int(pred.label)

        assert math.isfinite(score)
        assert 0 <= score <= 1
        assert label in {0, 1}
        assert label == int(score >= threshold)

        records.append({
            **row,
            "model_id": model_id,
            "model_name": config["name"],
            "score": score,
            "predicted_label": label,
            "threshold": threshold,
            "elapsed_ms": elapsed_ms,
            "correct": int(label == 0),
        })

        if i % 10 == 0 or i == len(df):
            print(f"Processed: {i}/{len(df)}")

    total_sec = time.perf_counter() - started
    predictions = pd.DataFrame(records)

    tn = int((predictions["predicted_label"] == 0).sum())
    fp = int((predictions["predicted_label"] == 1).sum())
    n = len(predictions)

    assert tn + fp == n

    times = predictions["elapsed_ms"].to_numpy()

    metrics = {
        "model_id": model_id,
        "model_name": config["name"],
        "modality": modality,
        "source": str(df["source"].iloc[0]),
        "samples": n,
        "groups": int(df["group_id"].nunique()),
        "threshold": threshold,
        "tn": tn,
        "fp": fp,
        "specificity": tn / n,
        "fpr": fp / n,
        "mean_inference_ms": float(np.mean(times)),
        "median_inference_ms": float(np.median(times)),
        "p95_inference_ms": float(np.percentile(times, 95)),
        "total_time_sec": total_sec,
        "evaluation_scope": "cover_only",
        "status": "PASS",
    }

    model_out = OUT / model_id
    model_out.mkdir(parents=True, exist_ok=True)

    predictions.to_csv(
        model_out / "predictions.csv",
        index=False,
    )

    pd.DataFrame([metrics]).to_csv(
        model_out / "metrics.csv",
        index=False,
    )

    (model_out / "summary.json").write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(metrics, indent=2))
    print("Saved:", model_out)
    print("STATUS: PASS")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        required=True,
        choices=sorted(MODEL_REGISTRY),
    )

    args = parser.parse_args()
    benchmark(args.model)


if __name__ == "__main__":
    main()
