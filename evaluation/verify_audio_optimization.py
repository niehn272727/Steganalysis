"""Verify offline benchmark and online audio inference."""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from inference.audio_detector import AudioDetector


ROOT = Path("runs/audio_optimization")

MODEL_DIR = Path(
    "models/audio_optimization/E4_weighted_ba"
)

SCORE_TOLERANCE = 1e-6


def main():

    metadata = pd.read_csv(
        "data/metadata/audio_metadata.csv"
    )

    benchmark = pd.read_csv(
        ROOT / "E4_weighted_ba/test_predictions.csv"
    )

    splits = pd.read_csv(
        "data/metadata/splits.csv"
    )

    official_test = splits[
        (splits["modality"] == "audio")
        & (splits["split"] == "test")
    ]

    assert benchmark["sample_id"].is_unique
    assert official_test["sample_id"].is_unique

    assert set(benchmark["sample_id"]) == set(
        official_test["sample_id"]
    )

    data = benchmark.merge(
        metadata[["sample_id", "file_path"]],
        on="sample_id",
        validate="one_to_one"
    )

    assert len(data) == 3060

    detector = AudioDetector(
        model_path=MODEL_DIR / "audio_xgboost.json",
        config_path=MODEL_DIR / "audio_config.json"
    )

    assert np.allclose(
        data["threshold"],
        detector.threshold,
        atol=1e-12,
        rtol=0
    )

    missing = [
        path for path in data["file_path"]
        if not Path(path).is_file()
    ]

    assert not missing, (
        f"Missing WAV files: {len(missing)}"
    )

    rows = []

    print("=" * 65)
    print("AUDIO PREDICTION CONSISTENCY CHECK")
    print("=" * 65)

    print("Model:", detector.name)
    print("Threshold:", detector.threshold)
    print("Test samples:", len(data))
    print("Score tolerance:", SCORE_TOLERANCE)
    print("Missing WAV files:", len(missing))

    start = time.perf_counter()

    for i, row in enumerate(
        data.itertuples(index=False), start=1
    ):

        prediction = detector.predict(
            row.file_path
        )

        score_diff = abs(
            prediction.score - row.y_score
        )

        rows.append({
            "sample_id": row.sample_id,
            "label": row.label,
            "payload": row.payload,
            "benchmark_score": row.y_score,
            "inference_score": prediction.score,
            "score_difference": score_diff,
            "benchmark_label": row.y_pred,
            "inference_label": prediction.label,
            "score_match": (
                score_diff <= SCORE_TOLERANCE
            ),
            "label_match": (
                prediction.label == row.y_pred
            ),
            "elapsed_ms": (
                prediction.elapsed_sec * 1000
            )
        })

        if i % 500 == 0 or i == len(data):
            print(
                f"Processed: {i}/{len(data)}"
            )

    total_sec = time.perf_counter() - start

    results = pd.DataFrame(rows)

    results.to_csv(
        ROOT / "inference_consistency.csv",
        index=False
    )

    summary = {
        "model_name": detector.name,
        "threshold": detector.threshold,
        "total_samples": len(results),
        "score_tolerance": SCORE_TOLERANCE,
        "score_matches": int(
            results["score_match"].sum()
        ),
        "label_matches": int(
            results["label_match"].sum()
        ),
        "max_score_difference": float(
            results["score_difference"].max()
        ),
        "mean_inference_ms": float(
            results["elapsed_ms"].mean()
        ),
        "median_inference_ms": float(
            results["elapsed_ms"].median()
        ),
        "p95_inference_ms": float(
            results["elapsed_ms"].quantile(0.95)
        ),
        "total_verification_sec": total_sec
    }

    passed = (
        summary["score_matches"] == len(results)
        and summary["label_matches"] == len(results)
    )

    summary["status"] = (
        "PASS" if passed else "FAIL"
    )

    (ROOT / "inference_consistency_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8"
    )

    print("\n===== CONSISTENCY RESULTS =====")

    print(
        "Score matches:",
        f"{summary['score_matches']}/{len(results)}"
    )

    print(
        "Label matches:",
        f"{summary['label_matches']}/{len(results)}"
    )

    print(
        "Maximum score difference:",
        summary["max_score_difference"]
    )

    print(
        "Mean inference time:",
        f"{summary['mean_inference_ms']:.2f} ms"
    )

    print(
        "Median inference time:",
        f"{summary['median_inference_ms']:.2f} ms"
    )

    print(
        "P95 inference time:",
        f"{summary['p95_inference_ms']:.2f} ms"
    )

    print(
        "Total verification time:",
        f"{total_sec:.2f} seconds"
    )

    print(
        "\nPREDICTION CONSISTENCY:",
        summary["status"]
    )

    assert passed, "Inference consistency failed"


if __name__ == "__main__":
    main()