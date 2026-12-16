import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from inference.engine import (
    predict_file,
    get_threshold,
)

ROOT = Path(__file__).resolve().parents[1]

SOURCE = (
    ROOT / "results/tables/audio/optimization"
    / "E4_weighted_ba/test_predictions.csv"
)

OUTPUT = (
    ROOT / "results/final_integration/audio"
)

OUTPUT.mkdir(parents=True, exist_ok=True)

benchmark = pd.read_csv(SOURCE)

metadata = pd.read_csv(
    ROOT / "data/metadata/audio_metadata.csv"
)

splits = pd.read_csv(
    ROOT / "data/metadata/splits.csv"
)

official = splits[
    (splits["modality"] == "audio")
    & (splits["split"] == "test")
]

assert benchmark["sample_id"].is_unique
assert official["sample_id"].is_unique

assert set(benchmark["sample_id"]) == set(
    official["sample_id"]
)

data = benchmark.merge(
    metadata[["sample_id", "file_path"]],
    on="sample_id",
    validate="one_to_one"
)

assert len(data) == 3060

threshold = get_threshold("audio_optimized")

assert np.allclose(
    data["threshold"],
    threshold,
    atol=1e-12,
    rtol=0
)

missing = [
    p for p in data["file_path"]
    if not (ROOT / p).is_file()
]

assert not missing, f"Missing files: {len(missing)}"

print("Model: Audio E4")
print("Threshold:", threshold)
print("Test samples:", len(data))
print("Missing files:", len(missing))

rows = []
start = time.perf_counter()

for i, row in enumerate(
    data.itertuples(index=False), start=1
):
    prediction = predict_file(
        ROOT / row.file_path,
        "audio_optimized"
    )

    difference = abs(
        prediction.score - row.y_score
    )

    rows.append({
        "sample_id": row.sample_id,
        "true_label": row.label,
        "benchmark_score": row.y_score,
        "engine_score": prediction.score,
        "score_difference": difference,
        "benchmark_label": row.y_pred,
        "engine_label": prediction.label,
        "score_match": difference <= 1e-6,
        "label_match": prediction.label == row.y_pred,
        "elapsed_ms": prediction.elapsed_sec * 1000,
    })

    if i % 500 == 0 or i == len(data):
        print(f"Processed: {i}/{len(data)}")

results = pd.DataFrame(rows)

summary = {
    "model_id": "audio_optimized",
    "threshold": threshold,
    "total_samples": len(results),
    "score_matches": int(results["score_match"].sum()),
    "label_matches": int(results["label_match"].sum()),
    "max_score_difference": float(
        results["score_difference"].max()
    ),
    "mean_inference_ms": float(
        results["elapsed_ms"].mean()
    ),
    "p95_inference_ms": float(
        results["elapsed_ms"].quantile(0.95)
    ),
    "total_time_sec": time.perf_counter() - start,
}

passed = (
    summary["score_matches"] == 3060
    and summary["label_matches"] == 3060
)

summary["status"] = "PASS" if passed else "FAIL"

results.to_csv(
    OUTPUT / "inference_consistency.csv",
    index=False
)

(OUTPUT / "summary.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

print(json.dumps(summary, indent=2))

assert passed, "Audio inference consistency failed"

print("FINAL AUDIO CONSISTENCY: PASS")
