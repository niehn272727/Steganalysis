import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from inference.engine import (
    predict_file,
    get_threshold,
    MODEL_REGISTRY,
)

ROOT = Path(__file__).resolve().parents[1]

MODELS = {
    "spam_full": "spam",
    "srm_full": "srm",
}


def verify(model_id):
    feature = MODELS[model_id]

    source = (
        ROOT / "results/image_ml_optimization/full"
        / feature / "E3_baseline_ba/predictions.csv"
    )

    output = (
        ROOT / "results/final_integration/image_ml"
        / model_id
    )

    output.mkdir(parents=True, exist_ok=True)

    data = pd.read_csv(source)

    splits = pd.read_csv(
        ROOT / "data/metadata/splits.csv"
    )

    metadata = pd.read_csv(
        ROOT / "data/metadata/image_metadata.csv"
    )

    official = splits[
        (splits["modality"] == "image")
        & (splits["split"] == "test")
    ].copy()

    official = official.merge(
        metadata[
            ["sample_id", "group_id", "label", "file_path"]
        ],
        on=["sample_id", "group_id"],
        how="left",
        validate="one_to_one",
    )

    assert not official[
        ["label", "file_path"]
    ].isna().any().any()

    assert len(data) == len(official) == 4500
    assert data["sample_id"].is_unique
    assert official["sample_id"].is_unique
    assert set(data["sample_id"]) == set(official["sample_id"])

    columns = ["sample_id", "group_id", "label"]

    pd.testing.assert_frame_equal(
        data[columns].sort_values(
            "sample_id"
        ).reset_index(drop=True),
        official[columns].sort_values(
            "sample_id"
        ).reset_index(drop=True),
        check_dtype=False,
    )

    assert (data["split"] == "test").all()
    assert (data["label"] == data["true_label"]).all()

    paths = data[["sample_id", "file_path"]].merge(
        official[["sample_id", "file_path"]],
        on="sample_id",
        suffixes=("_model", "_official"),
        validate="one_to_one",
    )

    assert all(
        (ROOT / a).resolve() == (ROOT / b).resolve()
        for a, b in zip(
            paths["file_path_model"],
            paths["file_path_official"],
        )
    )

    threshold = get_threshold(model_id)
    scores = data["stego_score"].to_numpy()

    assert np.isfinite(scores).all()
    assert ((scores >= 0) & (scores <= 1)).all()

    assert np.array_equal(
        (scores >= threshold).astype(int),
        data["predicted_label"].to_numpy(),
    )

    missing = [
        p for p in data["file_path"]
        if not (ROOT / p).is_file()
    ]

    assert not missing, f"Missing files: {len(missing)}"

    print("Model:", model_id)
    print("Threshold:", threshold)
    print("Test samples:", len(data))
    print("Missing files:", len(missing))
    print("Metadata consistency: PASS")

    rows = []
    start = time.perf_counter()

    for i, row in enumerate(
        data.itertuples(index=False), start=1
    ):
        prediction = predict_file(
            ROOT / row.file_path,
            model_id,
        )

        assert np.isfinite(prediction.score)
        assert 0 <= prediction.score <= 1

        assert (
            prediction.model_name
            == MODEL_REGISTRY[model_id]["name"]
        )

        assert prediction.label == int(
            prediction.score >= threshold
        )

        difference = abs(
            prediction.score - row.stego_score
        )

        rows.append({
            "sample_id": row.sample_id,
            "true_label": row.true_label,
            "benchmark_score": row.stego_score,
            "engine_score": prediction.score,
            "score_difference": difference,
            "benchmark_label": row.predicted_label,
            "engine_label": prediction.label,
            "score_match": difference <= 1e-6,
            "label_match": (
                prediction.label == row.predicted_label
            ),
            "elapsed_ms": prediction.elapsed_sec * 1000,
        })

        if i % 500 == 0 or i == len(data):
            print(
                f"Processed: {i}/{len(data)}",
                flush=True,
            )

    results = pd.DataFrame(rows)

    summary = {
        "model_id": model_id,
        "threshold": threshold,
        "total_samples": len(results),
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
        "total_time_sec": time.perf_counter() - start,
    }

    passed = (
        summary["score_matches"] == 4500
        and summary["label_matches"] == 4500
    )

    summary["status"] = "PASS" if passed else "FAIL"

    results.to_csv(
        output / "inference_consistency.csv",
        index=False,
    )

    (output / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(summary, indent=2))

    assert passed, f"{model_id}: consistency failed"

    print("FINAL IMAGE ML CONSISTENCY: PASS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        required=True,
        choices=list(MODELS),
    )

    args = parser.parse_args()
    verify(args.model)
