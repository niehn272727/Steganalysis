import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from inference.engine import (
    predict_file,
    get_threshold,
    MODEL_REGISTRY,
)

ROOT = Path(__file__).resolve().parents[1]

MODEL_ID = "cnn_full"
SCORE_ATOL = 1e-3
EXPECTED_SAMPLES = 4500
EXPECTED_THRESHOLD = 0.5282148122787476

SOURCE = (
    ROOT / "results/image_cnn/optimization"
    / "E1_balanced_full/test_predictions.csv"
)

OUTPUT = (
    ROOT / "results/final_integration"
    / "image_cnn/cnn_full"
)


def verify():
    torch.set_num_threads(2)

    data = pd.read_csv(SOURCE)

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

    assert len(data) == len(official) == EXPECTED_SAMPLES
    assert data["sample_id"].is_unique
    assert official["sample_id"].is_unique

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

    assert data["label"].value_counts().to_dict() == {
        0: 1500,
        1: 3000,
    }

    threshold = get_threshold(MODEL_ID)

    assert abs(
        threshold - EXPECTED_THRESHOLD
    ) <= 1e-12

    scores = data["score"].to_numpy()

    assert np.isfinite(scores).all()
    assert ((scores >= 0) & (scores <= 1)).all()

    assert np.array_equal(
        (scores >= threshold).astype(int),
        data["pred_label_ba"].to_numpy(),
    )

    missing = [
        p for p in data["file_path"]
        if not (ROOT / p).is_file()
    ]

    assert not missing, f"Missing files: {len(missing)}"

    print("Model:", MODEL_ID)
    print("Threshold:", threshold)
    print("Score tolerance:", SCORE_ATOL)
    print("Test samples:", len(data))
    print("Missing files:", len(missing))
    print("Metadata consistency: PASS")

    # Warm-up, excluded from measured inference.
    predict_file(
        ROOT / data.iloc[0]["file_path"],
        MODEL_ID,
    )

    rows = []
    start = time.perf_counter()

    for i, row in enumerate(
        data.itertuples(index=False), start=1
    ):
        prediction = predict_file(
            ROOT / row.file_path,
            MODEL_ID,
        )

        assert np.isfinite(prediction.score)
        assert 0 <= prediction.score <= 1

        assert (
            prediction.model_name
            == MODEL_REGISTRY[MODEL_ID]["name"]
        )

        assert prediction.label == int(
            prediction.score >= threshold
        )

        difference = abs(
            prediction.score - row.score
        )

        rows.append({
            "sample_id": row.sample_id,
            "true_label": row.label,
            "benchmark_score": row.score,
            "engine_score": prediction.score,
            "score_difference": difference,
            "benchmark_label": row.pred_label_ba,
            "engine_label": prediction.label,
            "score_match": difference <= SCORE_ATOL,
            "label_match": (
                prediction.label == row.pred_label_ba
            ),
            "elapsed_ms": prediction.elapsed_sec * 1000,
        })

        if i % 100 == 0 or i == len(data):
            elapsed = time.perf_counter() - start

            print(
                f"Processed: {i}/{len(data)} "
                f"| {i / len(data) * 100:.1f}% "
                f"| {elapsed:.1f}s",
                flush=True,
            )

    results = pd.DataFrame(rows)

    summary = {
        "model_id": MODEL_ID,
        "threshold": threshold,
        "score_tolerance": SCORE_ATOL,
        "device": "cpu",
        "torch_version": str(torch.__version__),
        "cpu_threads": torch.get_num_threads(),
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
        "mean_score_difference": float(
            results["score_difference"].mean()
        ),
        "p95_score_difference": float(
            results["score_difference"].quantile(0.95)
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
        summary["score_matches"] == EXPECTED_SAMPLES
        and summary["label_matches"] == EXPECTED_SAMPLES
    )

    summary["status"] = "PASS" if passed else "FAIL"

    OUTPUT.mkdir(parents=True, exist_ok=True)

    results.to_csv(
        OUTPUT / "inference_consistency.csv",
        index=False,
        lineterminator="\n",
    )

    mismatches = results[
        ~results["score_match"]
        | ~results["label_match"]
    ]

    mismatches.to_csv(
        OUTPUT / "mismatches.csv",
        index=False,
        lineterminator="\n",
    )

    (OUTPUT / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )

    print(json.dumps(summary, indent=2))

    assert passed, "CNN Full consistency failed"

    print("FINAL CNN CONSISTENCY: PASS")


if __name__ == "__main__":
    verify()
