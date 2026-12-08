
"""Batch audio feature extraction - StegaDetect TV4."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from features.audio_features import extract_features
from evaluation.splits import check_no_leakage


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--root", required=True)
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--splits", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--extended", action="store_true")

    args = parser.parse_args()

    root = Path(args.root)
    output = Path(args.output)

    start = time.perf_counter()

    # 1. Load metadata and official splits
    meta = pd.read_csv(
        args.metadata,
        keep_default_na=False
    )

    splits = pd.read_csv(args.splits)

    meta = meta[meta["modality"] == "audio"].copy()
    splits = splits[splits["modality"] == "audio"].copy()

    if set(meta["sample_id"]) != set(splits["sample_id"]):
        raise ValueError("Metadata and splits do not match")

    df = meta.merge(
        splits[["sample_id", "group_id", "split"]],
        on=["sample_id", "group_id"],
        how="left",
        validate="one_to_one"
    )

    # 2. Validate dataset
    if df["split"].isna().any():
        raise ValueError("Missing split assignments")

    if set(df["split"]) != {"train", "val", "test"}:
        raise ValueError("Invalid or missing dataset splits")

    if not check_no_leakage(df):
        raise ValueError("Speaker data leakage detected")

    if not check_no_leakage(df, group_col="cover_id"):
        raise ValueError("Cover-pair data leakage detected")

    if set(df["label"]) != {0, 1}:
        raise ValueError("Invalid class labels")

    if not np.array_equal(
        df["label"].to_numpy(),
        (df["payload"] > 0).astype(int).to_numpy()
    ):
        raise ValueError("Label and payload mismatch")

    missing = [
        p for p in df["file_path"]
        if not (root / p).is_file()
    ]

    if missing:
        raise FileNotFoundError(
            f"Missing {len(missing)} files: {missing[:3]}"
        )

    print("=" * 50)
    print("AUDIO DATASET VALIDATION")
    print("=" * 50)
    print("Total files:", len(df))
    print("Data leakage: NONE")
    print("Missing files: 0")

    print("\nSplit distribution:")
    print(df["split"].value_counts())

    print("\nClass distribution:")
    print(df["label"].value_counts())

    print("\nPayload distribution:")
    print(df["payload"].value_counts().sort_index())

    # 3. Extract features
    records = []
    feature_names = None
    total = len(df)

    print("\nStarting feature extraction...")

    for i, row in enumerate(
        df.to_dict("records"), start=1
    ):
        path = root / row["file_path"]

        features = extract_features(
            path,
            extended=args.extended
        )

        if feature_names is None:
            feature_names = list(features.keys())

        if list(features.keys()) != feature_names:
            raise ValueError("Inconsistent feature columns")

        records.append({
            "sample_id": row["sample_id"],
            "group_id": row["group_id"],
            "cover_id": row["cover_id"],
            "label": row["label"],
            "payload": row["payload"],
            "split": row["split"],
            "file_path": row["file_path"],
            **features
        })

        if i % 20 == 0 or i == total:
            elapsed = time.perf_counter() - start

            print(
                f"[{i}/{total}] "
                f"{i / total * 100:.1f}% | "
                f"{elapsed:.1f}s",
                flush=True
            )

    # 4. Save feature table
    result = pd.DataFrame(records)

    if not np.isfinite(
        result[feature_names].to_numpy()
    ).all():
        raise ValueError("Non-finite feature values")

    output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    result.to_csv(output, index=False)

    # 5. Save feature configuration
    elapsed = time.perf_counter() - start

    summary = {
        "total_files": len(result),
        "feature_count": len(feature_names),
        "feature_names": feature_names,
        "extended": args.extended,
        "elapsed_sec": round(elapsed, 3),
        "average_sec_per_file": round(
            elapsed / len(result), 6
        ),
        "split_counts": {
            str(k): int(v)
            for k, v in
            result["split"].value_counts().items()
        }
    }

    summary_path = output.with_suffix(".json")

    summary_path.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8"
    )

    print("\n" + "=" * 50)
    print("FEATURE EXTRACTION COMPLETED")
    print("=" * 50)
    print("Total files:", len(result))
    print("Total features:", len(feature_names))
    print("Elapsed seconds:", round(elapsed, 2))
    print("CSV:", output)
    print("Summary:", summary_path)


if __name__ == "__main__":
    main()
