
"""
StegaDetect - Image ML Feature Extraction Pipeline

Feature extractor: SPAM-686 (Sealwatch)
Input: Image metadata CSV
Output: Feature matrix, metadata and extraction statistics
"""

import argparse
import json
import time

from pathlib import Path
from importlib.metadata import version

import numpy as np
import pandas as pd

from features.spam import (
    extract_spam_from_file,
    NUM_FEATURES,
)


# ==========================================
# 1. CONFIGURATION
# ==========================================

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"

DEFAULT_METADATA = (
    DATA_DIR / "metadata" / "image_metadata.csv"
)

DEFAULT_OUTPUT = (
    DATA_DIR / "processed" / "image_ml"
)

REQUIRED_COLUMNS = [
    "file",
    "modality",
    "label",
    "group_id",
    "source",
    "embed_method",
    "payload",
    "split",
]

VALID_SPLITS = {"train", "val", "test"}


# ==========================================
# 2. VALIDATE METADATA
# ==========================================

def load_metadata(metadata_path):

    metadata_path = Path(metadata_path)

    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"Metadata not found: {metadata_path}"
        )

    df = pd.read_csv(
        metadata_path,
        dtype=str,
        keep_default_na=False,
    )

    missing = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing metadata columns: {missing}"
        )

    if df.empty:
        raise ValueError("Metadata is empty.")

    for col in REQUIRED_COLUMNS:
        df[col] = df[col].str.strip()

    if not df["modality"].eq("image").all():
        raise ValueError(
            "Metadata must contain image data only."
        )

    if not df["label"].isin(["0", "1"]).all():
        raise ValueError(
            "Labels must be 0 (Cover) or 1 (Stego)."
        )

    df["label"] = df["label"].astype(int)

    for col in ["file", "group_id", "source"]:
        if df[col].eq("").any():
            raise ValueError(
                f"Empty values in column: {col}"
            )

    if not df["split"].isin(VALID_SPLITS).all():
        raise ValueError(
            "Invalid split. Expected train/val/test."
        )

    if df["file"].duplicated().any():
        raise ValueError(
            "Duplicate file paths in metadata."
        )

    cover = df[df["label"] == 0]
    stego = df[df["label"] == 1]

    if (
        cover["embed_method"].ne("").any()
        or cover["payload"].ne("").any()
    ):
        raise ValueError(
            "Cover embedding fields must be empty."
        )

    if (
        stego["embed_method"].eq("").any()
        or stego["payload"].eq("").any()
    ):
        raise ValueError(
            "Stego embedding fields are required."
        )

    # Prevent group leakage across splits
    group_splits = (
        df.groupby("group_id")["split"].nunique()
    )

    leaked_groups = group_splits[
        group_splits > 1
    ]

    if not leaked_groups.empty:
        raise ValueError(
            "Data leakage detected in group_id: "
            f"{leaked_groups.index.tolist()[:10]}"
        )

    return df.reset_index(drop=True)


# ==========================================
# 3. RESOLVE IMAGE PATH
# ==========================================

def resolve_image_path(relative_path):

    relative_path = Path(relative_path)

    if relative_path.is_absolute():
        raise ValueError(
            "Image path must be relative to data/."
        )

    image_path = (
        DATA_DIR / relative_path
    ).resolve()

    if not image_path.is_relative_to(
        DATA_DIR.resolve()
    ):
        raise ValueError(
            f"Path outside data directory: {image_path}"
        )

    if not image_path.is_file():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    return image_path


# ==========================================
# 4. FEATURE EXTRACTION
# ==========================================

def extract_features(df):

    total = len(df)

    matrix = np.empty(
        (total, NUM_FEATURES),
        dtype=np.float32,
    )

    extraction_times = []

    resolved_paths = [
        resolve_image_path(file)
        for file in df["file"]
    ]

    if len(set(resolved_paths)) != total:
        raise ValueError(
            "Duplicate resolved image paths."
        )

    print("\n--- FEATURE EXTRACTION ---")
    print("Total images:", total)
    print("Feature dimension:", NUM_FEATURES)

    start_total = time.perf_counter()

    for index, image_path in enumerate(
        resolved_paths
    ):

        start = time.perf_counter()

        try:
            features = extract_spam_from_file(
                image_path
            )

            if features.shape != (NUM_FEATURES,):
                raise ValueError(
                    f"Invalid shape: {features.shape}"
                )

            if not np.all(np.isfinite(features)):
                raise ValueError(
                    "Non-finite feature values."
                )

            matrix[index] = features

        except Exception as error:
            raise RuntimeError(
                f"Extraction failed at row {index}: "
                f"{image_path}"
            ) from error

        elapsed = (
            time.perf_counter() - start
        ) * 1000

        extraction_times.append(elapsed)

        processed = index + 1

        if processed % 100 == 0 or processed == total:
            print(
                f"Processed: {processed}/{total} "
                f"({processed / total * 100:.2f}%)"
            )

    total_time = (
        time.perf_counter() - start_total
    )

    return matrix, extraction_times, total_time


# ==========================================
# 5. BUILD EXTRACTION STATISTICS
# ==========================================

def build_statistics(
    df,
    matrix,
    extraction_times,
    total_time,
):

    stats = {
        "feature_extractor": "SPAM-686",
        "backend": "Sealwatch",
        "sealwatch_version": version("sealwatch"),
        "threshold_T": 3,
        "total_images": int(len(df)),
        "cover_images": int(
            (df["label"] == 0).sum()
        ),
        "stego_images": int(
            (df["label"] == 1).sum()
        ),
        "unique_groups": int(
            df["group_id"].nunique()
        ),
        "feature_dimension": NUM_FEATURES,
        "feature_matrix_shape": list(matrix.shape),
        "feature_dtype": str(matrix.dtype),
        "feature_storage_bytes": int(matrix.nbytes),
        "total_extraction_time_sec": float(
            total_time
        ),
        "average_time_ms": float(
            np.mean(extraction_times)
        ),
        "std_time_ms": float(
            np.std(extraction_times)
        ),
        "all_features_finite": bool(
            np.all(np.isfinite(matrix))
        ),
        "group_leakage_detected": False,
        "split_counts": {
            split: int(
                (df["split"] == split).sum()
            )
            for split in ["train", "val", "test"]
        },
    }

    return stats


# ==========================================
# 6. SAVE OUTPUTS
# ==========================================

def save_outputs(
    output_dir,
    df,
    matrix,
    stats,
):

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    features_path = (
        output_dir / "spam_features.npy"
    )

    metadata_path = (
        output_dir / "spam_metadata.csv"
    )

    stats_path = (
        output_dir / "spam_extraction_stats.json"
    )

    np.save(features_path, matrix)

    df.to_csv(
        metadata_path,
        index=False,
        encoding="utf-8",
    )

    with open(
        stats_path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            stats,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print("\n--- SAVED OUTPUTS ---")
    print(features_path)
    print(metadata_path)
    print(stats_path)


# ==========================================
# 7. MAIN PIPELINE
# ==========================================

def main():

    parser = argparse.ArgumentParser(
        description="SPAM-686 feature extraction"
    )

    parser.add_argument(
        "--metadata",
        type=Path,
        default=DEFAULT_METADATA,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacing existing outputs",
    )

    args = parser.parse_args()

    print("=" * 50)
    print("STEGADETECT - IMAGE ML")
    print("SPAM-686 FEATURE EXTRACTION PIPELINE")
    print("=" * 50)

    print("Metadata:", args.metadata)
    print("Output:", args.output)

    output_names = [
        "spam_features.npy",
        "spam_metadata.csv",
        "spam_extraction_stats.json",
    ]

    if not args.overwrite:
        for name in output_names:
            if (args.output / name).exists():
                raise FileExistsError(
                    f"Output already exists: {name}. "
                    "Use --overwrite to replace it."
                )

    df = load_metadata(args.metadata)

    print("\n--- DATASET VALIDATION ---")
    print("Total images:", len(df))
    print("Cover:", (df["label"] == 0).sum())
    print("Stego:", (df["label"] == 1).sum())
    print("Groups:", df["group_id"].nunique())
    print("Group leakage: NOT DETECTED")

    print("\nSplit distribution:")
    print(df["split"].value_counts().to_string())

    matrix, times, total_time = (
        extract_features(df)
    )

    stats = build_statistics(
        df,
        matrix,
        times,
        total_time,
    )

    save_outputs(
        args.output,
        df,
        matrix,
        stats,
    )

    print("\n--- EXTRACTION SUMMARY ---")
    print("Feature matrix:", matrix.shape)
    print("Data type:", matrix.dtype)
    print(
        "Average time (ms):",
        round(stats["average_time_ms"], 4),
    )
    print(
        "Total time (sec):",
        round(total_time, 4),
    )
    print("All finite:", stats["all_features_finite"])
    print("STATUS: SUCCESS")


if __name__ == "__main__":
    main()
