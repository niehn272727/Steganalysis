
"""
StegaDetect - Image ML Feature Extraction Pipeline

Feature extractors: SPAM-686 and Full SRM (Sealwatch)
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

from features.srm import (
    extract_srm_from_file,
    NUM_FEATURES as SRM_NUM_FEATURES,
    QS as SRM_QS,
    DIRECTIONAL as SRM_DIRECTIONAL,
)


def get_feature_spec(feature_extractor="spam"):
    if feature_extractor == "spam":
        return {
            "name": "SPAM-686",
            "dimension": NUM_FEATURES,
            "extract": extract_spam_from_file,
            "parameters": {"threshold_T": 3},
        }

    if feature_extractor == "srm":
        return {
            "name": "Full SRM",
            "dimension": SRM_NUM_FEATURES,
            "extract": extract_srm_from_file,
            "parameters": {
                "qs": [list(q) for q in SRM_QS],
                "directional": SRM_DIRECTIONAL,
                "num_submodels": 106,
            },
        }

    raise ValueError(
        f"Unsupported feature extractor: {feature_extractor}"
    )


def get_output_names(feature_extractor="spam"):
    get_feature_spec(feature_extractor)

    return [
        f"{feature_extractor}_features.npy",
        f"{feature_extractor}_metadata.csv",
        f"{feature_extractor}_extraction_stats.json",
    ]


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

def resolve_image_path(relative_path, data_root=None):
    data_root = Path(DATA_DIR if data_root is None else data_root).resolve()

    relative_path = Path(relative_path)

    if relative_path.is_absolute():
        raise ValueError(
            "Image path must be relative to data/."
        )

    image_path = (
        data_root / relative_path
    ).resolve()

    if not image_path.is_relative_to(
        data_root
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

def extract_features(
    df,
    feature_extractor="spam",
    data_root=None,
    memmap_path=None,
):

    spec = get_feature_spec(feature_extractor)
    dimension = spec["dimension"]
    extractor = spec["extract"]

    total = len(df)

    if memmap_path is None:
        matrix = np.empty(
            (total, dimension),
            dtype=np.float32,
        )
    else:
        matrix = np.lib.format.open_memmap(
            memmap_path,
            mode="w+",
            dtype=np.float32,
            shape=(total, dimension),
        )

    extraction_times = []

    resolved_paths = [
        resolve_image_path(file, data_root=data_root)
        for file in df["file"]
    ]

    if len(set(resolved_paths)) != total:
        raise ValueError(
            "Duplicate resolved image paths."
        )

    print("\n--- FEATURE EXTRACTION ---")
    print("Total images:", total)
    print("Feature extractor:", spec["name"])
    print("Feature dimension:", dimension)

    start_total = time.perf_counter()

    for index, image_path in enumerate(
        resolved_paths
    ):

        start = time.perf_counter()

        try:
            features = extractor(
                image_path
            )

            if features.shape != (dimension,):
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

    if isinstance(matrix, np.memmap):
        matrix.flush()

    return matrix, extraction_times, total_time


# ==========================================
# 5. BUILD EXTRACTION STATISTICS
# ==========================================

def build_statistics(
    df,
    matrix,
    extraction_times,
    total_time,
    feature_extractor="spam",
):

    spec = get_feature_spec(feature_extractor)

    stats = {
        "feature_extractor": spec["name"],
        "backend": "Sealwatch",
        "sealwatch_version": version("sealwatch"),
        **spec["parameters"],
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
        "feature_dimension": spec["dimension"],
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
            all(
                np.isfinite(matrix[i:i + 256]).all()
                for i in range(0, len(matrix), 256)
            )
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
    feature_extractor="spam",
):

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    features_path = (
        output_dir / f"{feature_extractor}_features.npy"
    )

    metadata_path = (
        output_dir / f"{feature_extractor}_metadata.csv"
    )

    stats_path = (
        output_dir / f"{feature_extractor}_extraction_stats.json"
    )

    if (
        isinstance(matrix, np.memmap)
        and Path(matrix.filename).resolve()
        == features_path.resolve()
    ):
        matrix.flush()
    else:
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
        description="SPAM-686 / Full SRM feature extraction"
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

    parser.add_argument(
        "--feature-extractor",
        choices=["spam", "srm"],
        default="spam",
        help="Select SPAM-686 or Full SRM",
    )

    parser.add_argument(
        "--data-root",
        type=Path,
        default=DATA_DIR,
        help="Root directory for relative image paths",
    )

    parser.add_argument(
        "--memmap",
        action="store_true",
        help="Store feature matrix on disk",
    )

    args = parser.parse_args()

    spec = get_feature_spec(args.feature_extractor)

    print("=" * 50)
    print("STEGADETECT - IMAGE ML")
    print(f"{spec['name']} FEATURE EXTRACTION PIPELINE")
    print("=" * 50)

    print("Metadata:", args.metadata)
    print("Output:", args.output)

    output_names = get_output_names(
        args.feature_extractor
    )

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

    args.output.mkdir(parents=True, exist_ok=True)

    memmap_path = None

    if args.memmap:
        memmap_path = (
            args.output
            / f"{args.feature_extractor}_features.partial.npy"
        )

        if memmap_path.exists() and not args.overwrite:
            raise FileExistsError(
                f"Incomplete extraction exists: {memmap_path}"
            )

    matrix, times, total_time = (
        extract_features(
            df,
            feature_extractor=args.feature_extractor,
            data_root=args.data_root,
            memmap_path=memmap_path,
        )
    )

    stats = build_statistics(
        df,
        matrix,
        times,
        total_time,
        feature_extractor=args.feature_extractor,
    )

    if memmap_path is not None:
        if not stats["all_features_finite"]:
            raise ValueError("Non-finite feature matrix")

        matrix.flush()
        del matrix

        final_path = (
            args.output
            / f"{args.feature_extractor}_features.npy"
        )

        memmap_path.replace(final_path)

        matrix = np.load(
            final_path,
            mmap_mode="r+",
            allow_pickle=False,
        )

    save_outputs(
        args.output,
        df,
        matrix,
        stats,
        feature_extractor=args.feature_extractor,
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
