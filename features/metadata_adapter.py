"""
StegaDetect - Image ML Metadata Adapter

Convert shared dataset metadata and splits
into the Image ML compatible metadata format.
"""

import argparse

from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd

from features.extract_image_features import load_metadata


# ==========================================
# 1. CONFIGURATION
# ==========================================

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"

DEFAULT_METADATA = (
    DATA_DIR / "metadata" / "image_metadata.csv"
)

DEFAULT_SPLITS = (
    DATA_DIR / "metadata" / "splits.csv"
)

DEFAULT_OUTPUT = (
    DATA_DIR / "processed" / "image_ml_input"
    / "image_metadata.csv"
)

METADATA_COLUMNS = [
    "sample_id",
    "group_id",
    "cover_id",
    "modality",
    "label",
    "class_name",
    "embed_method",
    "payload",
    "payload_unit",
    "source",
    "file_path",
    "format",
    "height",
    "width",
    "sample_rate",
    "duration_s",
]

SPLIT_COLUMNS = [
    "sample_id",
    "group_id",
    "modality",
    "split",
]

VALID_SPLITS = {"train", "val", "test"}

VALID_METHODS = {"WOW", "S-UNIWARD"}


# ==========================================
# 2. READ AND VALIDATE CSV
# ==========================================

def read_csv_checked(file_path, required_columns):

    file_path = Path(file_path)

    if not file_path.is_file():
        raise FileNotFoundError(
            f"CSV not found: {file_path}"
        )

    df = pd.read_csv(
        file_path,
        dtype=str,
        keep_default_na=False,
        encoding="utf-8-sig",
    )

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns in {file_path.name}: "
            f"{missing}"
        )

    if df.empty:
        raise ValueError(
            f"Empty CSV: {file_path.name}"
        )

    for col in df.columns:
        df[col] = df[col].str.strip()

    if df["sample_id"].eq("").any():
        raise ValueError("Empty sample_id detected.")

    if df["sample_id"].duplicated().any():
        raise ValueError(
            f"Duplicate sample_id in {file_path.name}"
        )

    return df


# ==========================================
# 3. NORMALIZE IMAGE PATH
# ==========================================

def normalize_file_path(file_path):

    value = str(file_path).strip()
    value = value.replace("\\", "/")

    if not value:
        raise ValueError("Empty image file path.")

    if "://" in value or ":" in value:
        raise ValueError(
            f"Expected a relative file path: {value}"
        )

    path = PurePosixPath(value)

    if path.is_absolute() or ".." in path.parts:
        raise ValueError(
            f"Invalid relative path: {value}"
        )

    parts = list(path.parts)

    # Convert data/raw/... into raw/...
    if parts and parts[0] == "data":
        parts = parts[1:]

    if not parts:
        raise ValueError(
            f"Invalid image path: {value}"
        )

    return PurePosixPath(*parts).as_posix()


# ==========================================
# 4. VALIDATE IMAGE METADATA
# ==========================================

def validate_image_metadata(df):

    if df.empty:
        raise ValueError("No image samples found.")

    if not df["label"].isin(["0", "1"]).all():
        raise ValueError(
            "Labels must be 0 or 1."
        )

    for col in [
        "group_id",
        "cover_id",
        "source",
        "file_path",
    ]:
        if df[col].eq("").any():
            raise ValueError(
                f"Empty values in column: {col}"
            )

    expected_class = df["label"].map({
        "0": "cover",
        "1": "stego",
    })

    if not df["class_name"].str.lower().eq(
        expected_class
    ).all():
        raise ValueError(
            "class_name does not match label."
        )

    cover = df["label"].eq("0")
    stego = df["label"].eq("1")

    payload = pd.to_numeric(
        df["payload"],
        errors="coerce",
    )

    if not np.isfinite(payload).all():
        raise ValueError("Invalid payload values.")

    if not payload[cover].eq(0).all():
        raise ValueError(
            "Cover payload must be zero."
        )

    if not payload[stego].gt(0).all():
        raise ValueError(
            "Stego payload must be positive."
        )

    if not payload[stego].le(1).all():
        raise ValueError(
            "Unexpected image payload above 1 bpp."
        )

    cover_methods = (
        df.loc[cover, "embed_method"]
        .str.lower()
    )

    if not cover_methods.isin(
        ["", "none"]
    ).all():
        raise ValueError(
            "Cover samples cannot have an embedding method."
        )

    methods = (
        df.loc[stego, "embed_method"]
        .str.upper()
    )

    if not methods.isin(VALID_METHODS).all():
        raise ValueError(
            "Unexpected image embedding method."
        )

    if not df.loc[
        stego, "payload_unit"
    ].str.lower().eq("bpp").all():
        raise ValueError(
            "Image payload unit must be bpp."
        )

    for col in ["height", "width"]:

        dimensions = pd.to_numeric(
            df[col],
            errors="coerce",
        )

        if not dimensions.eq(256).all():
            raise ValueError(
                f"Expected 256 pixels in {col}."
            )

    if not df["format"].str.lower().str.lstrip(
        "."
    ).eq("pgm").all():
        raise ValueError(
            "Expected PGM image format."
        )

    # Each cover_id must belong to one group.
    cover_groups = (
        df.groupby("cover_id")["group_id"]
        .nunique()
    )

    if cover_groups.gt(1).any():
        raise ValueError(
            "A cover_id belongs to multiple groups."
        )


# ==========================================
# 5. MERGE METADATA AND SPLITS
# ==========================================

def adapt_metadata(metadata_path, splits_path):

    metadata = read_csv_checked(
        metadata_path,
        METADATA_COLUMNS,
    )

    splits = read_csv_checked(
        splits_path,
        SPLIT_COLUMNS,
    )

    # Select image modality only.
    metadata = metadata[
        metadata["modality"].eq("image")
    ].copy()

    splits = splits[
        splits["modality"].eq("image")
    ].copy()

    validate_image_metadata(metadata)

    if not splits["split"].isin(
        VALID_SPLITS
    ).all():
        raise ValueError(
            "Invalid split values."
        )

    metadata_ids = set(metadata["sample_id"])
    split_ids = set(splits["sample_id"])

    missing_ids = metadata_ids - split_ids
    extra_ids = split_ids - metadata_ids

    if missing_ids:
        raise ValueError(
            "Missing split assignments: "
            f"{sorted(missing_ids)[:10]}"
        )

    if extra_ids:
        raise ValueError(
            "Unexpected image IDs in splits: "
            f"{sorted(extra_ids)[:10]}"
        )

    split_info = splits[
        [
            "sample_id",
            "group_id",
            "modality",
            "split",
        ]
    ].rename(columns={
        "group_id": "split_group_id",
        "modality": "split_modality",
    })

    merged = metadata.merge(
        split_info,
        on="sample_id",
        how="left",
        validate="one_to_one",
        sort=False,
    )

    if not merged["group_id"].eq(
        merged["split_group_id"]
    ).all():
        raise ValueError(
            "group_id mismatch between metadata and splits."
        )

    if not merged["modality"].eq(
        merged["split_modality"]
    ).all():
        raise ValueError(
            "Modality mismatch."
        )

    merged = merged.drop(columns=[
        "split_group_id",
        "split_modality",
    ])

    # Prevent group leakage.
    group_splits = (
        merged.groupby("group_id")["split"]
        .nunique()
    )

    if group_splits.gt(1).any():
        raise ValueError(
            "Data leakage detected across groups."
        )

    # Additional check using cover_id.
    cover_splits = (
        merged.groupby("cover_id")["split"]
        .nunique()
    )

    if cover_splits.gt(1).any():
        raise ValueError(
            "Data leakage detected across cover_id."
        )

    # Require both classes in every split.
    for split in ["train", "val", "test"]:

        subset = merged[
            merged["split"].eq(split)
        ]

        if set(subset["label"]) != {"0", "1"}:
            raise ValueError(
                f"Split {split} must contain "
                "both Cover and Stego."
            )

    return merged


# ==========================================
# 6. CONVERT TO IMAGE ML FORMAT
# ==========================================

def convert_to_image_ml(df):

    result = df.copy()

    result["file"] = result[
        "file_path"
    ].map(normalize_file_path)

    if result["file"].duplicated().any():
        raise ValueError(
            "Duplicate normalized image paths."
        )

    cover = result["label"].eq("0")
    stego = result["label"].eq("1")

    # Preserve original embedding information.
    result["original_embed_method"] = (
        result["embed_method"]
    )

    result["original_payload"] = (
        result["payload"]
    )

    # Existing Image ML pipeline requires
    # empty embedding fields for Cover.
    result.loc[cover, "embed_method"] = ""
    result.loc[cover, "payload"] = ""

    result.loc[stego, "embed_method"] = (
        result.loc[stego, "embed_method"]
        .str.upper()
    )

    required_columns = [
        "file",
        "modality",
        "label",
        "group_id",
        "source",
        "embed_method",
        "payload",
        "split",
    ]

    extra_columns = [
        col for col in result.columns
        if col not in required_columns
    ]

    return result[
        required_columns + extra_columns
    ].reset_index(drop=True)


# ==========================================
# 7. PRINT DATASET SUMMARY
# ==========================================

def print_summary(df):

    print("\n--- DATASET SUMMARY ---")

    print("Total images:", len(df))

    print(
        "Cover:",
        df["label"].astype(str).eq("0").sum(),
    )

    print(
        "Stego:",
        df["label"].astype(str).eq("1").sum(),
    )

    print(
        "Unique groups:",
        df["group_id"].nunique(),
    )

    print("\nSplit distribution:")

    distribution = pd.crosstab(
        df["split"],
        df["label"],
    )

    print(distribution.to_string())

    print("\nEmbedding methods:")

    methods = df[
        "embed_method"
    ].replace("", "Cover")

    print(
        methods.value_counts().to_string()
    )

    print("\nData leakage: NOT DETECTED")


# ==========================================
# 8. MAIN PIPELINE
# ==========================================

def main():

    parser = argparse.ArgumentParser(
        description="Image ML Metadata Adapter"
    )

    parser.add_argument(
        "--metadata",
        type=Path,
        default=DEFAULT_METADATA,
    )

    parser.add_argument(
        "--splits",
        type=Path,
        default=DEFAULT_SPLITS,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
    )

    args = parser.parse_args()

    print("=" * 50)
    print("STEGADETECT - IMAGE ML METADATA ADAPTER")
    print("=" * 50)

    output_path = args.output.resolve()

    input_paths = {
        args.metadata.resolve(),
        args.splits.resolve(),
    }

    if output_path in input_paths:
        raise ValueError(
            "Output cannot overwrite source metadata."
        )

    if args.output.exists() and not args.overwrite:
        raise FileExistsError(
            f"Output already exists: {args.output}"
        )

    merged = adapt_metadata(
        args.metadata,
        args.splits,
    )

    converted = convert_to_image_ml(merged)

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Validate with the existing SPAM pipeline
    # before publishing the converted metadata.
    temporary_path = args.output.with_name(
        args.output.name + ".tmp"
    )

    if temporary_path.exists():
        raise FileExistsError(
            f"Temporary file exists: {temporary_path}"
        )

    try:

        converted.to_csv(
            temporary_path,
            index=False,
            encoding="utf-8",
        )

        validated = load_metadata(
            temporary_path
        )

        temporary_path.replace(args.output)

    finally:

        if temporary_path.exists():
            temporary_path.unlink()

    print_summary(validated)

    print("\nOutput:", args.output)
    print("STATUS: SUCCESS")


if __name__ == "__main__":
    main() 