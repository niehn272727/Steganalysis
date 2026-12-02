"""
StegaDetect - Metadata Adapter Unit Tests
"""

import pandas as pd
import pytest

from features.metadata_adapter import (
    adapt_metadata,
    convert_to_image_ml,
    normalize_file_path,
)

from features.extract_image_features import load_metadata


# ==========================================
# 1. TEST DATA FIXTURE
# ==========================================

@pytest.fixture
def sample_data(tmp_path):

    metadata_rows = []
    split_rows = []

    for index, split in enumerate(
        ["train", "val", "test"],
        start=1,
    ):

        group_id = f"img_{index}"

        for method, label, payload in [
            ("none", 0, 0),
            ("WOW", 1, 0.4),
            ("S-UNIWARD", 1, 0.4),
        ]:

            sample_id = f"{group_id}_{method}"

            metadata_rows.append({
                "sample_id": sample_id,
                "group_id": group_id,
                "cover_id": group_id,
                "modality": "image",
                "label": label,
                "class_name": (
                    "cover" if label == 0 else "stego"
                ),
                "embed_method": method,
                "payload": payload,
                "payload_unit": "bpp",
                "source": "Zenodo-4884116",
                "file_path": (
                    f"data/raw/zenodo/{method}/{index}.pgm"
                ),
                "format": "pgm",
                "height": 256,
                "width": 256,
                "sample_rate": "",
                "duration_s": "",
            })

            split_rows.append({
                "sample_id": sample_id,
                "group_id": group_id,
                "modality": "image",
                "split": split,
            })

    metadata_path = tmp_path / "image_metadata.csv"
    splits_path = tmp_path / "splits.csv"

    pd.DataFrame(metadata_rows).to_csv(
        metadata_path,
        index=False,
    )

    pd.DataFrame(split_rows).to_csv(
        splits_path,
        index=False,
    )

    return metadata_path, splits_path


# ==========================================
# 2. HELPER FUNCTION
# ==========================================

def modify_csv(path, column, value, row=0):

    df = pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False,
    )

    df.loc[row, column] = value

    df.to_csv(path, index=False)


# ==========================================
# 3. VALID METADATA TESTS
# ==========================================

def test_valid_metadata(sample_data):

    metadata, splits = sample_data

    result = adapt_metadata(metadata, splits)

    assert len(result) == 9
    assert result["group_id"].nunique() == 3

    assert set(result["split"]) == {
        "train", "val", "test"
    }


def test_convert_to_image_ml(sample_data):

    metadata, splits = sample_data

    result = convert_to_image_ml(
        adapt_metadata(metadata, splits)
    )

    assert "file" in result.columns
    assert "sample_id" in result.columns

    cover = result[result["label"] == "0"]

    assert cover["embed_method"].eq("").all()
    assert cover["payload"].eq("").all()

    assert cover["original_payload"].astype(
        float
    ).eq(0).all()


def test_pipeline_compatibility(
    sample_data,
    tmp_path,
):

    metadata, splits = sample_data

    result = convert_to_image_ml(
        adapt_metadata(metadata, splits)
    )

    output = tmp_path / "converted.csv"

    result.to_csv(output, index=False)

    validated = load_metadata(output)

    assert len(validated) == 9
    assert set(validated["label"]) == {0, 1}


# ==========================================
# 4. INVALID METADATA TESTS
# ==========================================

def test_missing_column(sample_data):

    metadata, splits = sample_data

    df = pd.read_csv(metadata)

    df = df.drop(columns=["cover_id"])

    df.to_csv(metadata, index=False)

    with pytest.raises(
        ValueError,
        match="Missing columns",
    ):
        adapt_metadata(metadata, splits)


def test_duplicate_sample_id(sample_data):

    metadata, splits = sample_data

    df = pd.read_csv(metadata)

    df.loc[1, "sample_id"] = df.loc[
        0, "sample_id"
    ]

    df.to_csv(metadata, index=False)

    with pytest.raises(
        ValueError,
        match="Duplicate sample_id",
    ):
        adapt_metadata(metadata, splits)


def test_invalid_label(sample_data):

    metadata, splits = sample_data

    modify_csv(metadata, "label", "2")

    with pytest.raises(
        ValueError,
        match="Labels must be",
    ):
        adapt_metadata(metadata, splits)


def test_invalid_class_name(sample_data):

    metadata, splits = sample_data

    modify_csv(
        metadata,
        "class_name",
        "stego",
    )

    with pytest.raises(
        ValueError,
        match="class_name",
    ):
        adapt_metadata(metadata, splits)


def test_invalid_cover_payload(sample_data):

    metadata, splits = sample_data

    modify_csv(metadata, "payload", "0.4")

    with pytest.raises(
        ValueError,
        match="Cover payload",
    ):
        adapt_metadata(metadata, splits)


def test_invalid_stego_payload(sample_data):

    metadata, splits = sample_data

    modify_csv(
        metadata,
        "payload",
        "0",
        row=1,
    )

    with pytest.raises(
        ValueError,
        match="Stego payload",
    ):
        adapt_metadata(metadata, splits)


def test_invalid_embedding_method(sample_data):

    metadata, splits = sample_data

    modify_csv(
        metadata,
        "embed_method",
        "UNKNOWN",
        row=1,
    )

    with pytest.raises(
        ValueError,
        match="Unexpected image embedding method",
    ):
        adapt_metadata(metadata, splits)


def test_invalid_dimensions(sample_data):

    metadata, splits = sample_data

    modify_csv(metadata, "height", "512")

    with pytest.raises(
        ValueError,
        match="Expected 256 pixels",
    ):
        adapt_metadata(metadata, splits)


def test_invalid_format(sample_data):

    metadata, splits = sample_data

    modify_csv(metadata, "format", "jpg")

    with pytest.raises(
        ValueError,
        match="Expected PGM",
    ):
        adapt_metadata(metadata, splits)


# ==========================================
# 5. SPLIT AND DATA LEAKAGE TESTS
# ==========================================

def test_missing_split_assignment(sample_data):

    metadata, splits = sample_data

    df = pd.read_csv(splits)

    df = df.iloc[1:]

    df.to_csv(splits, index=False)

    with pytest.raises(
        ValueError,
        match="Missing split assignments",
    ):
        adapt_metadata(metadata, splits)


def test_invalid_split(sample_data):

    metadata, splits = sample_data

    modify_csv(splits, "split", "unknown")

    with pytest.raises(
        ValueError,
        match="Invalid split",
    ):
        adapt_metadata(metadata, splits)


def test_group_id_mismatch(sample_data):

    metadata, splits = sample_data

    modify_csv(
        splits,
        "group_id",
        "wrong_group",
    )

    with pytest.raises(
        ValueError,
        match="group_id mismatch",
    ):
        adapt_metadata(metadata, splits)


def test_group_data_leakage(sample_data):

    metadata, splits = sample_data

    modify_csv(splits, "split", "test")

    with pytest.raises(
        ValueError,
        match="Data leakage",
    ):
        adapt_metadata(metadata, splits)


def test_missing_class_in_split(sample_data):

    metadata, splits = sample_data

    metadata_df = pd.read_csv(metadata)
    splits_df = pd.read_csv(splits)

    removed_ids = metadata_df.loc[
        (metadata_df["group_id"] == "img_1")
        & (metadata_df["label"] == 1),
        "sample_id",
    ]

    metadata_df = metadata_df[
        ~metadata_df["sample_id"].isin(removed_ids)
    ]

    splits_df = splits_df[
        ~splits_df["sample_id"].isin(removed_ids)
    ]

    metadata_df.to_csv(metadata, index=False)
    splits_df.to_csv(splits, index=False)

    with pytest.raises(
        ValueError,
        match="must contain both Cover and Stego",
    ):
        adapt_metadata(metadata, splits)


# ==========================================
# 6. FILE PATH TESTS
# ==========================================

@pytest.mark.parametrize(
    "original, expected",
    [
        (
            "data/raw/cover/1.pgm",
            "raw/cover/1.pgm",
        ),
        (
            "raw/cover/1.pgm",
            "raw/cover/1.pgm",
        ),
        (
            r"data\raw\cover\1.pgm",
            "raw/cover/1.pgm",
        ),
    ],
)
def test_normalize_valid_path(original, expected):

    assert normalize_file_path(
        original
    ) == expected


@pytest.mark.parametrize(
    "invalid_path",
    [
        "",
        "/home/user/image.pgm",
        "../image.pgm",
        "data/../image.pgm",
        "https://example.com/image.pgm",
        r"C:\images\image.pgm",
    ],
)
def test_invalid_file_path(invalid_path):

    with pytest.raises(ValueError):

        normalize_file_path(invalid_path)


def test_duplicate_normalized_paths(sample_data):

    metadata, splits = sample_data

    df = pd.read_csv(metadata)

    df.loc[1, "file_path"] = df.loc[
        0, "file_path"
    ]

    df.to_csv(metadata, index=False)

    merged = adapt_metadata(metadata, splits)

    with pytest.raises(
        ValueError,
        match="Duplicate normalized image paths",
    ):
        convert_to_image_ml(merged)
        