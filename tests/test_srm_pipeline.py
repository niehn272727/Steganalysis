"""
StegaDetect - Full SRM pipeline integration tests.

Algorithm reference:
    Fridrich, J., & Kodovsky, J. (2012).
    Rich Models for Steganalysis of Digital Images.
    DOI: 10.1109/TIFS.2012.2190402

Reference implementation:
    https://github.com/uibk-uncover/sealwatch

These tests validate the project integration pipeline,
not the detection accuracy of the SRM algorithm.
"""

import json
import sys

import numpy as np
import pandas as pd
import pytest

from PIL import Image

from features import extract_image_features as pipeline
from features.srm import (
    NUM_FEATURES,
    extract_srm_from_file,
)


# ==========================================
# 1. TEST DATA
# ==========================================

@pytest.fixture
def sample_dataset(tmp_path, monkeypatch):

    data_dir = tmp_path / "data"
    image_dir = data_dir / "raw"

    image_dir.mkdir(parents=True)

    monkeypatch.setattr(
        pipeline,
        "DATA_DIR",
        data_dir,
    )

    rng = np.random.default_rng(42)

    rows = []

    for index in range(2):

        filename = f"sample_{index}.pgm"

        image = rng.integers(
            0,
            256,
            size=(256, 256),
            dtype=np.uint8,
        )

        Image.fromarray(image).save(
            image_dir / filename
        )

        rows.append({
            "file": f"raw/{filename}",
            "modality": "image",
            "label": 0,
            "group_id": f"group_{index}",
            "source": "synthetic-unit-test",
            "embed_method": "",
            "payload": "",
            "split": "train",
        })

    metadata_path = data_dir / "metadata.csv"

    pd.DataFrame(rows).to_csv(
        metadata_path,
        index=False,
    )

    df = pipeline.load_metadata(
        metadata_path
    )

    return df, metadata_path, data_dir


# ==========================================
# 2. FEATURE SELECTION
# ==========================================

def test_select_srm_extractor():

    spec = pipeline.get_feature_spec("srm")

    assert spec["name"] == "Full SRM"
    assert spec["dimension"] == 34671
    assert spec["extract"] is extract_srm_from_file


def test_spam_remains_default():

    spec = pipeline.get_feature_spec()

    assert spec["name"] == "SPAM-686"
    assert spec["dimension"] == 686

    assert spec["parameters"]["threshold_T"] == 3


def test_reject_unsupported_extractor():

    with pytest.raises(
        ValueError,
        match="Unsupported feature extractor",
    ):
        pipeline.get_feature_spec("unknown")


# ==========================================
# 3. FEATURE EXTRACTION
# ==========================================

def test_srm_feature_matrix(sample_dataset):

    df, _, _ = sample_dataset

    matrix, times, total_time = (
        pipeline.extract_features(
            df,
            feature_extractor="srm",
        )
    )

    assert matrix.shape == (2, NUM_FEATURES)
    assert matrix.dtype == np.float32
    assert np.isfinite(matrix).all()

    assert len(times) == len(df)
    assert all(t >= 0 for t in times)
    assert total_time >= 0


def test_srm_preserves_sample_order(
    sample_dataset,
):

    df, _, data_dir = sample_dataset

    original_df = df.copy(deep=True)

    matrix, _, _ = pipeline.extract_features(
        df,
        feature_extractor="srm",
    )

    for index, row in df.iterrows():

        reference = extract_srm_from_file(
            data_dir / row["file"]
        )

        np.testing.assert_array_equal(
            matrix[index],
            reference,
        )

    pd.testing.assert_frame_equal(
        df,
        original_df,
    )


# ==========================================
# 4. EXTRACTION STATISTICS
# ==========================================

def test_srm_extraction_statistics(
    sample_dataset,
):

    df, _, _ = sample_dataset

    matrix, times, total_time = (
        pipeline.extract_features(
            df,
            feature_extractor="srm",
        )
    )

    stats = pipeline.build_statistics(
        df,
        matrix,
        times,
        total_time,
        feature_extractor="srm",
    )

    assert stats["feature_extractor"] == "Full SRM"
    assert stats["backend"] == "Sealwatch"
    assert stats["feature_dimension"] == 34671
    assert stats["num_submodels"] == 106
    assert stats["directional"] is True

    assert stats["qs"] == [
        [1, 2],
        [1, 1.5, 2],
        [1, 1.5, 2],
        [1, 1.5, 2],
        [1, 1.5, 2],
    ]

    assert stats["total_images"] == 2
    assert stats["feature_matrix_shape"] == [2, 34671]
    assert stats["feature_dtype"] == "float32"
    assert stats["feature_storage_bytes"] == matrix.nbytes
    assert stats["all_features_finite"] is True
    assert stats["group_leakage_detected"] is False

    assert stats["split_counts"] == {
        "train": 2,
        "val": 0,
        "test": 0,
    }

    assert "threshold_T" not in stats


# ==========================================
# 5. OUTPUT FILES
# ==========================================

def test_srm_save_outputs(
    sample_dataset,
    tmp_path,
):

    df, _, _ = sample_dataset

    matrix, times, total_time = (
        pipeline.extract_features(
            df,
            feature_extractor="srm",
        )
    )

    stats = pipeline.build_statistics(
        df,
        matrix,
        times,
        total_time,
        feature_extractor="srm",
    )

    output_dir = tmp_path / "srm_output"

    pipeline.save_outputs(
        output_dir,
        df,
        matrix,
        stats,
        feature_extractor="srm",
    )

    expected_files = {
        "srm_features.npy",
        "srm_metadata.csv",
        "srm_extraction_stats.json",
    }

    assert {
        p.name for p in output_dir.iterdir()
    } == expected_files

    saved_matrix = np.load(
        output_dir / "srm_features.npy",
        allow_pickle=False,
    )

    np.testing.assert_array_equal(
        matrix,
        saved_matrix,
    )

    saved_metadata = pipeline.load_metadata(
        output_dir / "srm_metadata.csv"
    )

    pd.testing.assert_frame_equal(
        df,
        saved_metadata,
    )

    saved_stats = json.loads(
        (
            output_dir /
            "srm_extraction_stats.json"
        ).read_text(encoding="utf-8")
    )

    assert saved_stats == stats


def test_srm_does_not_overwrite_spam(
    sample_dataset,
    tmp_path,
):

    df, _, _ = sample_dataset

    output_dir = tmp_path / "shared_output"
    output_dir.mkdir()

    original_files = {}

    for name in pipeline.get_output_names("spam"):

        path = output_dir / name

        content = b"original-spam-output"

        path.write_bytes(content)

        original_files[path] = content

    matrix, times, total_time = (
        pipeline.extract_features(
            df,
            feature_extractor="srm",
        )
    )

    stats = pipeline.build_statistics(
        df,
        matrix,
        times,
        total_time,
        feature_extractor="srm",
    )

    pipeline.save_outputs(
        output_dir,
        df,
        matrix,
        stats,
        feature_extractor="srm",
    )

    for path, original_content in original_files.items():

        assert path.read_bytes() == original_content

    for name in pipeline.get_output_names("srm"):

        assert (output_dir / name).is_file()


# ==========================================
# 6. ERROR HANDLING
# ==========================================

def test_srm_pipeline_extraction_failure(
    sample_dataset,
    monkeypatch,
):

    df, _, _ = sample_dataset

    def failing_extractor(file_path):

        raise ValueError(
            "Simulated extraction failure"
        )

    monkeypatch.setattr(
        pipeline,
        "extract_srm_from_file",
        failing_extractor,
    )

    with pytest.raises(
        RuntimeError,
        match="Extraction failed at row 0",
    ):
        pipeline.extract_features(
            df,
            feature_extractor="srm",
        )


# ==========================================
# 7. CLI INTEGRATION
# ==========================================

def test_srm_cli_integration(
    sample_dataset,
    tmp_path,
    monkeypatch,
    capsys,
):

    df, metadata_path, _ = sample_dataset

    output_dir = tmp_path / "cli_output"

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "extract_image_features.py",
            "--metadata",
            str(metadata_path),
            "--output",
            str(output_dir),
            "--feature-extractor",
            "srm",
        ],
    )

    pipeline.main()

    output = capsys.readouterr().out

    assert "Full SRM" in output
    assert "STATUS: SUCCESS" in output

    matrix = np.load(
        output_dir / "srm_features.npy",
        allow_pickle=False,
    )

    assert matrix.shape == (
        len(df),
        NUM_FEATURES,
    )

    assert matrix.dtype == np.float32

    assert (
        output_dir / "srm_metadata.csv"
    ).is_file()

    assert (
        output_dir / "srm_extraction_stats.json"
    ).is_file()

    # Existing SRM outputs must not be replaced
    # unless --overwrite is explicitly provided.
    with pytest.raises(FileExistsError):

        pipeline.main()