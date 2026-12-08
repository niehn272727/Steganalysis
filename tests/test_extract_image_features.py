
import numpy as np
import pandas as pd
import pytest

from PIL import Image
import features.extract_image_features as pipeline

from features.extract_image_features import (
    load_metadata,
    resolve_image_path,
    extract_features,
    build_statistics,
    save_outputs,
)


def valid_row():
    return {
        "file": "raw/image_ml_sample/camera.png",
        "modality": "image",
        "label": "0",
        "group_id": "sample_001",
        "source": "scikit-image",
        "embed_method": "",
        "payload": "",
        "split": "train",
    }


def write_metadata(tmp_path, rows):
    path = tmp_path / "metadata.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_valid_metadata(tmp_path):
    path = write_metadata(tmp_path, [valid_row()])
    df = load_metadata(path)

    assert len(df) == 1
    assert df.iloc[0]["label"] == 0
    assert df.iloc[0]["split"] == "train"


def test_missing_metadata(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_metadata(tmp_path / "missing.csv")


def test_missing_column(tmp_path):
    row = valid_row()
    del row["group_id"]

    path = write_metadata(tmp_path, [row])

    with pytest.raises(ValueError, match="Missing"):
        load_metadata(path)


def test_invalid_label(tmp_path):
    row = valid_row()
    row["label"] = "2"

    path = write_metadata(tmp_path, [row])

    with pytest.raises(ValueError, match="Labels"):
        load_metadata(path)


def test_invalid_modality(tmp_path):
    row = valid_row()
    row["modality"] = "audio"

    path = write_metadata(tmp_path, [row])

    with pytest.raises(ValueError, match="image"):
        load_metadata(path)


def test_invalid_split(tmp_path):
    row = valid_row()
    row["split"] = "unknown"

    path = write_metadata(tmp_path, [row])

    with pytest.raises(ValueError, match="split"):
        load_metadata(path)


def test_duplicate_files(tmp_path):
    row = valid_row()
    path = write_metadata(tmp_path, [row, row])

    with pytest.raises(ValueError, match="Duplicate"):
        load_metadata(path)


def test_group_leakage(tmp_path):
    cover = valid_row()

    stego = valid_row()
    stego["file"] = "raw/sample_stego.png"
    stego["label"] = "1"
    stego["embed_method"] = "LSB"
    stego["payload"] = "0.4"
    stego["split"] = "test"

    path = write_metadata(tmp_path, [cover, stego])

    with pytest.raises(ValueError, match="Data leakage"):
        load_metadata(path)


def test_missing_stego_information(tmp_path):
    row = valid_row()
    row["label"] = "1"

    path = write_metadata(tmp_path, [row])

    with pytest.raises(ValueError, match="Stego"):
        load_metadata(path)


def test_invalid_cover_information(tmp_path):
    row = valid_row()
    row["payload"] = "0.4"

    path = write_metadata(tmp_path, [row])

    with pytest.raises(ValueError, match="Cover"):
        load_metadata(path)


def test_missing_image():
    with pytest.raises(FileNotFoundError):
        resolve_image_path("raw/nonexistent.png")


def test_path_outside_data():
    with pytest.raises(ValueError, match="outside"):
        resolve_image_path("../outside.png")


def test_full_extraction_pipeline(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"

    monkeypatch.setattr(pipeline, "DATA_DIR", data_dir)

    image_path = data_dir / valid_row()["file"]
    image_path.parent.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(42)
    image = rng.integers(
        0, 256, size=(64, 64), dtype=np.uint8
    )

    Image.fromarray(image).save(image_path)

    path = write_metadata(tmp_path, [valid_row()])
    df = load_metadata(path) 

    matrix, times, total_time = extract_features(df)

    assert matrix.shape == (1, 686)
    assert matrix.dtype == np.float32
    assert np.isfinite(matrix).all()
    assert np.isclose(matrix.sum(), 2.0)

    stats = build_statistics(
        df, matrix, times, total_time
    )

    output_dir = tmp_path / "output"

    save_outputs(
        output_dir, df, matrix, stats
    )

    assert (output_dir / "spam_features.npy").is_file()
    assert (output_dir / "spam_metadata.csv").is_file()
    assert (
        output_dir / "spam_extraction_stats.json"
    ).is_file()

    saved_matrix = np.load(
        output_dir / "spam_features.npy"
    )

    np.testing.assert_array_equal(
        matrix, saved_matrix
    )

    saved_metadata = pd.read_csv(
        output_dir / "spam_metadata.csv"
    )

    assert len(saved_metadata) == len(matrix)
    assert saved_metadata["file"].tolist() == df["file"].tolist()
    assert saved_metadata["label"].tolist() == df["label"].tolist()
