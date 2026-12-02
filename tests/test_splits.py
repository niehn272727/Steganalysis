"""Kiểm tra chia Train/Val/Test: không rò rỉ dữ liệu, cover/stego cùng tập."""
import os

import pandas as pd
import pytest

from evaluation.splits import check_no_leakage, group_split

META_FILES = ["data/metadata/image_metadata.csv", "data/metadata/audio_metadata.csv"]
SPLITS = "data/metadata/splits.csv"


def test_group_split_no_leakage_synthetic():
    df = pd.DataFrame({"group_id": [f"g{i % 100}" for i in range(400)]})
    out = group_split(df)
    assert check_no_leakage(out)
    assert set(out["split"]) == {"train", "val", "test"}


@pytest.mark.skipif(not os.path.exists(SPLITS), reason="chưa có splits.csv")
def test_real_splits_consistent():
    splits = pd.read_csv(SPLITS)
    metas = pd.concat(
        [pd.read_csv(p, keep_default_na=False) for p in META_FILES if os.path.exists(p)],
        ignore_index=True,
    )
    # splits.csv và metadata khớp nhau 1-1
    assert splits["sample_id"].is_unique
    assert set(splits["sample_id"]) == set(metas["sample_id"])

    df = metas.merge(splits[["sample_id", "split"]], on="sample_id")
    # mỗi group_id (ảnh gốc / người nói) chỉ nằm trong một tập
    assert (df.groupby("group_id")["split"].nunique() == 1).all()
    # cover và mọi stego cùng cover_id nằm cùng một tập
    assert (df.groupby("cover_id")["split"].nunique() == 1).all()
    # mỗi cover_id có đúng 1 cover (label 0) và >= 1 stego (label 1)
    per_cover = df.groupby("cover_id")["label"].agg(["min", "max"])
    assert (per_cover["min"] == 0).all() and (per_cover["max"] == 1).all()
    # ảnh: 3 phiên bản mỗi cover_id; âm thanh: 4 phiên bản mỗi cover_id
    size = df.groupby(["modality", "cover_id"]).size()
    assert (size["image"] == 3).all()
    assert (size["audio"] == 4).all()