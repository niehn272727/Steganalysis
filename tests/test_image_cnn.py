"""Unit test cho nhanh Image CNN (chay offline, khong can tai bo Zenodo).

Chay kiem tra: pytest tests/test_image_cnn.py -q
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader

from evaluation.interface import Prediction, StegoDetector
from models.image_cnn_dataset import (
    PairedImageStegoDataset,
    SingleImageStegoDataset,
    load_and_merge_metadata,
    paired_collate_fn,
)
from models.predict_image_cnn import ImageCNNDetector
from models.srm_filters import get_srm_kernels, verify_srm_kernels
from models.yedroudj_net import YedroudjNet, load_model_checkpoint, save_model_checkpoint


def _save_fake_pgm(path: Path, rng: np.random.Generator, size: int = 256) -> np.ndarray:
    grid = np.outer(np.sin(np.linspace(0, 6, size)), np.cos(np.linspace(0, 6, size))) * 50.0 + 128.0
    arr = np.clip(np.round(grid + rng.integers(-5, 6, size=(size, size))), 0, 255).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path)
    return arr


def _build_dummy_dataset(tmp_path: Path, n_groups: int = 6) -> tuple[Path, Path]:
    rng = np.random.default_rng(123)
    meta_rows, split_rows = [], []
    splits = ["train"] * max(2, n_groups - 2) + ["val", "test"]

    for gid, split in enumerate(splits):
        cid = f"img_{gid:04d}"
        c_rel = Path("data/raw/zenodo/cover/cover") / f"{cid}.pgm"
        cover_arr = _save_fake_pgm(tmp_path / c_rel, rng)
        meta_rows.append({
            "sample_id": f"{cid}_cover", "group_id": cid, "cover_id": cid,
            "modality": "image", "label": 0, "class_name": "cover",
            "embed_method": "none", "payload": 0.0, "file_path": str(c_rel),
        })
        split_rows.append({"sample_id": f"{cid}_cover", "group_id": cid, "modality": "image", "split": split})

        for folder, method in (("Wow/stego", "WOW"), ("Suniward/stego", "S-UNIWARD")):
            delta = rng.choice([-1, 0, 1], size=cover_arr.shape, p=[0.2, 0.6, 0.2])
            stego_arr = np.clip(cover_arr.astype(np.int16) + delta, 0, 255).astype(np.uint8)
            s_rel = Path("data/raw/zenodo") / folder / f"{cid}.pgm"
            (tmp_path / s_rel).parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(stego_arr).save(tmp_path / s_rel)
            sid = f"{cid}_{method.lower()}"
            meta_rows.append({
                "sample_id": sid, "group_id": cid, "cover_id": cid,
                "modality": "image", "label": 1, "class_name": "stego",
                "embed_method": method, "payload": 0.4, "file_path": str(s_rel),
            })
            split_rows.append({"sample_id": sid, "group_id": cid, "modality": "image", "split": split})

    meta_csv, splits_csv = tmp_path / "image_metadata.csv", tmp_path / "splits.csv"
    pd.DataFrame(meta_rows).to_csv(meta_csv, index=False)
    pd.DataFrame(split_rows).to_csv(splits_csv, index=False)
    return meta_csv, splits_csv


def test_srm_filters() -> None:
    for norm in (False, True):
        report = verify_srm_kernels(get_srm_kernels(normalize=norm))
        assert report["shape"] == (30, 1, 5, 5)
        assert report["unique_count"] == 30
        assert report["max_abs_sum"] < 1e-6


def test_yedroudj_net_forward_and_frozen_srm() -> None:
    model = YedroudjNet()
    assert model.srm.weight.requires_grad is False
    x = torch.randint(0, 256, (4, 1, 256, 256), dtype=torch.float32)
    y = torch.tensor([0, 1, 0, 1], dtype=torch.long)
    logits = model(x)
    assert logits.shape == (4, 2)
    torch.nn.functional.cross_entropy(logits, y).backward()
    assert model.srm.weight.grad is None
    assert model.conv1.weight.grad is not None


def test_checkpoint_roundtrip(tmp_path: Path) -> None:
    model = YedroudjNet()
    model.eval()
    ckpt, cfg = tmp_path / "best_model.pth", tmp_path / "yedroudj_config.json"
    save_model_checkpoint(model, ckpt, config={"classification_threshold": 0.42}, config_path=cfg)
    loaded, loaded_cfg = load_model_checkpoint(ckpt, config_path=cfg, device="cpu")
    assert loaded_cfg["classification_threshold"] == pytest.approx(0.42)
    x = torch.randint(0, 256, (2, 1, 256, 256), dtype=torch.float32)
    with torch.no_grad():
        assert torch.allclose(model(x), loaded(x), atol=1e-6)


def test_dataset_pairing_scale_and_leakage_guard(tmp_path: Path) -> None:
    meta_csv, splits_csv = _build_dummy_dataset(tmp_path, n_groups=6)
    df_all = load_and_merge_metadata(meta_csv, splits_csv, embed_method="ALL", data_root=tmp_path)

    train_ds = PairedImageStegoDataset(df_all, split="train", augment=True)
    assert len(train_ds) == 8  # 4 nhom train * 2 thuat toan
    images, labels = next(iter(DataLoader(train_ds, batch_size=4, collate_fn=paired_collate_fn)))
    assert images.shape == (8, 1, 256, 256)
    assert float(images.max()) > 1.0  # Bat buoc giu thang [0, 255]
    assert labels.tolist() == [0, 1, 0, 1, 0, 1, 0, 1]

    val_ds = SingleImageStegoDataset(df_all, split="val")
    assert len(val_ds) == 3  # 1 Cover + 2 Stego (khong lap Cover)

    bad_splits = pd.read_csv(splits_csv)
    bad_splits.loc[0, "split"] = "val"
    bad_csv = tmp_path / "bad_splits.csv"
    bad_splits.to_csv(bad_csv, index=False)
    with pytest.raises(ValueError, match="Data Leakage"):
        load_and_merge_metadata(meta_csv, bad_csv, embed_method="ALL", data_root=tmp_path)


def test_image_cnn_detector_contract(tmp_path: Path) -> None:
    model = YedroudjNet()
    ckpt, cfg = tmp_path / "best_model.pth", tmp_path / "yedroudj_config.json"
    save_model_checkpoint(model, ckpt, config={"model_name": "Yedroudj-Net Test", "classification_threshold": 0.55}, config_path=cfg)

    detector = ImageCNNDetector(model_dir=tmp_path, device="cpu")
    assert isinstance(detector, StegoDetector)
    assert detector.modality == "image"

    img_path = tmp_path / "test.pgm"
    _save_fake_pgm(img_path, np.random.default_rng(7))
    pred = detector.predict(str(img_path))
    assert isinstance(pred, Prediction)
    assert pred.label in (0, 1)
    assert 0.0 <= pred.score <= 1.0
