"""Unit test cho nhanh Image CNN (chay offline, khong can tai bo Zenodo).

Chay kiem tra: pytest tests/test_image_cnn.py -q
"""
from __future__ import annotations

import json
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
    balance_train_dataframe,
    load_and_merge_metadata,
    paired_collate_fn,
)
from models.predict_image_cnn import ImageCNNDetector
from models.srm_filters import get_srm_kernels, verify_srm_kernels
from models.summarize_image_cnn_optimization import summarize_optimization_runs
from models.train_image_cnn import (
    choose_threshold_balanced_accuracy,
    compute_class_weights,
    compute_full_metrics,
    resolve_sampler_mode,
    select_threshold,
)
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


def test_balance_train_dataframe_e1(tmp_path: Path) -> None:
    meta_csv, splits_csv = _build_dummy_dataset(tmp_path, n_groups=8)
    df_all = load_and_merge_metadata(meta_csv, splits_csv, embed_method="ALL", data_root=tmp_path)
    train_df = df_all[df_all["split"] == "train"].copy()
    assert len(train_df) == 18  # 6 nhom train * 3 anh (1:2)

    bal_1 = balance_train_dataframe(train_df, seed=42)
    bal_2 = balance_train_dataframe(train_df, seed=42)
    assert bal_1["sample_id"].tolist() == bal_2["sample_id"].tolist()  # Co dinh theo seed
    assert len(bal_1) == 12  # 6 Cover + 6 Stego (1:1)
    assert int((bal_1["label"] == 0).sum()) == 6
    assert int((bal_1["label"] == 1).sum()) == 6
    stego_counts = bal_1[bal_1["label"] == 1]["embed_method_norm"].value_counts().to_dict()
    assert stego_counts == {"WOW": 3, "S-UNIWARD": 3}

    with pytest.raises(ValueError, match="split='train'"):
        balance_train_dataframe(df_all, seed=42)


def test_single_image_train_dataset_augment(tmp_path: Path) -> None:
    meta_csv, splits_csv = _build_dummy_dataset(tmp_path, n_groups=6)
    df_all = load_and_merge_metadata(meta_csv, splits_csv, embed_method="ALL", data_root=tmp_path)

    train_ds = SingleImageStegoDataset(df_all, split="train", augment=True, return_meta=False)
    assert len(train_ds) == 12  # 4 Cover + 8 Stego (khong lap Cover)
    images, labels = next(iter(DataLoader(train_ds, batch_size=6, shuffle=True)))
    assert images.shape == (6, 1, 256, 256)
    assert float(images.max()) > 1.0  # Giu nguyen thang [0, 255]
    assert set(labels.tolist()).issubset({0, 1})


def test_sampler_and_weight_guards() -> None:
    assert resolve_sampler_mode("baseline", "auto") == "standard"
    assert resolve_sampler_mode("balanced", "auto") == "standard"
    assert resolve_sampler_mode("weighted", "auto") == "standard"
    assert resolve_sampler_mode("paired_baseline", "auto") == "paired"

    # Chan ket hop Paired (1:1) + Weighted Loss thieu doi chung
    with pytest.raises(ValueError, match="Khong duoc ket hop"):
        resolve_sampler_mode("weighted", "paired")

    assert compute_class_weights(7000, 14000, "baseline") is None
    assert compute_class_weights(7000, 7000, "balanced") is None
    assert compute_class_weights(7000, 14000, "weighted") == [1.0, pytest.approx(0.5)]


def test_threshold_balanced_accuracy_and_full_metrics() -> None:
    # Tap lech 1:2 (10 Cover, 20 Stego): nguong F1 thuong keo thap gay FPR cao, BA chon nguong cao hon
    y_val = np.array([0] * 10 + [1] * 20, dtype=int)
    scores = np.array(
        [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.55, 0.65]
        + [0.28, 0.32, 0.42, 0.48, 0.52, 0.58, 0.62, 0.66, 0.70, 0.72,
           0.75, 0.78, 0.80, 0.82, 0.85, 0.88, 0.90, 0.92, 0.95, 0.98],
        dtype=float,
    )

    thr_f1 = select_threshold(y_val, scores, metric="f1")
    thr_ba = choose_threshold_balanced_accuracy(y_val, scores)
    assert 0.0 <= thr_f1 <= 1.0
    assert 0.0 <= thr_ba <= 1.0

    m_f1 = compute_full_metrics(y_val, scores, thr_f1, threshold_metric="f1")
    m_ba = compute_full_metrics(y_val, scores, thr_ba, threshold_metric="balanced_accuracy")

    for m in (m_f1, m_ba):
        for key in ("accuracy", "precision", "recall", "f1", "roc_auc", "balanced_accuracy", "fpr", "specificity", "fnr", "detection_error"):
            assert key in m
        assert m["fpr"] + m["specificity"] == pytest.approx(1.0)
        assert m["balanced_accuracy"] == pytest.approx(0.5 * (m["recall"] + m["specificity"]))
        assert m["detection_error"] == pytest.approx(1.0 - m["balanced_accuracy"])

    assert m_ba["balanced_accuracy"] >= m_f1["balanced_accuracy"]
    assert m_ba["fpr"] <= m_f1["fpr"]


def test_summarize_optimization_selects_on_validation_only(tmp_path: Path) -> None:
    res_root = tmp_path / "results"
    ckpt_root = tmp_path / "checkpoints"
    export_dir = tmp_path / "best_export"

    # Run A co Val BalAcc cao hon (0.76 vs 0.71) du Test BalAcc thap hon (0.72 vs 0.79)
    # -> He thong bat buoc phai chon Run A (khong nhin Test)
    specs = [
        ("E0_baseline_full", "baseline", 0.71, 0.79, 0.52),
        ("E2_weighted_full", "weighted", 0.76, 0.72, 0.49),
    ]
    for run_name, b_mode, val_ba, test_ba, thr in specs:
        rdir = res_root / run_name
        cdir = ckpt_root / run_name
        rdir.mkdir(parents=True)
        cdir.mkdir(parents=True)

        rows = []
        for split, ba in (("val", val_ba), ("test", test_ba), ("test_Cover_vs_WOW", test_ba), ("test_Cover_vs_S-UNIWARD", test_ba)):
            rows.append({
                "run_name": run_name, "balance_mode": b_mode, "sampler_mode": "standard",
                "threshold_metric": "balanced_accuracy", "split": split, "threshold": thr,
                "accuracy": ba, "precision": 0.80, "recall": ba, "f1": 0.78, "roc_auc": 0.82,
                "balanced_accuracy": ba, "fpr": 1.0 - ba, "specificity": ba, "fnr": 1.0 - ba,
                "detection_error": 1.0 - ba, "tn": 70, "fp": 30, "fn": 20, "tp": 80, "n_samples": 200,
            })
        pd.DataFrame(rows).to_csv(rdir / "threshold_comparison.csv", index=False)
        pd.DataFrame({"label": [0, 0, 1, 1], "score": [0.2, 0.3, 0.7, 0.8]}).to_csv(rdir / "test_predictions.csv", index=False)
        cfg = {
            "run_name": run_name, "balance_mode": b_mode, "sampler_mode": "standard",
            "class_weights": [1.0, 0.5] if b_mode == "weighted" else [1.0, 1.0],
            "dataset_scope": "full", "train_samples": 21000, "train_cover": 7000, "train_stego": 14000,
            "epochs_completed": 10, "best_epoch": 8, "total_train_sec": 120.0, "peak_vram_mb": 1500.0,
            "classification_threshold": thr,
        }
        (rdir / "yedroudj_config.json").write_text(json.dumps(cfg), encoding="utf-8")
        (rdir / "yedroudj_config_ba.json").write_text(json.dumps(cfg), encoding="utf-8")
        (cdir / "best_model.pth").write_bytes(b"dummy-ckpt")

    selection = summarize_optimization_runs(res_root, checkpoint_root=ckpt_root, export_best_dir=export_dir)
    assert selection["run_name"] == "E2_weighted_full"
    assert selection["threshold_metric"] == "balanced_accuracy"
    assert (res_root / "comparison" / "experiment_summary.csv").is_file()
    assert (res_root / "comparison" / "per_method_summary.csv").is_file()
    assert (res_root / "comparison" / "selection.json").is_file()
    assert (export_dir / "best_model.pth").is_file()
    assert (export_dir / "yedroudj_config.json").is_file()
