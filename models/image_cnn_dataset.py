"""Doc metadata/splits va tao Paired Dataset cho Yedroudj-Net.

Nguyen tac bat buoc:
1. Doc anh xam 1 kenh trong thang gia tri [0, 255] (KHONG chia 255.0, KHONG resize).
2. Kiem tra chong Data Leakage bang evaluation.splits.check_no_leakage.
3. Khi train, ghep cap (Cover, Stego) theo cover_id de moi batch luon co 50% Cover - 50% Stego.
4. Khi danh gia (val/test), khong lap lai anh Cover.
"""
from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from evaluation.splits import check_no_leakage

VALID_EMBED_METHODS = ("WOW", "S-UNIWARD", "ALL")


def normalize_embed_method(value: Any) -> str:
    text = str(value or "").strip().upper().replace("_", "-")
    if text in ("", "NONE", "NAN", "COVER"):
        return "COVER"
    if text in ("S-UNIWARD", "SUNIWARD", "S UNIWARD"):
        return "S-UNIWARD"
    return text


def resolve_image_path(file_path: str, data_root: Optional[Union[str, Path]] = None) -> Path:
    """Chuan hoa duong dan file anh de chay duoc tren ca Linux (Colab) va Windows."""
    cleaned = str(file_path).strip().replace("\\", "/")
    candidate = Path(cleaned)
    if candidate.is_absolute() and candidate.exists():
        return candidate
    if data_root is not None:
        rooted = Path(data_root) / candidate
        if rooted.exists():
            return rooted
    if candidate.exists():
        return candidate
    return (Path(data_root) / candidate) if data_root is not None else candidate


def load_grayscale_image_tensor(
    file_path: Union[str, Path],
    expected_size: Optional[Tuple[int, int]] = (256, 256),
) -> torch.Tensor:
    """Doc anh thanh tensor (1, H, W) dtype float32 giu nguyen thang [0, 255]."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Khong tim thay file anh: {path}")

    with Image.open(path) as img:
        if img.mode != "L":
            img = img.convert("L")
        arr = np.asarray(img, dtype=np.float32)

    if expected_size is not None and arr.shape != tuple(expected_size):
        raise ValueError(f"Kich thuoc anh {path} la {arr.shape}, ky vong {expected_size} (khong resize).")

    # Giu nguyen gia tri [0, 255] de khop nguong TLU(3.0) va TLU(2.0) trong Yedroudj-Net
    return torch.from_numpy(np.ascontiguousarray(arr)).unsqueeze(0)


def load_and_merge_metadata(
    metadata_csv: Union[str, Path],
    splits_csv: Union[str, Path],
    embed_method: str = "ALL",
    data_root: Optional[Union[str, Path]] = None,
    verify_no_leakage: bool = True,
) -> pd.DataFrame:
    """Doc image_metadata.csv + splits.csv, kiem tra ro ri du lieu va loc thuat toan nhung."""
    method_norm = normalize_embed_method(embed_method)
    if method_norm not in VALID_EMBED_METHODS:
        raise ValueError(f"embed_method phai thuoc {VALID_EMBED_METHODS}, nhan duoc '{embed_method}'.")

    meta_df = pd.read_csv(metadata_csv, keep_default_na=False)
    splits_df = pd.read_csv(splits_csv, keep_default_na=False)

    if "modality" in meta_df.columns:
        meta_df = meta_df[meta_df["modality"].str.lower() == "image"].copy()
    if "modality" in splits_df.columns:
        splits_df = splits_df[splits_df["modality"].str.lower() == "image"].copy()
    if "split" in meta_df.columns:
        meta_df = meta_df.drop(columns=["split"])

    merged = meta_df.merge(splits_df[["sample_id", "split"]], on="sample_id", how="inner", validate="one_to_one")
    if merged.empty:
        raise ValueError("Khong ghep duoc metadata va splits (kiem tra cot sample_id).")

    merged["split"] = merged["split"].astype(str).str.strip().str.lower()
    merged["label"] = merged["label"].astype(int)
    merged["embed_method_norm"] = merged["embed_method"].apply(normalize_embed_method)

    # Neu dong Cover thieu cover_id thi dung group_id thay the
    if "cover_id" not in merged.columns:
        merged["cover_id"] = merged["group_id"].astype(str)
    else:
        empty_cid = merged["cover_id"].astype(str).str.strip() == ""
        merged.loc[empty_cid, "cover_id"] = merged.loc[empty_cid, "group_id"]
        merged["cover_id"] = merged["cover_id"].astype(str)

    if verify_no_leakage and not check_no_leakage(merged, group_col="group_id"):
        raise ValueError("Phat hien Data Leakage: mot group_id xuat hien o nhieu hon 1 split!")

    if method_norm != "ALL":
        merged = merged[(merged["label"] == 0) | (merged["embed_method_norm"] == method_norm)].copy()

    merged["resolved_path"] = merged["file_path"].apply(lambda p: str(resolve_image_path(p, data_root)))
    return merged.reset_index(drop=True)


def select_group_subset(df: pd.DataFrame, max_groups: Optional[int], seed: int = 42) -> pd.DataFrame:
    """Lay mau co dinh toi da max_groups anh goc (dung khi test 250 hoac 1.000 cap)."""
    if max_groups is None:
        return df.copy()
    groups = sorted(df["group_id"].astype(str).unique().tolist())
    if max_groups >= len(groups):
        return df.copy()
    chosen = set(random.Random(seed).sample(groups, int(max_groups)))
    return df[df["group_id"].astype(str).isin(chosen)].copy().reset_index(drop=True)


def balance_train_dataframe(train_df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Can bang tap Train theo ty le 1:1 (E1 - Balanced Train), giu dai dien WOW/S-UNIWARD.

    Nguyen tac:
    - Chi ap dung tren tap train (khong cham vao val/test).
    - Moi group_id giu 1 anh Cover va chon dung 1 anh Stego (luan phien WOW / S-UNIWARD
      theo seed co dinh), khong nhan ban anh Cover, khong gay Data Leakage.
    """
    if train_df.empty:
        raise ValueError("Tap train bi rong, khong the can bang 1:1.")
    if "split" in train_df.columns:
        bad_splits = set(train_df["split"].astype(str).str.strip().str.lower().unique()) - {"train"}
        if bad_splits:
            raise ValueError(f"balance_train_dataframe chi duoc ap dung cho split='train', nhan duoc: {sorted(bad_splits)}")

    work_df = train_df.reset_index(drop=True)
    if "embed_method_norm" not in work_df.columns:
        work_df["embed_method_norm"] = work_df["embed_method"].apply(normalize_embed_method)

    cover_df = work_df[work_df["label"] == 0]
    stego_df = work_df[work_df["label"] == 1]
    if cover_df.empty or stego_df.empty:
        raise ValueError("Tap train phai co ca Cover (0) va Stego (1) de can bang 1:1.")

    available_methods = sorted(stego_df["embed_method_norm"].unique().tolist())
    if set(available_methods) >= {"WOW", "S-UNIWARD"}:
        preferred_methods = ["WOW", "S-UNIWARD"] + [m for m in available_methods if m not in ("WOW", "S-UNIWARD")]
    else:
        preferred_methods = available_methods

    cover_by_group: Dict[str, int] = {}
    for idx, row in cover_df.iterrows():
        gid = str(row["group_id"])
        if gid not in cover_by_group:
            cover_by_group[gid] = int(idx)

    stego_by_group: Dict[str, Dict[str, List[int]]] = {}
    for idx, row in stego_df.iterrows():
        gid = str(row["group_id"])
        method = str(row["embed_method_norm"])
        stego_by_group.setdefault(gid, {}).setdefault(method, []).append(int(idx))

    groups = sorted(cover_by_group.keys())
    rng = np.random.default_rng(int(seed))
    rng.shuffle(groups)

    selected_indices: List[int] = []
    method_turn = 0
    for gid in groups:
        method_map = stego_by_group.get(gid)
        if not method_map:
            continue
        chosen_stego_idx: Optional[int] = None
        for offset in range(len(preferred_methods)):
            cand_method = preferred_methods[(method_turn + offset) % len(preferred_methods)]
            if cand_method in method_map:
                chosen_stego_idx = method_map[cand_method][0]
                break
        if chosen_stego_idx is None:
            first_method = sorted(method_map.keys())[0]
            chosen_stego_idx = method_map[first_method][0]

        selected_indices.append(cover_by_group[gid])
        selected_indices.append(chosen_stego_idx)
        method_turn += 1

    if not selected_indices:
        raise ValueError("Khong chon duoc cap Cover/Stego nao khi can bang tap train 1:1.")

    balanced = work_df.iloc[sorted(selected_indices)].copy().reset_index(drop=True)
    n_cover = int((balanced["label"] == 0).sum())
    n_stego = int((balanced["label"] == 1).sum())
    if n_cover != n_stego:
        raise RuntimeError(f"Loi can bang E1: n_cover={n_cover} != n_stego={n_stego}")
    return balanced


def _apply_single_d4_augment(img: torch.Tensor) -> torch.Tensor:
    """Xoay/lat ngau nhien khong noi suy (nhom D4) cho 1 anh don."""
    rot_k = random.randint(0, 3)
    if rot_k:
        img = torch.rot90(img, k=rot_k, dims=(1, 2))
    if random.random() < 0.5:
        img = torch.flip(img, dims=(2,))
    return img.contiguous()


def _apply_same_d4_augment(img1: torch.Tensor, img2: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Xoay/lat ngau nhien khong noi suy, ap dung GIONG NHAU cho ca anh Cover va Stego."""
    rot_k = random.randint(0, 3)
    if rot_k:
        img1 = torch.rot90(img1, k=rot_k, dims=(1, 2))
        img2 = torch.rot90(img2, k=rot_k, dims=(1, 2))
    if random.random() < 0.5:
        img1 = torch.flip(img1, dims=(2,))
        img2 = torch.flip(img2, dims=(2,))
    return img1.contiguous(), img2.contiguous()


class PairedImageStegoDataset(Dataset):
    """Dataset cho luc Train: moi phan tu la 1 cap (Cover, Stego) co cung cover_id."""

    def __init__(
        self,
        df: pd.DataFrame,
        split: str = "train",
        max_groups: Optional[int] = None,
        augment: bool = True,
        expected_size: Optional[Tuple[int, int]] = (256, 256),
        seed: int = 42,
    ) -> None:
        super().__init__()
        split_df = select_group_subset(df[df["split"] == split.lower()], max_groups=max_groups, seed=seed)
        self.augment = bool(augment)
        self.expected_size = expected_size
        self.pairs: List[Dict[str, str]] = []

        for cover_id, grp in split_df.groupby("cover_id", sort=True):
            covers = grp[grp["label"] == 0]
            stegos = grp[grp["label"] == 1]
            if covers.empty or stegos.empty:
                continue
            cover_row = covers.iloc[0]
            for _, stego_row in stegos.iterrows():
                self.pairs.append({
                    "cover_id": str(cover_id),
                    "group_id": str(cover_row["group_id"]),
                    "cover_path": str(cover_row["resolved_path"]),
                    "stego_path": str(stego_row["resolved_path"]),
                    "embed_method": str(stego_row["embed_method_norm"]),
                })

        if not self.pairs:
            raise ValueError(f"Khong tao duoc cap Cover/Stego nao cho split='{split}'.")

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        item = self.pairs[idx]
        cover_t = load_grayscale_image_tensor(item["cover_path"], expected_size=self.expected_size)
        stego_t = load_grayscale_image_tensor(item["stego_path"], expected_size=self.expected_size)
        if self.augment:
            cover_t, stego_t = _apply_same_d4_augment(cover_t, stego_t)
        return cover_t, stego_t


def paired_collate_fn(batch: Sequence[Tuple[torch.Tensor, torch.Tensor]]) -> Tuple[torch.Tensor, torch.Tensor]:
    """Gop P cap thanh batch 2*P anh: [Cover_0, Stego_0, Cover_1, Stego_1, ...]."""
    images: List[torch.Tensor] = []
    labels: List[int] = []
    for cover_t, stego_t in batch:
        images.extend([cover_t, stego_t])
        labels.extend([0, 1])
    return torch.stack(images, dim=0), torch.tensor(labels, dtype=torch.long)


class SingleImageStegoDataset(Dataset):
    """Dataset anh don (khong lap Cover).

    - Mac dinh (augment=False, return_meta=True): dung cho Val/Test, tra ve (tensor, label, meta).
    - Khi train E0/E1/E2 voi standard sampler (augment=True, return_meta=False): tra ve (tensor, label).
    """

    def __init__(
        self,
        df: pd.DataFrame,
        split: str = "val",
        max_groups: Optional[int] = None,
        augment: bool = False,
        return_meta: bool = True,
        expected_size: Optional[Tuple[int, int]] = (256, 256),
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.df = select_group_subset(df[df["split"] == split.lower()], max_groups=max_groups, seed=seed)
        if self.df.empty:
            raise ValueError(f"Tap '{split}' bi rong.")
        self.augment = bool(augment)
        self.return_meta = bool(return_meta)
        self.expected_size = expected_size

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        tensor = load_grayscale_image_tensor(row["resolved_path"], expected_size=self.expected_size)
        if self.augment:
            tensor = _apply_single_d4_augment(tensor)
        label = int(row["label"])
        if not self.return_meta:
            return tensor, label
        meta = {
            "sample_id": str(row["sample_id"]),
            "group_id": str(row["group_id"]),
            "embed_method": str(row["embed_method_norm"]),
            "file_path": str(row["file_path"]),
        }
        return tensor, label, meta
