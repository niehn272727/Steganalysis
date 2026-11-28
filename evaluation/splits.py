"""Chia Train/Val/Test theo nhom de tranh Data Leakage.

Moi file Cover va ban Stego tuong ung (cung nguon goc) phai nam cung mot tap.
Voi am thanh, cac doan cat tu cung mot ban ghi cung cung group_id.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def group_split(
    df: pd.DataFrame,
    group_col: str = "group_id",
    ratios=(0.70, 0.15, 0.15),
    seed: int = 42,
) -> pd.DataFrame:
    """Them cot 'split' (train/val/test) vao metadata, chia theo group_id."""
    if abs(sum(ratios) - 1.0) > 1e-9:
        raise ValueError("Tong ty le phai bang 1")
    groups = df[group_col].drop_duplicates().to_numpy().copy()
    rng = np.random.default_rng(seed)
    rng.shuffle(groups)
    n = len(groups)
    n_train = int(round(n * ratios[0]))
    n_val = int(round(n * ratios[1]))
    mapping = {}
    for i, g in enumerate(groups):
        mapping[g] = "train" if i < n_train else ("val" if i < n_train + n_val else "test")
    out = df.copy()
    out["split"] = out[group_col].map(mapping)
    return out


def check_no_leakage(df: pd.DataFrame, group_col: str = "group_id") -> bool:
    """True neu moi group_id chi xuat hien trong dung mot tap."""
    return bool((df.groupby(group_col)["split"].nunique() == 1).all())
