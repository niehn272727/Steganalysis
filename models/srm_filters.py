"""30 bo loc thong cao SRM (5x5) co dinh cho mang Yedroudj-Net.

Gom 30 ma tran co tong bang 0 de loc bo noi dung anh (mau sac, canh lon),
chi giu lai nhieu phan du rat nho do an ma tao ra:
- 8 bo loc bac 1 (huong E, W, S, N, SE, NW, SW, NE)
- 4 bo loc bac 2 (truc ngang, doc, 2 duong cheo)
- 8 bo loc bac 3 (8 huong)
- 1 bo loc SQUARE 3x3 (KB) + 1 bo loc SQUARE 5x5 (KV)
- 4 bo loc EDGE 3x3 + 4 bo loc EDGE 5x5 (4 huong xoay)
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch


def _build_30_srm_kernels() -> Tuple[List[np.ndarray], List[float]]:
    """Tao dung 30 kernel SRM 5x5 va he so chia tam c tuong ung."""
    kernels: List[np.ndarray] = []
    scales: List[float] = []

    dirs_8 = [
        (0, 1), (0, -1), (1, 0), (-1, 0),
        (1, 1), (-1, -1), (1, -1), (-1, 1),
    ]

    # 1. Bo loc bac 1 (8 huong): hieu giua pixel lan can va pixel tam
    for dr, dc in dirs_8:
        k = np.zeros((5, 5), dtype=np.float32)
        k[2, 2] = -1.0
        k[2 + dr, 2 + dc] = 1.0
        kernels.append(k)
        scales.append(1.0)

    # 2. Bo loc bac 2 (4 truc): X[-d] - 2*X[0] + X[+d]
    for dr, dc in [(0, 1), (1, 0), (1, 1), (1, -1)]:
        k = np.zeros((5, 5), dtype=np.float32)
        k[2, 2] = -2.0
        k[2 + dr, 2 + dc] = 1.0
        k[2 - dr, 2 - dc] = 1.0
        kernels.append(k)
        scales.append(2.0)

    # 3. Bo loc bac 3 (8 huong): X[-d] - 3*X[0] + 3*X[+d] - X[+2d]
    for dr, dc in dirs_8:
        k = np.zeros((5, 5), dtype=np.float32)
        k[2 - dr, 2 - dc] = 1.0
        k[2, 2] = -3.0
        k[2 + dr, 2 + dc] = 3.0
        k[2 + 2 * dr, 2 + 2 * dc] = -1.0
        kernels.append(k)
        scales.append(3.0)

    # 4. SQUARE 3x3 (KB)
    kernels.append(np.array([
        [0, 0, 0, 0, 0],
        [0, -1, 2, -1, 0],
        [0, 2, -4, 2, 0],
        [0, -1, 2, -1, 0],
        [0, 0, 0, 0, 0],
    ], dtype=np.float32))
    scales.append(4.0)

    # 5. SQUARE 5x5 (KV)
    kernels.append(np.array([
        [-1, 2, -2, 2, -1],
        [2, -6, 8, -6, 2],
        [-2, 8, -12, 8, -2],
        [2, -6, 8, -6, 2],
        [-1, 2, -2, 2, -1],
    ], dtype=np.float32))
    scales.append(12.0)

    # 6. EDGE 3x3 (xoay 4 goc)
    e3a = np.array([
        [0, 0, 0, 0, 0],
        [0, -1, 2, -1, 0],
        [0, 2, -4, 2, 0],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
    ], dtype=np.float32)
    for rot_k in range(4):
        kernels.append(np.rot90(e3a, k=rot_k).copy())
        scales.append(4.0)

    # 7. EDGE 5x5 (xoay 4 goc)
    e5a = np.array([
        [-1, 2, -2, 2, -1],
        [2, -6, 8, -6, 2],
        [-2, 8, -12, 8, -2],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
    ], dtype=np.float32)
    for rot_k in range(4):
        kernels.append(np.rot90(e5a, k=rot_k).copy())
        scales.append(12.0)

    return kernels, scales


def get_srm_kernels(normalize: bool = False) -> np.ndarray:
    """Tra ve mang numpy 30 bo loc SRM shape (30, 1, 5, 5), dtype float32.

    Mac dinh normalize=False theo dung bai bao goc Yedroudj-Net (ICASSP 2018).
    """
    kernels, scales = _build_30_srm_kernels()
    if normalize:
        kernels = [k / s for k, s in zip(kernels, scales)]
    return np.stack(kernels, axis=0)[:, np.newaxis, :, :].astype(np.float32)


def get_srm_kernels_tensor(normalize: bool = False) -> torch.Tensor:
    """Tra ve 30 bo loc SRM dang torch.Tensor shape (30, 1, 5, 5)."""
    return torch.from_numpy(get_srm_kernels(normalize=normalize))


def verify_srm_kernels(kernels: Optional[np.ndarray] = None, atol: float = 1e-6) -> Dict[str, object]:
    """Kiem tra nhanh: du 30 bo loc, dung shape (30, 1, 5, 5), tong moi kernel = 0."""
    if kernels is None:
        kernels = get_srm_kernels(normalize=False)

    assert kernels.shape == (30, 1, 5, 5), f"Sai shape: {kernels.shape}"
    assert kernels.dtype == np.float32, f"Sai dtype: {kernels.dtype}"

    sums = kernels.sum(axis=(1, 2, 3))
    max_abs_sum = float(np.max(np.abs(sums)))
    assert np.allclose(sums, 0.0, atol=atol), f"Co bo loc co tong != 0 (max={max_abs_sum})"

    l1_norms = np.abs(kernels).sum(axis=(1, 2, 3))
    assert np.all(l1_norms > 0.0), "Co bo loc toan so 0"

    unique_count = len({tuple(np.round(row, 6)) for row in kernels.reshape(30, -1)})
    assert unique_count == 30, f"Chi co {unique_count}/30 bo loc khac nhau"

    return {"shape": kernels.shape, "max_abs_sum": max_abs_sum, "unique_count": unique_count}


if __name__ == "__main__":
    print("[SRM Check]", verify_srm_kernels())
