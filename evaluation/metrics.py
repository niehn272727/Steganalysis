"""Module danh gia dung chung cho moi mo hinh StegaDetect.

Quy uoc: nhan Cover = 0, Stego = 1. Moi mo hinh tra ve xac suat Stego (y_score).
Nguong phan loai phai duoc chon tren tap Validation, KHONG chon tren tap Test.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def predict_labels(y_score: Sequence[float], threshold: float = 0.5) -> np.ndarray:
    """Chuyen xac suat Stego thanh nhan 0/1 theo nguong."""
    return (np.asarray(y_score, dtype=float) >= threshold).astype(int)


def evaluate_binary(
    y_true: Sequence[int],
    y_score: Sequence[float],
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Tinh Accuracy, Precision, Recall, F1, ROC-AUC va confusion matrix."""
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    if y_true.shape != y_score.shape:
        raise ValueError("y_true va y_score phai cung kich thuoc")
    if not set(np.unique(y_true)).issubset({0, 1}):
        raise ValueError("Nhan chi duoc la 0 (Cover) hoac 1 (Stego)")

    y_pred = predict_labels(y_score, threshold)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    auc = (
        roc_auc_score(y_true, y_score) if len(np.unique(y_true)) == 2 else float("nan")
    )
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": auc,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "threshold": threshold,
    }


def choose_threshold_on_validation(
    y_val: Sequence[int], score_val: Sequence[float]
) -> float:
    """Chon nguong toi uu F1 tren tap Validation (khong dung tap Test)."""
    precision, recall, thresholds = precision_recall_curve(y_val, score_val)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    best = int(np.argmax(f1[:-1])) if len(thresholds) else 0
    return float(thresholds[best]) if len(thresholds) else 0.5


def roc_points(y_true: Sequence[int], y_score: Sequence[float]):
    """Tra ve (fpr, tpr, thresholds) de ve ROC curve."""
    return roc_curve(y_true, y_score)


def results_table(results: Dict[str, Dict[str, float]]):
    """Gop ket qua nhieu mo hinh thanh DataFrame de benchmark."""
    import pandas as pd

    return pd.DataFrame(results).T[
        ["accuracy", "precision", "recall", "f1", "roc_auc", "tn", "fp", "fn", "tp"]
    ]
