"""Script huan luyen va danh gia Yedroudj-Net (Image Deep Learning - TV3).

Ho tro ca Giai doan 2 (paired_baseline) va Giai doan 3 (E0/E1/E2 chong mat can bang):
- E0 (baseline): Tap Train goc (1:2 tren ALL), standard sampler, CrossEntropy khong trong so.
- E1 (balanced): Can bang Train 1:1 theo seed co dinh (50% WOW / 50% S-UNIWARD), khong lap Cover.
- E2 (weighted): Tap Train goc (1:2 tren ALL), standard sampler, Weighted CrossEntropy [1.0, N_cover/N_stego].
- Lua chon nguong tren Validation theo Balanced Accuracy (giam FPR) va xuat doi chung song song voi nguong F1.

Cac lenh chay thuong dung (Giai doan 3 - Full Dataset):
1. E0 - Baseline (Full 7.000 groups):
   python -m models.train_image_cnn --embed-method ALL --balance-mode baseline --threshold-metric balanced_accuracy --epochs 40 --train-batch-size 32 --run-name E0_baseline_full --output-dir results/image_cnn/optimization
2. E2 - Class Weighting (Full 7.000 groups, weight=[1.0, 0.5]):
   python -m models.train_image_cnn --embed-method ALL --balance-mode weighted --threshold-metric balanced_accuracy --epochs 40 --train-batch-size 32 --run-name E2_weighted_full --output-dir results/image_cnn/optimization
3. E1 - Balanced Train 1:1 (Full 7.000 groups -> 14.000 anh 1:1):
   python -m models.train_image_cnn --embed-method ALL --balance-mode balanced --threshold-metric balanced_accuracy --epochs 40 --train-batch-size 32 --run-name E1_balanced_full --output-dir results/image_cnn/optimization
"""
from __future__ import annotations

import argparse
import json
import random
import shlex
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score, roc_curve
from torch.utils.data import DataLoader

from evaluation.metrics import choose_threshold_on_validation, evaluate_binary, roc_points
from models.image_cnn_dataset import (
    PairedImageStegoDataset,
    SingleImageStegoDataset,
    balance_train_dataframe,
    load_and_merge_metadata,
    paired_collate_fn,
    select_group_subset,
)
from models.yedroudj_net import (
    YedroudjNet,
    create_yedroudj_net,
    load_model_checkpoint,
    save_model_checkpoint,
)

BALANCE_MODES = ("baseline", "balanced", "weighted", "paired_baseline")
SAMPLER_MODES = ("auto", "standard", "paired")
THRESHOLD_METRICS = ("balanced_accuracy", "f1")
CHECKPOINT_METRICS = ("val_auc", "val_loss")


def set_seed(seed: int, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = not deterministic
        torch.backends.cudnn.deterministic = deterministic


def resolve_sampler_mode(
    balance_mode: str,
    sampler_mode: str = "auto",
    allow_combined_correction: bool = False,
) -> str:
    """Chon sampler hop le va chan ket hop Paired (1:1) + Weighted Loss thieu doi chung."""
    if balance_mode not in BALANCE_MODES:
        raise ValueError(f"balance_mode phai thuoc {BALANCE_MODES}, nhan duoc '{balance_mode}'.")
    if sampler_mode not in SAMPLER_MODES:
        raise ValueError(f"sampler_mode phai thuoc {SAMPLER_MODES}, nhan duoc '{sampler_mode}'.")

    resolved = ("paired" if balance_mode == "paired_baseline" else "standard") if sampler_mode == "auto" else sampler_mode

    if balance_mode == "weighted" and resolved == "paired" and not allow_combined_correction:
        raise ValueError(
            "Khong duoc ket hop balance_mode='weighted' voi sampler_mode='paired' khi chua co doi chung "
            "(Paired sampler da can bang 1:1 trong batch, them trong so [1.0, 0.5] se lam lech nguoc 2:1)."
        )
    if balance_mode == "paired_baseline" and resolved != "paired":
        raise ValueError("balance_mode='paired_baseline' bat buoc dung sampler_mode='paired' (hoac 'auto').")
    return resolved


def compute_class_weights(
    n_cover: int,
    n_stego: int,
    balance_mode: str,
    stego_weight_override: Optional[float] = None,
) -> Optional[List[float]]:
    """Tinh vector trong so [w_cover, w_stego] cho CrossEntropyLoss."""
    if balance_mode != "weighted":
        return None
    if n_cover <= 0 or n_stego <= 0:
        raise ValueError(f"So mau train khong hop le de tinh trong so: n_cover={n_cover}, n_stego={n_stego}")
    w_stego = float(stego_weight_override) if stego_weight_override is not None else float(n_cover / n_stego)
    if w_stego <= 0.0:
        raise ValueError(f"stego_weight phai > 0, nhan duoc {w_stego}")
    return [1.0, w_stego]


def choose_threshold_balanced_accuracy(y_val: Sequence[int], score_val: Sequence[float]) -> float:
    """Chon nguong toi da hoa Balanced Accuracy = (TPR + TNR)/2 tren tap Validation.

    Neu nhieu nguong dat cung Balanced Accuracy lon nhat, chon nguong gan 0.5 nhat
    (dong bo voi tieu chi cua TV2 va TV4).
    """
    y_arr = np.asarray(y_val, dtype=int)
    s_arr = np.asarray(score_val, dtype=float)
    if len(np.unique(y_arr)) < 2:
        return 0.5

    fpr, tpr, thresholds = roc_curve(y_arr, s_arr, drop_intermediate=False)
    valid = np.isfinite(thresholds) & (thresholds >= 0.0) & (thresholds <= 1.0)
    if not np.any(valid):
        return 0.5

    valid_thr = thresholds[valid]
    bal_acc = (tpr[valid] + (1.0 - fpr[valid])) / 2.0
    best = np.flatnonzero(np.isclose(bal_acc, bal_acc.max(), rtol=0.0, atol=1e-12))
    idx = best[int(np.argmin(np.abs(valid_thr[best] - 0.5)))]
    return float(valid_thr[idx])


def select_threshold(
    y_val: Sequence[int],
    score_val: Sequence[float],
    metric: str = "balanced_accuracy",
) -> float:
    """Chon nguong phan loai tren tap Validation theo 'balanced_accuracy' hoac 'f1'."""
    if metric == "balanced_accuracy":
        return choose_threshold_balanced_accuracy(y_val, score_val)
    if metric == "f1":
        thr = float(choose_threshold_on_validation(y_val, score_val))
        return float(np.clip(thr, 0.0, 1.0))
    raise ValueError(f"threshold_metric phai thuoc {THRESHOLD_METRICS}, nhan duoc '{metric}'.")


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    grad_clip: float = 1.0,
) -> Tuple[float, float]:
    """Chay 1 epoch huan luyen, tra ve (train_loss, train_acc)."""
    model.train()
    total_loss, total_correct, total_samples = 0.0, 0, 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()

        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad],
                max_norm=grad_clip,
            )
        optimizer.step()

        bs = images.size(0)
        total_loss += float(loss.item()) * bs
        total_correct += int((logits.argmax(dim=1) == labels).sum().item())
        total_samples += bs

    return total_loss / max(total_samples, 1), total_correct / max(total_samples, 1)


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, np.ndarray, np.ndarray, List[Dict[str, Any]]]:
    """Danh gia model tren tap Val/Test, tra ve (loss, y_true, y_score, meta_rows)."""
    model.eval()
    total_loss, total_samples = 0.0, 0
    all_labels: List[int] = []
    all_scores: List[float] = []
    all_meta: List[Dict[str, Any]] = []

    for images, labels, meta in loader:
        images = images.to(device, non_blocking=True)
        labels_dev = labels.to(device, non_blocking=True)
        logits = model(images)
        loss = criterion(logits, labels_dev)

        bs = images.size(0)
        total_loss += float(loss.item()) * bs
        total_samples += bs

        probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
        labels_np = labels.numpy()
        all_labels.extend(labels_np.tolist())
        all_scores.extend(probs.tolist())

        keys = list(meta.keys())
        for i in range(bs):
            row = {k: meta[k][i] for k in keys}
            row["label"] = int(labels_np[i])
            row["score"] = float(probs[i])
            all_meta.append(row)

    return (
        total_loss / max(total_samples, 1),
        np.array(all_labels, dtype=int),
        np.array(all_scores, dtype=float),
        all_meta,
    )


def compute_full_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float,
    threshold_metric: str = "balanced_accuracy",
) -> Dict[str, Any]:
    """Tinh day du chi so bat buoc cua Giai doan 3 (bao gom FPR, Specificity, Balanced Acc)."""
    metrics: Dict[str, Any] = dict(evaluate_binary(y_true, y_score, threshold=threshold))
    tn = int(metrics["tn"])
    fp = int(metrics["fp"])
    fn = int(metrics["fn"])
    tp = int(metrics["tp"])
    n_cover = tn + fp
    n_stego = fn + tp

    specificity = float(tn / n_cover) if n_cover > 0 else 0.0
    fpr = float(fp / n_cover) if n_cover > 0 else 0.0
    fnr = float(fn / n_stego) if n_stego > 0 else 0.0
    recall = float(metrics["recall"])
    bal_acc = (
        float(0.5 * (recall + specificity))
        if (n_cover > 0 and n_stego > 0)
        else float(balanced_accuracy_score(y_true, (y_score >= threshold).astype(int)))
    )

    metrics["specificity"] = specificity
    metrics["fpr"] = fpr
    metrics["fnr"] = fnr
    metrics["balanced_accuracy"] = bal_acc
    metrics["detection_error"] = float(0.5 * (fpr + fnr))
    metrics["threshold_metric"] = str(threshold_metric)
    metrics["n_samples"] = int(len(y_true))
    metrics["n_cover"] = int(n_cover)
    metrics["n_stego"] = int(n_stego)
    return metrics


def per_method_metrics(
    pred_df: pd.DataFrame,
    threshold: float,
    split_name: str,
    threshold_metric: str = "balanced_accuracy",
) -> List[Dict[str, Any]]:
    """Tach rieng bang 1:1 Cover-vs-WOW va Cover-vs-S-UNIWARD khi chay ALL."""
    methods = sorted(pred_df.loc[pred_df["label"] == 1, "embed_method"].unique().tolist())
    if len(methods) <= 1:
        return []

    rows: List[Dict[str, Any]] = []
    cover_df = pred_df[pred_df["label"] == 0]
    for method in methods:
        sub = pd.concat([cover_df, pred_df[pred_df["embed_method"] == method]], ignore_index=True)
        m = compute_full_metrics(
            sub["label"].to_numpy(int),
            sub["score"].to_numpy(float),
            threshold=threshold,
            threshold_metric=threshold_metric,
        )
        m["split"] = f"{split_name}_Cover_vs_{method}"
        rows.append(m)
    return rows


def evaluate_threshold_suite(
    val_y: np.ndarray,
    val_scores: np.ndarray,
    val_df: pd.DataFrame,
    val_loss: float,
    test_y: np.ndarray,
    test_scores: np.ndarray,
    test_df: pd.DataFrame,
    test_loss: float,
    threshold_metric: str,
) -> Tuple[float, Dict[str, Any], Dict[str, Any], List[Dict[str, Any]]]:
    """Chon nguong tren Validation theo metric chi dinh va tinh day du chi so Val/Test + tung thuat toan."""
    thr = select_threshold(val_y, val_scores, metric=threshold_metric)

    val_m = compute_full_metrics(val_y, val_scores, thr, threshold_metric=threshold_metric)
    val_m.update({"split": "val", "loss": float(val_loss)})

    test_m = compute_full_metrics(test_y, test_scores, thr, threshold_metric=threshold_metric)
    test_m.update({"split": "test", "loss": float(test_loss)})

    rows = (
        [val_m]
        + per_method_metrics(val_df, thr, "val", threshold_metric=threshold_metric)
        + [test_m]
        + per_method_metrics(test_df, thr, "test", threshold_metric=threshold_metric)
    )
    return thr, val_m, test_m, rows


def _draw_confusion_matrix(ax: plt.Axes, cm: np.ndarray, title: str) -> None:
    im = ax.imshow(cm, cmap="Blues")
    ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=["Cover (0)", "Stego (1)"],
        yticklabels=["Cover (0)", "Stego (1)"],
        xlabel="Predicted",
        ylabel="Actual",
        title=title,
    )
    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(2):
        for j in range(2):
            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontweight="bold",
            )


def save_plots(
    history_df: pd.DataFrame,
    y_true: np.ndarray,
    y_score: np.ndarray,
    primary_threshold: float,
    primary_metric: str,
    thresholds_by_metric: Dict[str, float],
    auc_val: float,
    out_dir: Path,
) -> None:
    """Ve va luu cac bieu do: Loss/Acc, ROC Curve, Confusion Matrix (chinh & doi chung F1 vs BA)."""
    # 1. Training curves (chi ve neu co lich su train)
    if not history_df.empty:
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
        axes[0].plot(history_df["epoch"], history_df["train_loss"], label="Train Loss")
        axes[0].plot(history_df["epoch"], history_df["val_loss"], label="Val Loss")
        axes[0].set(title="Loss qua tung Epoch", xlabel="Epoch", ylabel="Loss")
        axes[0].grid(True, alpha=0.3)
        axes[0].legend()

        axes[1].plot(history_df["epoch"], history_df["train_acc"], label="Train Acc")
        if "val_opt_bal_acc" in history_df.columns:
            axes[1].plot(history_df["epoch"], history_df["val_opt_bal_acc"], label="Val Opt BalAcc")
        else:
            axes[1].plot(history_df["epoch"], history_df["val_bal_acc"], label="Val BalAcc (0.5)")
        axes[1].plot(history_df["epoch"], history_df["val_auc"], label="Val ROC-AUC")
        axes[1].axhline(0.5, color="gray", linestyle="--", linewidth=1, label="Random (0.5)")
        axes[1].set(title="Accuracy & ROC-AUC", xlabel="Epoch", ylabel="Score", ylim=(0.4, 1.02))
        axes[1].grid(True, alpha=0.3)
        axes[1].legend()
        fig.tight_layout()
        fig.savefig(out_dir / "loss_acc_curve.png", dpi=150)
        plt.close(fig)

    # 2. ROC Curve + danh dau diem hoat dong cua 2 nguong (F1 vs Balanced Accuracy)
    if len(np.unique(y_true)) == 2:
        fpr_pts, tpr_pts, _ = roc_points(y_true, y_score)
        fig, ax = plt.subplots(figsize=(6.0, 4.8))
        ax.plot(fpr_pts, tpr_pts, linewidth=2, label=f"Yedroudj-Net (AUC = {auc_val:.4f})")
        ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random")

        markers = {"f1": ("o", "#d62728", "F1 threshold"), "balanced_accuracy": ("s", "#2ca02c", "BA threshold")}
        for m_name, (mk, color, label_prefix) in markers.items():
            if m_name in thresholds_by_metric:
                t_val = thresholds_by_metric[m_name]
                m_res = compute_full_metrics(y_true, y_score, t_val, threshold_metric=m_name)
                ax.scatter(
                    [m_res["fpr"]],
                    [m_res["recall"]],
                    marker=mk,
                    s=65,
                    color=color,
                    zorder=5,
                    label=f"{label_prefix}={t_val:.3f} (FPR={m_res['fpr']:.1%}, TPR={m_res['recall']:.1%})",
                )

        ax.set(title="ROC Curve (Test Set)", xlabel="False Positive Rate", ylabel="True Positive Rate")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower right", fontsize=8.5)
        fig.tight_layout()
        fig.savefig(out_dir / "roc_curve.png", dpi=150)
        plt.close(fig)

    # 3. Confusion Matrix (nguong chinh)
    cm_primary = confusion_matrix(y_true, (y_score >= primary_threshold).astype(int), labels=[0, 1])
    m_primary = compute_full_metrics(y_true, y_score, primary_threshold, threshold_metric=primary_metric)
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    _draw_confusion_matrix(
        ax,
        cm_primary,
        f"Test CM ({primary_metric}, thr={primary_threshold:.3f})\nFPR={m_primary['fpr']:.1%} | BalAcc={m_primary['balanced_accuracy']:.1%}",
    )
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    # 4. Confusion Matrix doi chung F1 vs Balanced Accuracy
    if "f1" in thresholds_by_metric and "balanced_accuracy" in thresholds_by_metric:
        fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2))
        for ax, m_name in zip(axes, ("f1", "balanced_accuracy")):
            t_val = thresholds_by_metric[m_name]
            cm = confusion_matrix(y_true, (y_score >= t_val).astype(int), labels=[0, 1])
            m_res = compute_full_metrics(y_true, y_score, t_val, threshold_metric=m_name)
            _draw_confusion_matrix(
                ax,
                cm,
                f"{m_name} (thr={t_val:.3f})\nFPR={m_res['fpr']:.1%} | BalAcc={m_res['balanced_accuracy']:.1%} | Rec={m_res['recall']:.1%}",
            )
        fig.tight_layout()
        fig.savefig(out_dir / "confusion_matrix_f1_vs_ba.png", dpi=150)
        plt.close(fig)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Huan luyen & toi uu Yedroudj-Net (StegaDetect TV3).")
    p.add_argument("--metadata-csv", default="data/metadata/image_metadata.csv")
    p.add_argument("--splits-csv", default="data/metadata/splits.csv")
    p.add_argument("--data-root", default=".")
    p.add_argument("--embed-method", default="WOW", choices=["WOW", "S-UNIWARD", "ALL"])
    p.add_argument("--max-groups", type=int, default=None, help="Gioi han so nhom train (bo trong = Full 7.000 nhom).")
    p.add_argument("--max-val-groups", type=int, default=None, help="Gioi han so nhom val/test (bo trong = Full 1.500 nhom).")

    # Cac tuy chon Giai doan 3 (E0 / E1 / E2 & nguong Balanced Accuracy)
    p.add_argument(
        "--balance-mode",
        default="baseline",
        choices=list(BALANCE_MODES),
        help="baseline (E0), balanced (E1 1:1), weighted (E2 Weighted CE), paired_baseline (GD2).",
    )
    p.add_argument(
        "--sampler-mode",
        default="auto",
        choices=list(SAMPLER_MODES),
        help="auto: standard cho E0/E1/E2 va paired cho paired_baseline.",
    )
    p.add_argument(
        "--allow-combined-correction",
        action="store_true",
        help="Chi bat neu chu dong chay thi nghiem doi chung ket hop paired + weighted.",
    )
    p.add_argument("--stego-weight", type=float, default=None, help="Trong so lop Stego cho E2 (mac dinh = N_cover/N_stego).")
    p.add_argument(
        "--threshold-metric",
        default="balanced_accuracy",
        choices=list(THRESHOLD_METRICS),
        help="Tieu chi chon nguong chinh tren Validation (luon xuat them doi chung ca F1 va BA).",
    )
    p.add_argument(
        "--checkpoint-metric",
        default="val_auc",
        choices=list(CHECKPOINT_METRICS),
        help="Tieu chi chon best_model.pth va LR scheduler tren Validation.",
    )

    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--train-batch-size", type=int, default=32, help="Batch size cho standard sampler (E0/E1/E2).")
    p.add_argument("--pairs-per-batch", type=int, default=8, help="So cap/batch cho paired sampler (8 cap = 16 anh).")
    p.add_argument("--eval-batch-size", type=int, default=32)
    p.add_argument("--optimizer", default="adamw", choices=["adamw", "sgd"])
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--normalize-srm", action="store_true")
    p.add_argument("--no-augment", action="store_true")
    p.add_argument("--deterministic", action="store_true")
    p.add_argument("--tensorboard", action="store_true", help="Ghi them log TensorBoard vao runs/.")
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--run-name", default=None)
    p.add_argument("--checkpoint-dir", default="runs/image_cnn")
    p.add_argument("--output-dir", default="results/image_cnn")
    p.add_argument("--resume", default=None, help="Duong dan toi last_checkpoint.pth de chay tiep.")
    p.add_argument("--eval-only", default=None, help="Chi danh gia lai 1 checkpoint best_model.pth da co, khong train lai.")
    p.add_argument("--overwrite", action="store_true", help="Cho phep ghi de ket qua neu run-name da ton tai.")
    return p.parse_args()


def _guard_output_dir(out_dir: Path, overwrite: bool, resume: Optional[str]) -> None:
    """Bao ve ket qua thi nghiem cu, tranh ghi de nham baseline."""
    if overwrite or resume:
        return
    protected = [
        out_dir / "metrics_summary.csv",
        out_dir / "yedroudj_config.json",
        out_dir / "test_predictions.csv",
    ]
    existing = [str(p) for p in protected if p.exists()]
    if existing:
        raise FileExistsError(
            "Thu muc ket qua da ton tai (tranh ghi de baseline):\n"
            + "\n".join(existing)
            + "\nHay doi --run-name khac hoac truyen --overwrite."
        )


def main() -> None:
    args = parse_args()
    set_seed(args.seed, deterministic=args.deterministic)
    sampler_mode = resolve_sampler_mode(
        balance_mode=args.balance_mode,
        sampler_mode=args.sampler_mode,
        allow_combined_correction=args.allow_combined_correction,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lr = args.lr if args.lr is not None else (1e-3 if args.optimizer == "adamw" else 1e-2)
    scope_tag = f"{args.max_groups}g" if args.max_groups else "full"
    run_tag = args.run_name or f"yedroudj_{args.embed_method.lower()}_{args.balance_mode}_{scope_tag}"

    ckpt_dir = Path(args.checkpoint_dir) / run_tag
    out_dir = Path(args.output_dir) / run_tag
    _guard_output_dir(out_dir, overwrite=args.overwrite, resume=args.resume)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(
        f"[Setup] Device={device} ({gpu_name}) | Run={run_tag} | Method={args.embed_method} "
        f"| Mode={args.balance_mode} | Sampler={sampler_mode} | ThrMetric={args.threshold_metric} "
        f"| CkptMetric={args.checkpoint_metric}"
    )
    if torch.cuda.is_available():
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"[GPU] {gpu_name} | Total VRAM={vram_gb:.2f} GB | PyTorch={torch.__version__}")

    writer = None
    if args.tensorboard and not args.eval_only:
        try:
            from torch.utils.tensorboard import SummaryWriter

            writer = SummaryWriter(log_dir=str(Path("runs/tensorboard") / run_tag))
        except Exception as exc:
            print(f"[Warning] Khong khoi tao duoc TensorBoard ({exc}), van tiep tuc ghi CSV.")

    # 1. Nap du lieu & kiem tra chong Data Leakage (giu nguyen Val/Test co dinh)
    df = load_and_merge_metadata(
        args.metadata_csv,
        args.splits_csv,
        args.embed_method,
        args.data_root,
        verify_no_leakage=True,
    )
    raw_train_df = select_group_subset(df[df["split"] == "train"], max_groups=args.max_groups, seed=args.seed)
    n_raw_cover = int((raw_train_df["label"] == 0).sum())
    n_raw_stego = int((raw_train_df["label"] == 1).sum())

    if args.balance_mode == "balanced":
        train_df = balance_train_dataframe(raw_train_df, seed=args.seed)
        train_df[["sample_id", "group_id", "cover_id", "label", "embed_method_norm", "file_path"]].to_csv(
            out_dir / "balanced_train_samples.csv", index=False
        )
    else:
        train_df = raw_train_df

    n_train_cover = int((train_df["label"] == 0).sum())
    n_train_stego = int((train_df["label"] == 1).sum())
    n_train_groups = int(train_df["group_id"].nunique())

    val_ds = SingleImageStegoDataset(df, split="val", max_groups=args.max_val_groups, seed=args.seed)
    test_ds = SingleImageStegoDataset(df, split="test", max_groups=args.max_val_groups, seed=args.seed)

    if sampler_mode == "paired":
        train_ds = PairedImageStegoDataset(train_df, split="train", augment=not args.no_augment, seed=args.seed)
        effective_batch_size = args.pairs_per_batch * 2
        train_desc = f"Paired={len(train_ds)} pairs ({len(train_ds) * 2} imgs/epoch, unique={len(train_df)})"
    else:
        train_ds = SingleImageStegoDataset(
            train_df,
            split="train",
            augment=not args.no_augment,
            return_meta=False,
            seed=args.seed,
        )
        effective_batch_size = args.train_batch_size
        train_desc = f"Standard={len(train_ds)} imgs/epoch"

    print(
        f"[Data] RawTrain={len(raw_train_df)} (Cover={n_raw_cover}, Stego={n_raw_stego}) -> "
        f"UsedTrain={len(train_df)} (Groups={n_train_groups}, Cover={n_train_cover}, Stego={n_train_stego}) | "
        f"{train_desc} | Val={len(val_ds)} | Test={len(test_ds)}"
    )

    pin = torch.cuda.is_available()
    persist = args.num_workers > 0
    dl_gen = torch.Generator()
    dl_gen.manual_seed(args.seed)

    if sampler_mode == "paired":
        train_loader = DataLoader(
            train_ds,
            batch_size=args.pairs_per_batch,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=pin,
            persistent_workers=persist,
            collate_fn=paired_collate_fn,
            drop_last=len(train_ds) > args.pairs_per_batch,
            generator=dl_gen,
        )
    else:
        train_loader = DataLoader(
            train_ds,
            batch_size=args.train_batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=pin,
            persistent_workers=persist,
            drop_last=len(train_ds) > args.train_batch_size,
            generator=dl_gen,
        )

    val_loader = DataLoader(
        val_ds,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin,
        persistent_workers=persist,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin,
    )

    # 2. Tao loss (Weighted Cross Entropy cho E2) & model
    class_weights = compute_class_weights(
        n_cover=n_train_cover,
        n_stego=n_train_stego,
        balance_mode=args.balance_mode,
        stego_weight_override=args.stego_weight,
    )
    if class_weights is not None:
        weight_tensor = torch.tensor(class_weights, dtype=torch.float32, device=device)
        criterion: nn.Module = nn.CrossEntropyLoss(weight=weight_tensor)
        print(f"[Loss] Weighted CrossEntropyLoss | weights={class_weights}")
    else:
        criterion = nn.CrossEntropyLoss()
        print("[Loss] Standard CrossEntropyLoss (unweighted)")

    best_ckpt = ckpt_dir / "best_model.pth"
    last_ckpt = ckpt_dir / "last_checkpoint.pth"
    cfg_path = ckpt_dir / "yedroudj_config.json"

    history: List[Dict[str, Any]] = []
    best_epoch = 0
    total_train_sec = 0.0
    peak_vram_overall = 0.0

    if args.eval_only:
        eval_ckpt_path = Path(args.eval_only)
        model, loaded_cfg = load_model_checkpoint(eval_ckpt_path, device=device)
        best_epoch = int(loaded_cfg.get("best_epoch", 0))
        best_ckpt = eval_ckpt_path
        print(f"[EvalOnly] Da nap checkpoint: {eval_ckpt_path}")
    else:
        model = create_yedroudj_net({"normalize_srm": args.normalize_srm}).to(device)
        trainable_params = [p for p in model.parameters() if p.requires_grad]

        if args.optimizer == "adamw":
            optimizer: torch.optim.Optimizer = torch.optim.AdamW(
                trainable_params, lr=lr, weight_decay=args.weight_decay
            )
            sched_mode = "max" if args.checkpoint_metric == "val_auc" else "min"
            scheduler: Any = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode=sched_mode,
                factor=0.5,
                patience=max(3, args.patience // 3),
                min_lr=1e-6,
            )
        else:
            optimizer = torch.optim.SGD(
                trainable_params, lr=lr, momentum=0.95, weight_decay=args.weight_decay
            )
            scheduler = torch.optim.lr_scheduler.StepLR(
                optimizer, step_size=max(10, args.epochs // 3), gamma=0.1
            )

        if args.epochs < 1:
            raise ValueError(f"--epochs phai >= 1, nhan duoc {args.epochs}")

        start_epoch, best_val_loss, best_val_auc, no_improve = 1, float("inf"), -1.0, 0
        if args.resume:
            state = torch.load(args.resume, map_location=device, weights_only=False)
            model.load_state_dict(state["model_state_dict"])
            optimizer.load_state_dict(state["optimizer_state_dict"])
            scheduler.load_state_dict(state["scheduler_state_dict"])
            start_epoch = int(state["epoch"]) + 1
            best_val_loss = float(state["best_val_loss"])
            best_val_auc = float(state["best_val_auc"])
            best_epoch = int(state.get("best_epoch", 0))
            no_improve = int(state["no_improve"])
            history = list(state["history"])
            print(f"[Resume] Chay tiep tu epoch {start_epoch}")

        # 3. Vong lap Training + Checkpoint + Early Stopping
        train_start = time.perf_counter()
        for epoch in range(start_epoch, args.epochs + 1):
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats(device)
            t0 = time.perf_counter()

            train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, device)
            val_loss, val_y, val_scores, _ = evaluate_loader(model, val_loader, criterion, device)

            val_m_05 = compute_full_metrics(val_y, val_scores, threshold=0.5, threshold_metric="fixed_0.5")
            val_bal_acc = float(val_m_05["balanced_accuracy"])
            val_fpr_05 = float(val_m_05["fpr"])
            val_ba_thr = choose_threshold_balanced_accuracy(val_y, val_scores)
            val_opt_bal_acc = float(
                compute_full_metrics(val_y, val_scores, threshold=val_ba_thr, threshold_metric="balanced_accuracy")[
                    "balanced_accuracy"
                ]
            )
            val_auc = float(roc_auc_score(val_y, val_scores)) if len(np.unique(val_y)) == 2 else 0.5

            if args.optimizer == "adamw":
                scheduler.step(val_auc if args.checkpoint_metric == "val_auc" else val_loss)
            else:
                scheduler.step()

            elapsed = time.perf_counter() - t0
            vram_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if torch.cuda.is_available() else 0.0
            peak_vram_overall = max(peak_vram_overall, vram_mb)
            cur_lr = float(optimizer.param_groups[0]["lr"])

            history.append({
                "epoch": epoch,
                "lr": cur_lr,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_bal_acc": val_bal_acc,
                "val_opt_bal_acc": val_opt_bal_acc,
                "val_fpr_05": val_fpr_05,
                "val_auc": val_auc,
                "epoch_sec": elapsed,
                "peak_vram_mb": vram_mb,
            })
            if writer is not None:
                writer.add_scalars("Loss", {"train": train_loss, "val": val_loss}, epoch)
                writer.add_scalars(
                    "Metrics",
                    {"train_acc": train_acc, "val_opt_bal_acc": val_opt_bal_acc, "val_auc": val_auc},
                    epoch,
                )

            if args.checkpoint_metric == "val_auc":
                improved = (val_auc > best_val_auc + 1e-4) or (
                    abs(val_auc - best_val_auc) <= 1e-4 and val_loss < best_val_loss
                )
            else:
                improved = (val_loss < best_val_loss - 1e-4) or (
                    abs(val_loss - best_val_loss) <= 1e-4 and val_auc > best_val_auc
                )

            if improved:
                best_val_loss = min(best_val_loss, val_loss) if args.checkpoint_metric == "val_loss" else val_loss
                best_val_auc = max(best_val_auc, val_auc) if args.checkpoint_metric == "val_auc" else val_auc
                best_epoch = epoch
                no_improve = 0
                save_model_checkpoint(
                    model,
                    best_ckpt,
                    config={
                        "embed_method": args.embed_method,
                        "balance_mode": args.balance_mode,
                        "sampler_mode": sampler_mode,
                        "expected_size": [256, 256],
                        "best_epoch": epoch,
                    },
                )
                tag = " *BEST*"
            else:
                no_improve += 1
                tag = ""

            torch.save(
                {
                    "epoch": epoch,
                    "best_epoch": best_epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "best_val_loss": best_val_loss,
                    "best_val_auc": best_val_auc,
                    "no_improve": no_improve,
                    "history": history,
                },
                last_ckpt,
            )

            print(
                f"Epoch {epoch:03d}/{args.epochs:03d} | Train L={train_loss:.4f} Acc={train_acc:.4f} "
                f"| Val L={val_loss:.4f} OptBal={val_opt_bal_acc:.4f} AUC={val_auc:.4f} "
                f"| lr={cur_lr:.2e} | {elapsed:.1f}s | VRAM={vram_mb:.0f}MB{tag}"
            )
            if no_improve >= args.patience:
                print(f"[EarlyStopping] Dung som sau {args.patience} epoch khong cai thien ({args.checkpoint_metric}).")
                break

        total_train_sec = time.perf_counter() - train_start
        if writer is not None:
            writer.close()

        best_state = torch.load(best_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(best_state["model_state_dict"])

    # 4. Danh gia cuoi tren Validation (chon nguong) & Test (co dinh) cho CA 2 tieu chi F1 va Balanced Accuracy
    val_loss, val_y, val_scores, val_meta = evaluate_loader(model, val_loader, criterion, device)
    test_loss, test_y, test_scores, test_meta = evaluate_loader(model, test_loader, criterion, device)

    val_df = pd.DataFrame(val_meta)
    test_df = pd.DataFrame(test_meta)

    suite_by_metric: Dict[str, Dict[str, Any]] = {}
    all_threshold_rows: List[Dict[str, Any]] = []
    for m_name in ("f1", "balanced_accuracy"):
        thr, val_m, test_m, rows = evaluate_threshold_suite(
            val_y=val_y,
            val_scores=val_scores,
            val_df=val_df,
            val_loss=val_loss,
            test_y=test_y,
            test_scores=test_scores,
            test_df=test_df,
            test_loss=test_loss,
            threshold_metric=m_name,
        )
        suite_by_metric[m_name] = {
            "threshold": thr,
            "val_metrics": val_m,
            "test_metrics": test_m,
            "rows": rows,
        }
        for r in rows:
            row_copy = dict(r)
            row_copy["run_name"] = run_tag
            row_copy["balance_mode"] = args.balance_mode
            row_copy["sampler_mode"] = sampler_mode
            all_threshold_rows.append(row_copy)

    primary_suite = suite_by_metric[args.threshold_metric]
    best_threshold = float(primary_suite["threshold"])
    val_metrics = primary_suite["val_metrics"]
    test_metrics = primary_suite["test_metrics"]
    summary = primary_suite["rows"]

    thresholds_by_metric = {k: float(v["threshold"]) for k, v in suite_by_metric.items()}
    for frame in (val_df, test_df):
        frame["pred_label"] = (frame["score"] >= best_threshold).astype(int)
        frame["pred_label_f1"] = (frame["score"] >= thresholds_by_metric["f1"]).astype(int)
        frame["pred_label_ba"] = (frame["score"] >= thresholds_by_metric["balanced_accuracy"]).astype(int)

    # 5. Luu config JSON (chinh + rieng tung nguong), bang CSV va bieu do
    cmd_str = " ".join(shlex.quote(arg) for arg in sys.argv)
    common_meta: Dict[str, Any] = {
        **model.get_architecture_config(),
        "embed_method": args.embed_method,
        "expected_size": [256, 256],
        "pixel_scale": "0_255_float32",
        "checkpoint_file": best_ckpt.name,
        "run_name": run_tag,
        "balance_mode": args.balance_mode,
        "sampler_mode": sampler_mode,
        "class_weights": class_weights if class_weights is not None else [1.0, 1.0],
        "checkpoint_metric": args.checkpoint_metric,
        "seed": int(args.seed),
        "optimizer": args.optimizer,
        "initial_lr": float(lr),
        "weight_decay": float(args.weight_decay),
        "effective_batch_size": int(effective_batch_size),
        "dataset_scope": "full" if args.max_groups is None else f"subset_{args.max_groups}_groups",
        "train_groups": n_train_groups,
        "train_samples": int(len(train_df)),
        "train_cover": n_train_cover,
        "train_stego": n_train_stego,
        "val_samples": int(len(val_ds)),
        "test_samples": int(len(test_ds)),
        "epochs_requested": int(args.epochs),
        "epochs_completed": int(len(history)),
        "best_epoch": int(best_epoch),
        "total_train_sec": round(float(total_train_sec), 2),
        "avg_epoch_sec": round(float(total_train_sec / len(history)), 2) if history else 0.0,
        "peak_vram_mb": round(float(peak_vram_overall), 2),
        "gpu_name": gpu_name,
        "torch_version": torch.__version__,
        "command": cmd_str,
        "all_thresholds": thresholds_by_metric,
    }

    def _build_config(m_name: str) -> Dict[str, Any]:
        s = suite_by_metric[m_name]
        short_thr = "BA" if m_name == "balanced_accuracy" else "F1"
        return {
            **common_meta,
            "model_name": f"Yedroudj-Net ({args.embed_method} - {args.balance_mode} / {short_thr})",
            "threshold_metric": m_name,
            "classification_threshold": float(s["threshold"]),
            "val_metrics": s["val_metrics"],
            "test_metrics": s["test_metrics"],
        }

    final_config = _build_config(args.threshold_metric)
    for p in (cfg_path, out_dir / "yedroudj_config.json"):
        p.write_text(json.dumps(final_config, indent=2, ensure_ascii=False), encoding="utf-8")

    # Luu san config cho ca 2 bien the nguong de TV5/Vy doi chieu hoac tich hop nhanh
    (out_dir / "yedroudj_config_f1.json").write_text(
        json.dumps(_build_config("f1"), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "yedroudj_config_ba.json").write_text(
        json.dumps(_build_config("balanced_accuracy"), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (ckpt_dir / "yedroudj_config_f1.json").write_text(
        json.dumps(_build_config("f1"), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (ckpt_dir / "yedroudj_config_ba.json").write_text(
        json.dumps(_build_config("balanced_accuracy"), indent=2, ensure_ascii=False), encoding="utf-8"
    )

    history_df = pd.DataFrame(history)
    if not history_df.empty:
        history_df.to_csv(out_dir / "training_history.csv", index=False)

    pd.DataFrame(summary).to_csv(out_dir / "metrics_summary.csv", index=False)
    (out_dir / "metrics_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    pd.DataFrame(all_threshold_rows).to_csv(out_dir / "threshold_comparison.csv", index=False)
    (out_dir / "threshold_comparison.json").write_text(
        json.dumps(all_threshold_rows, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    val_df.to_csv(out_dir / "val_predictions.csv", index=False)
    test_df.to_csv(out_dir / "test_predictions.csv", index=False)

    save_plots(
        history_df=history_df,
        y_true=test_y,
        y_score=test_scores,
        primary_threshold=best_threshold,
        primary_metric=args.threshold_metric,
        thresholds_by_metric=thresholds_by_metric,
        auc_val=float(test_metrics.get("roc_auc", 0.5)),
        out_dir=out_dir,
    )

    ba_test = suite_by_metric["balanced_accuracy"]["test_metrics"]
    f1_test = suite_by_metric["f1"]["test_metrics"]
    print(f"\n=== XONG ({run_tag}) ===")
    print(
        f"  [F1 Thr={thresholds_by_metric['f1']:.4f}] "
        f"Test AUC={f1_test['roc_auc']:.4f} | BalAcc={f1_test['balanced_accuracy']:.4f} | "
        f"FPR={f1_test['fpr']:.4f} | Spec={f1_test['specificity']:.4f} | Rec={f1_test['recall']:.4f}"
    )
    print(
        f"  [BA Thr={thresholds_by_metric['balanced_accuracy']:.4f}] "
        f"Test AUC={ba_test['roc_auc']:.4f} | BalAcc={ba_test['balanced_accuracy']:.4f} | "
        f"FPR={ba_test['fpr']:.4f} | Spec={ba_test['specificity']:.4f} | Rec={ba_test['recall']:.4f}"
    )
    print(f"Checkpoint: {ckpt_dir}\nKet qua   : {out_dir}")


if __name__ == "__main__":
    main()
