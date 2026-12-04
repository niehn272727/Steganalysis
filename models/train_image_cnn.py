"""Script huan luyen va danh gia Yedroudj-Net (Image Deep Learning - TV3).

Cac lenh chay thuong dung:
1. Kiem tra nhanh 250 cap WOW (~2-3 phut tren GPU T4):
   python -m models.train_image_cnn --embed-method WOW --max-groups 250 --max-val-groups 100 --epochs 25
2. Baseline 1.000 cap WOW (doi chieu voi Image ML cua TV2):
   python -m models.train_image_cnn --embed-method WOW --max-groups 1000 --epochs 60
3. Mo hinh tong hop ALL (WOW + S-UNIWARD) cho StegaDetect:
   python -m models.train_image_cnn --embed-method ALL --epochs 80
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score
from torch.utils.data import DataLoader

from evaluation.metrics import choose_threshold_on_validation, evaluate_binary, roc_points
from models.image_cnn_dataset import (
    PairedImageStegoDataset,
    SingleImageStegoDataset,
    load_and_merge_metadata,
    paired_collate_fn,
)
from models.yedroudj_net import YedroudjNet, create_yedroudj_net, save_model_checkpoint


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    grad_clip: float = 1.0,
) -> Tuple[float, float]:
    """Chay 1 epoch huan luyen tren Paired Batch, tra ve (train_loss, train_acc)."""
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

    return total_loss / max(total_samples, 1), np.array(all_labels, dtype=int), np.array(all_scores, dtype=float), all_meta


def compute_full_metrics(y_true: np.ndarray, y_score: np.ndarray, threshold: float) -> Dict[str, Any]:
    """Tinh day du chi so bang module evaluation.metrics chung cua nhom + Balanced Accuracy."""
    metrics: Dict[str, Any] = dict(evaluate_binary(y_true, y_score, threshold=threshold))
    y_pred = (y_score >= threshold).astype(int)
    metrics["balanced_accuracy"] = float(balanced_accuracy_score(y_true, y_pred))
    metrics["n_samples"] = int(len(y_true))
    metrics["n_cover"] = int(np.sum(y_true == 0))
    metrics["n_stego"] = int(np.sum(y_true == 1))
    return metrics


def per_method_metrics(pred_df: pd.DataFrame, threshold: float, split_name: str) -> List[Dict[str, Any]]:
    """Neu chay ALL (WOW + S-UNIWARD), tach rieng bang 1:1 Cover-vs-WOW va Cover-vs-S-UNIWARD."""
    methods = sorted(pred_df.loc[pred_df["label"] == 1, "embed_method"].unique().tolist())
    if len(methods) <= 1:
        return []

    rows: List[Dict[str, Any]] = []
    cover_df = pred_df[pred_df["label"] == 0]
    for method in methods:
        sub = pd.concat([cover_df, pred_df[pred_df["embed_method"] == method]], ignore_index=True)
        m = compute_full_metrics(sub["label"].to_numpy(int), sub["score"].to_numpy(float), threshold)
        m["split"] = f"{split_name}_Cover_vs_{method}"
        rows.append(m)
    return rows


def save_plots(history_df: pd.DataFrame, y_true: np.ndarray, y_score: np.ndarray, threshold: float, auc_val: float, out_dir: Path) -> None:
    """Ve va luu 3 bieu do: Loss/Acc, ROC Curve, Confusion Matrix."""
    # 1. Training curves
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(history_df["epoch"], history_df["train_loss"], label="Train Loss")
    axes[0].plot(history_df["epoch"], history_df["val_loss"], label="Val Loss")
    axes[0].set(title="Loss qua tung Epoch", xlabel="Epoch", ylabel="Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(history_df["epoch"], history_df["train_acc"], label="Train Acc")
    axes[1].plot(history_df["epoch"], history_df["val_bal_acc"], label="Val Balanced Acc")
    axes[1].plot(history_df["epoch"], history_df["val_auc"], label="Val AUC")
    axes[1].axhline(0.5, color="gray", linestyle="--", linewidth=1, label="Random (0.5)")
    axes[1].set(title="Accuracy & ROC-AUC", xlabel="Epoch", ylabel="Score", ylim=(0.4, 1.02))
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(out_dir / "loss_acc_curve.png", dpi=150)
    plt.close(fig)

    # 2. ROC Curve
    if len(np.unique(y_true)) == 2:
        fpr, tpr, _ = roc_points(y_true, y_score)
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        ax.plot(fpr, tpr, linewidth=2, label=f"Yedroudj-Net (AUC = {auc_val:.4f})")
        ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random")
        ax.set(title="ROC Curve (Test Set)", xlabel="False Positive Rate", ylabel="True Positive Rate")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower right")
        fig.tight_layout()
        fig.savefig(out_dir / "roc_curve.png", dpi=150)
        plt.close(fig)

    # 3. Confusion Matrix
    cm = confusion_matrix(y_true, (y_score >= threshold).astype(int), labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4.5, 4))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax)
    ax.set(
        xticks=[0, 1], yticks=[0, 1],
        xticklabels=["Cover (0)", "Stego (1)"], yticklabels=["Cover (0)", "Stego (1)"],
        xlabel="Predicted", ylabel="Actual", title="Confusion Matrix (Test Set)",
    )
    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Huan luyen Yedroudj-Net (StegaDetect TV3).")
    p.add_argument("--metadata-csv", default="data/metadata/image_metadata.csv")
    p.add_argument("--splits-csv", default="data/metadata/splits.csv")
    p.add_argument("--data-root", default=".")
    p.add_argument("--embed-method", default="WOW", choices=["WOW", "S-UNIWARD", "ALL"])
    p.add_argument("--max-groups", type=int, default=None, help="Gioi han so nhom train (vd 250 hoac 1000).")
    p.add_argument("--max-val-groups", type=int, default=None, help="Gioi han so nhom val/test.")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--pairs-per-batch", type=int, default=8, help="8 cap = 16 anh/batch (8 Cover + 8 Stego).")
    p.add_argument("--eval-batch-size", type=int, default=32)
    p.add_argument("--optimizer", default="adamw", choices=["adamw", "sgd"])
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--normalize-srm", action="store_true")
    p.add_argument("--no-augment", action="store_true")
    p.add_argument("--tensorboard", action="store_true", help="Ghi them log TensorBoard vao runs/.")
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--run-name", default=None)
    p.add_argument("--checkpoint-dir", default="runs/image_cnn")
    p.add_argument("--output-dir", default="results/image_cnn")
    p.add_argument("--resume", default=None, help="Duong dan toi last_checkpoint.pth de chay tiep.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lr = args.lr if args.lr is not None else (1e-3 if args.optimizer == "adamw" else 1e-2)
    run_tag = args.run_name or f"yedroudj_{args.embed_method.lower()}_{args.max_groups or 'full'}"

    ckpt_dir = Path(args.checkpoint_dir) / run_tag
    out_dir = Path(args.output_dir) / run_tag
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[Setup] Device={device} | Run={run_tag} | Method={args.embed_method} | Opt={args.optimizer} lr={lr}")
    if torch.cuda.is_available():
        print(f"[GPU] {torch.cuda.get_device_name(0)} | VRAM={torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

    writer = None
    if args.tensorboard:
        try:
            from torch.utils.tensorboard import SummaryWriter
            writer = SummaryWriter(log_dir=str(Path("runs/tensorboard") / run_tag))
        except Exception as exc:
            print(f"[Warning] Khong khoi tao duoc TensorBoard ({exc}), van tiep tuc ghi CSV.")

    # 1. Nap du lieu & kiem tra chong Data Leakage
    df = load_and_merge_metadata(args.metadata_csv, args.splits_csv, args.embed_method, args.data_root, verify_no_leakage=True)
    train_ds = PairedImageStegoDataset(df, split="train", max_groups=args.max_groups, augment=not args.no_augment, seed=args.seed)
    val_ds = SingleImageStegoDataset(df, split="val", max_groups=args.max_val_groups, seed=args.seed)
    test_ds = SingleImageStegoDataset(df, split="test", max_groups=args.max_val_groups, seed=args.seed)
    print(f"[Data] Train pairs={len(train_ds)} ({len(train_ds) * 2} imgs) | Val={len(val_ds)} | Test={len(test_ds)}")

    pin = torch.cuda.is_available()
    train_loader = DataLoader(train_ds, batch_size=args.pairs_per_batch, shuffle=True, num_workers=args.num_workers, pin_memory=pin, collate_fn=paired_collate_fn, drop_last=len(train_ds) > args.pairs_per_batch)
    val_loader = DataLoader(val_ds, batch_size=args.eval_batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=pin)
    test_loader = DataLoader(test_ds, batch_size=args.eval_batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=pin)

    # 2. Tao model & optimizer
    model: YedroudjNet = create_yedroudj_net({"normalize_srm": args.normalize_srm}).to(device)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    criterion = nn.CrossEntropyLoss()

    if args.optimizer == "adamw":
        optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=args.weight_decay)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=max(3, args.patience // 3), min_lr=1e-6)
    else:
        optimizer = torch.optim.SGD(trainable_params, lr=lr, momentum=0.95, weight_decay=args.weight_decay)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=max(10, args.epochs // 3), gamma=0.1)

    start_epoch, best_val_loss, best_val_auc, no_improve = 1, float("inf"), 0.0, 0
    history: List[Dict[str, Any]] = []
    best_ckpt = ckpt_dir / "best_model.pth"
    last_ckpt = ckpt_dir / "last_checkpoint.pth"
    cfg_path = ckpt_dir / "yedroudj_config.json"

    if args.resume:
        state = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        scheduler.load_state_dict(state["scheduler_state_dict"])
        start_epoch = int(state["epoch"]) + 1
        best_val_loss = float(state["best_val_loss"])
        best_val_auc = float(state["best_val_auc"])
        no_improve = int(state["no_improve"])
        history = list(state["history"])
        print(f"[Resume] Chay tiep tu epoch {start_epoch}")

    # 3. Vong lap Training + Checkpoint + Early Stopping
    for epoch in range(start_epoch, args.epochs + 1):
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()

        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_y, val_scores, _ = evaluate_loader(model, val_loader, criterion, device)
        val_bal_acc = float(balanced_accuracy_score(val_y, (val_scores >= 0.5).astype(int)))
        val_auc = float(roc_auc_score(val_y, val_scores)) if len(np.unique(val_y)) == 2 else 0.5

        scheduler.step(val_loss) if args.optimizer == "adamw" else scheduler.step()
        elapsed = time.perf_counter() - t0
        vram_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if torch.cuda.is_available() else 0.0
        cur_lr = float(optimizer.param_groups[0]["lr"])

        history.append({
            "epoch": epoch, "lr": cur_lr, "train_loss": train_loss, "train_acc": train_acc,
            "val_loss": val_loss, "val_bal_acc": val_bal_acc, "val_auc": val_auc,
            "epoch_sec": elapsed, "peak_vram_mb": vram_mb,
        })
        if writer is not None:
            writer.add_scalars("Loss", {"train": train_loss, "val": val_loss}, epoch)
            writer.add_scalars("Metrics", {"train_acc": train_acc, "val_bal_acc": val_bal_acc, "val_auc": val_auc}, epoch)

        improved = (val_loss < best_val_loss - 1e-4) or (abs(val_loss - best_val_loss) <= 1e-4 and val_auc > best_val_auc)
        if improved:
            best_val_loss, best_val_auc, no_improve = val_loss, max(best_val_auc, val_auc), 0
            save_model_checkpoint(model, best_ckpt, config={"embed_method": args.embed_method, "expected_size": [256, 256], "best_epoch": epoch})
            tag = " *BEST*"
        else:
            no_improve += 1
            tag = ""

        torch.save({
            "epoch": epoch, "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(), "best_val_loss": best_val_loss,
            "best_val_auc": best_val_auc, "no_improve": no_improve, "history": history,
        }, last_ckpt)

        print(f"Epoch {epoch:03d}/{args.epochs:03d} | Train L={train_loss:.4f} Acc={train_acc:.4f} | Val L={val_loss:.4f} BalAcc={val_bal_acc:.4f} AUC={val_auc:.4f} | {elapsed:.1f}s | VRAM={vram_mb:.0f}MB{tag}")
        if no_improve >= args.patience:
            print(f"[EarlyStopping] Dung som sau {args.patience} epoch khong cai thien.")
            break

    if writer is not None:
        writer.close()

    # 4. Chon nguong tren Validation, danh gia cuoi tren Test
    best_state = torch.load(best_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(best_state["model_state_dict"])

    val_loss, val_y, val_scores, val_meta = evaluate_loader(model, val_loader, criterion, device)
    best_threshold = float(choose_threshold_on_validation(val_y, val_scores))
    val_metrics = compute_full_metrics(val_y, val_scores, best_threshold)
    val_metrics.update({"split": "val", "loss": val_loss})

    test_loss, test_y, test_scores, test_meta = evaluate_loader(model, test_loader, criterion, device)
    test_metrics = compute_full_metrics(test_y, test_scores, best_threshold)
    test_metrics.update({"split": "test", "loss": test_loss})

    val_df, test_df = pd.DataFrame(val_meta), pd.DataFrame(test_meta)
    test_df["pred_label"] = (test_df["score"] >= best_threshold).astype(int)
    summary = [val_metrics] + per_method_metrics(val_df, best_threshold, "val") + [test_metrics] + per_method_metrics(test_df, best_threshold, "test")

    # 5. Luu config JSON, bang CSV va bieu do
    final_config = {
        **model.get_architecture_config(),
        "model_name": f"Yedroudj-Net ({args.embed_method})",
        "embed_method": args.embed_method,
        "expected_size": [256, 256],
        "pixel_scale": "0_255_float32",
        "classification_threshold": best_threshold,
        "checkpoint_file": best_ckpt.name,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
    }
    for p in (cfg_path, out_dir / "yedroudj_config.json"):
        p.write_text(json.dumps(final_config, indent=2, ensure_ascii=False), encoding="utf-8")

    history_df = pd.DataFrame(history)
    history_df.to_csv(out_dir / "training_history.csv", index=False)
    pd.DataFrame(summary).to_csv(out_dir / "metrics_summary.csv", index=False)
    (out_dir / "metrics_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    test_df.to_csv(out_dir / "test_predictions.csv", index=False)

    save_plots(history_df, test_y, test_scores, best_threshold, float(test_metrics.get("roc_auc", 0.5)), out_dir)
    print(f"\n=== XONG === Threshold(Val)={best_threshold:.4f} | Test AUC={test_metrics['roc_auc']:.4f} | Test BalAcc={test_metrics['balanced_accuracy']:.4f}")
    print(f"Checkpoint: {ckpt_dir}\nKet qua  : {out_dir}")


if __name__ == "__main__":
    main()
