"""Tong hop ket qua toi uu Image CNN (Giai doan 3 - TV3: E0/E1/E2 x F1/Balanced Accuracy).

Chuc nang:
1. Doc tat ca thu muc thi nghiem trong results/image_cnn/optimization/ (chua threshold_comparison.csv).
2. Xuat bang so sanh chung (experiment_summary.csv) va bang tach rieng WOW / S-UNIWARD (per_method_summary.csv).
3. Chon cau hinh tot nhat CHI DUA TREN Validation (Balanced Accuracy -> ROC-AUC -> giam FPR), KHONG dung Test.
4. Ve cac bieu do so sanh: FPR & Balanced Accuracy, ROC tong hop, phan tich theo WOW / S-UNIWARD.
5. (Tuy chon) Copy checkpoint + config cua cau hinh thang giai vao thu muc export de ban giao TV5.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from evaluation.metrics import roc_points


def _find_run_dirs(results_dir: Path) -> List[Path]:
    run_dirs: List[Path] = []
    if not results_dir.is_dir():
        return run_dirs
    for child in sorted(results_dir.iterdir()):
        if child.is_dir() and (child / "threshold_comparison.csv").is_file():
            run_dirs.append(child)
    return run_dirs


def _flatten_experiment_rows(run_dir: Path) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    comp_df = pd.read_csv(run_dir / "threshold_comparison.csv")
    cfg_path = run_dir / "yedroudj_config.json"
    cfg: Dict[str, Any] = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}

    summary_rows: List[Dict[str, Any]] = []
    per_method_rows: List[Dict[str, Any]] = []

    for thr_metric in ("f1", "balanced_accuracy"):
        sub = comp_df[comp_df["threshold_metric"] == thr_metric]
        val_rows = sub[sub["split"] == "val"]
        test_rows = sub[sub["split"] == "test"]
        if val_rows.empty or test_rows.empty:
            continue

        val_r = val_rows.iloc[0]
        test_r = test_rows.iloc[0]
        short_thr = "ba" if thr_metric == "balanced_accuracy" else "f1"
        run_name = str(cfg.get("run_name", run_dir.name))

        row: Dict[str, Any] = {
            "run_name": run_name,
            "configuration": f"{run_name}_{short_thr}",
            "balance_mode": str(cfg.get("balance_mode", val_r.get("balance_mode", ""))),
            "sampler_mode": str(cfg.get("sampler_mode", val_r.get("sampler_mode", ""))),
            "class_weights": json.dumps(cfg.get("class_weights", [1.0, 1.0])),
            "threshold_metric": thr_metric,
            "dataset_scope": str(cfg.get("dataset_scope", "")),
            "train_samples": int(cfg.get("train_samples", 0)),
            "train_cover": int(cfg.get("train_cover", 0)),
            "train_stego": int(cfg.get("train_stego", 0)),
            "epochs_completed": int(cfg.get("epochs_completed", 0)),
            "best_epoch": int(cfg.get("best_epoch", 0)),
            "total_train_sec": float(cfg.get("total_train_sec", 0.0)),
            "peak_vram_mb": float(cfg.get("peak_vram_mb", 0.0)),
            "threshold": float(val_r["threshold"]),
        }

        metric_cols = (
            "accuracy",
            "precision",
            "recall",
            "f1",
            "roc_auc",
            "balanced_accuracy",
            "fpr",
            "specificity",
            "fnr",
            "detection_error",
            "tn",
            "fp",
            "fn",
            "tp",
            "n_samples",
        )
        for prefix, src in (("val", val_r), ("test", test_r)):
            for col in metric_cols:
                if col in src:
                    val = src[col]
                    row[f"{prefix}_{col}"] = int(val) if col in ("tn", "fp", "fn", "tp", "n_samples") else float(val)
        summary_rows.append(row)

        # Tach rieng Cover vs WOW & Cover vs S-UNIWARD tren Test
        method_sub = sub[sub["split"].str.startswith("test_Cover_vs_")]
        for _, m_row in method_sub.iterrows():
            method_name = str(m_row["split"]).replace("test_Cover_vs_", "")
            per_method_rows.append({
                "run_name": run_name,
                "configuration": f"{run_name}_{short_thr}",
                "balance_mode": row["balance_mode"],
                "threshold_metric": thr_metric,
                "embed_method": method_name,
                "threshold": float(m_row["threshold"]),
                "n_samples": int(m_row["n_samples"]),
                "accuracy": float(m_row["accuracy"]),
                "precision": float(m_row["precision"]),
                "recall": float(m_row["recall"]),
                "f1": float(m_row["f1"]),
                "roc_auc": float(m_row["roc_auc"]),
                "balanced_accuracy": float(m_row["balanced_accuracy"]),
                "fpr": float(m_row["fpr"]),
                "specificity": float(m_row["specificity"]),
                "tn": int(m_row["tn"]),
                "fp": int(m_row["fp"]),
                "fn": int(m_row["fn"]),
                "tp": int(m_row["tp"]),
            })

    return summary_rows, per_method_rows


def select_best_on_validation(summary_df: pd.DataFrame) -> Dict[str, Any]:
    """Chon cau hinh tot nhat CHI DUA TREN tap Validation (khong nhin Test)."""
    if summary_df.empty:
        raise ValueError("Khong co thi nghiem nao de lua chon.")

    ranked = summary_df.sort_values(
        by=["val_balanced_accuracy", "val_roc_auc", "val_fpr"],
        ascending=[False, False, True],
        kind="mergesort",
    ).reset_index(drop=True)
    best = ranked.iloc[0]
    return {
        "selection_criterion": "Validation Balanced Accuracy (tie-break: Validation ROC-AUC desc, Validation FPR asc)",
        "selected_configuration": str(best["configuration"]),
        "run_name": str(best["run_name"]),
        "balance_mode": str(best["balance_mode"]),
        "sampler_mode": str(best["sampler_mode"]),
        "threshold_metric": str(best["threshold_metric"]),
        "threshold": float(best["threshold"]),
        "val_balanced_accuracy": float(best["val_balanced_accuracy"]),
        "val_roc_auc": float(best["val_roc_auc"]),
        "val_fpr": float(best["val_fpr"]),
        "val_specificity": float(best["val_specificity"]),
        "val_recall": float(best["val_recall"]),
        "test_balanced_accuracy_reported": float(best["test_balanced_accuracy"]),
        "test_roc_auc_reported": float(best["test_roc_auc"]),
        "test_fpr_reported": float(best["test_fpr"]),
        "test_specificity_reported": float(best["test_specificity"]),
        "test_recall_reported": float(best["test_recall"]),
    }


def _plot_comparisons(
    summary_df: pd.DataFrame,
    per_method_df: pd.DataFrame,
    run_dirs: List[Path],
    comp_dir: Path,
) -> None:
    # 1. Bar chart so sanh FPR, Balanced Accuracy, Recall, ROC-AUC tren Test
    labels = summary_df["configuration"].tolist()
    x = np.arange(len(labels))
    width = 0.2

    fig, ax = plt.subplots(figsize=(max(9.0, len(labels) * 1.35), 5.0))
    ax.bar(x - 1.5 * width, summary_df["test_balanced_accuracy"], width, label="Balanced Acc", color="#1f77b4")
    ax.bar(x - 0.5 * width, summary_df["test_fpr"], width, label="FPR (thap la tot)", color="#d62728")
    ax.bar(x + 0.5 * width, summary_df["test_recall"], width, label="Recall (Stego)", color="#2ca02c")
    ax.bar(x + 1.5 * width, summary_df["test_roc_auc"], width, label="ROC-AUC", color="#9467bd")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=8.5)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title("So sanh Image CNN (Yedroudj-Net) tren tap Test co dinh")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(ncol=4, loc="upper center")
    fig.tight_layout()
    fig.savefig(comp_dir / "comparison_fpr_balacc.png", dpi=150)
    plt.close(fig)

    # 2. Overlaid ROC Curves cua cac mo hinh (moi run_dir 1 duong cong)
    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    plotted = False
    for rdir in run_dirs:
        pred_csv = rdir / "test_predictions.csv"
        if not pred_csv.is_file():
            continue
        pdf = pd.read_csv(pred_csv)
        y_true = pdf["label"].to_numpy(int)
        y_score = pdf["score"].to_numpy(float)
        if len(np.unique(y_true)) < 2:
            continue
        fpr, tpr, _ = roc_points(y_true, y_score)
        auc_rows = summary_df[summary_df["run_name"] == rdir.name]
        auc_txt = f"{float(auc_rows['test_roc_auc'].iloc[0]):.4f}" if not auc_rows.empty else ""
        ax.plot(fpr, tpr, linewidth=2, label=f"{rdir.name} (AUC={auc_txt})")
        plotted = True

    if plotted:
        ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random")
        ax.set(title="ROC Curve Comparison (Test Set)", xlabel="False Positive Rate", ylabel="True Positive Rate")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower right", fontsize=8.5)
        fig.tight_layout()
        fig.savefig(comp_dir / "comparison_roc.png", dpi=150)
    plt.close(fig)

    # 3. Tach rieng WOW vs S-UNIWARD (chi lay bien the Balanced Accuracy de gon)
    if not per_method_df.empty:
        ba_only = per_method_df[per_method_df["threshold_metric"] == "balanced_accuracy"]
        if not ba_only.empty:
            piv_bal = ba_only.pivot(index="run_name", columns="embed_method", values="balanced_accuracy")
            piv_fpr = ba_only.pivot(index="run_name", columns="embed_method", values="fpr")
            fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4))
            piv_bal.plot(kind="bar", ax=axes[0], rot=20)
            axes[0].set(title="Balanced Accuracy theo thuat toan (BA thr)", ylabel="Balanced Accuracy", ylim=(0.0, 1.05))
            axes[0].grid(True, axis="y", alpha=0.3)

            piv_fpr.plot(kind="bar", ax=axes[1], rot=20)
            axes[1].set(title="FPR theo thuat toan (BA thr)", ylabel="False Positive Rate", ylim=(0.0, 1.05))
            axes[1].grid(True, axis="y", alpha=0.3)
            fig.tight_layout()
            fig.savefig(comp_dir / "comparison_per_method.png", dpi=150)
            plt.close(fig)


def summarize_optimization_runs(
    results_dir: Path,
    checkpoint_root: Optional[Path] = None,
    export_best_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    run_dirs = _find_run_dirs(results_dir)
    if not run_dirs:
        raise FileNotFoundError(f"Khong tim thay thu muc thi nghiem nao chua threshold_comparison.csv trong {results_dir}")

    summary_rows: List[Dict[str, Any]] = []
    per_method_rows: List[Dict[str, Any]] = []
    for rdir in run_dirs:
        s_rows, m_rows = _flatten_experiment_rows(rdir)
        summary_rows.extend(s_rows)
        per_method_rows.extend(m_rows)

    summary_df = pd.DataFrame(summary_rows)
    per_method_df = pd.DataFrame(per_method_rows)
    selection = select_best_on_validation(summary_df)

    comp_dir = results_dir / "comparison"
    comp_dir.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(comp_dir / "experiment_summary.csv", index=False)
    (comp_dir / "experiment_summary.json").write_text(
        json.dumps(summary_rows, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if not per_method_df.empty:
        per_method_df.to_csv(comp_dir / "per_method_summary.csv", index=False)
    (comp_dir / "selection.json").write_text(json.dumps(selection, indent=2, ensure_ascii=False), encoding="utf-8")

    _plot_comparisons(summary_df, per_method_df, run_dirs, comp_dir)

    # Export checkpoint & config cua cau hinh thang giai (chon tren Validation) cho TV5
    if export_best_dir is not None and checkpoint_root is not None:
        win_run = selection["run_name"]
        win_thr_suffix = "ba" if selection["threshold_metric"] == "balanced_accuracy" else "f1"
        src_ckpt = checkpoint_root / win_run / "best_model.pth"
        src_cfg = results_dir / win_run / f"yedroudj_config_{win_thr_suffix}.json"
        if not src_cfg.is_file():
            src_cfg = results_dir / win_run / "yedroudj_config.json"

        if src_ckpt.is_file() and src_cfg.is_file():
            export_best_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_ckpt, export_best_dir / "best_model.pth")
            shutil.copy2(src_cfg, export_best_dir / "yedroudj_config.json")
            (export_best_dir / "selection.json").write_text(
                json.dumps(selection, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            print(f"[Export] Da xuat model tot nhat ({selection['selected_configuration']}) toi {export_best_dir}")
        else:
            print(f"[Warning] Khong tim thay checkpoint/config de export: {src_ckpt} | {src_cfg}")

    return selection


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Tong hop ket qua toi uu Image CNN (Giai doan 3).")
    p.add_argument("--results-dir", default="results/image_cnn/optimization")
    p.add_argument("--checkpoint-root", default=None)
    p.add_argument("--export-best-dir", default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    selection = summarize_optimization_runs(
        results_dir=Path(args.results_dir),
        checkpoint_root=Path(args.checkpoint_root) if args.checkpoint_root else None,
        export_best_dir=Path(args.export_best_dir) if args.export_best_dir else None,
    )
    print("\n=== LUA CHON TOT NHAT (TREN VALIDATION) ===")
    print(json.dumps(selection, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
