import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    balanced_accuracy_score,
    confusion_matrix,
)

ROOT = Path(__file__).resolve().parents[1]

OUTPUT = (
    ROOT / "results/final_integration"
    / "image_cnn/cnn_full"
)


def calculate_metrics(y, labels, scores):
    tn, fp, fn, tp = confusion_matrix(
        y, labels, labels=[0, 1]
    ).ravel()

    return {
        "accuracy": float(accuracy_score(y, labels)),
        "precision": float(precision_score(y, labels)),
        "recall": float(recall_score(y, labels)),
        "f1": float(f1_score(y, labels)),
        "roc_auc": float(roc_auc_score(y, scores)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y, labels)
        ),
        "specificity": float(tn / (tn + fp)),
        "fpr": float(fp / (tn + fp)),
        "fnr": float(fn / (fn + tp)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def main():
    summary = json.loads(
        (OUTPUT / "summary.json").read_text()
    )

    data = pd.read_csv(
        OUTPUT / "inference_consistency.csv"
    )

    threshold = summary["threshold"]
    tolerance = 1e-3

    assert len(data) == 4500
    assert data["sample_id"].is_unique

    assert abs(
        threshold - 0.5282148122787476
    ) <= 1e-12

    assert data["true_label"].value_counts().to_dict() == {
        0: 1500,
        1: 3000,
    }

    for column in ["benchmark_score", "engine_score"]:
        assert np.isfinite(data[column]).all()
        assert data[column].between(0, 1).all()

    difference = abs(
        data["engine_score"] - data["benchmark_score"]
    )

    score_match = difference <= tolerance

    label_match = (
        data["engine_label"] == data["benchmark_label"]
    )

    assert (
        (data["engine_score"] >= threshold).astype(int)
        == data["engine_label"]
    ).all()

    assert (
        (data["benchmark_score"] >= threshold).astype(int)
        == data["benchmark_label"]
    ).all()

    assert int(score_match.sum()) == summary["score_matches"]
    assert int(label_match.sum()) == summary["label_matches"]

    mismatches = data.loc[~label_match].copy()

    near_threshold = (
        (
            abs(mismatches["benchmark_score"] - threshold)
            <= tolerance
        )
        & (
            abs(mismatches["engine_score"] - threshold)
            <= tolerance
        )
    )

    agreement = float(label_match.mean())

    accepted = (
        bool(score_match.all())
        and agreement >= 0.999
        and bool(near_threshold.all())
    )

    if not accepted:
        status = "FAIL"
    elif len(mismatches):
        status = "PASS_WITH_WARNING"
    else:
        status = "PASS"

    y = data["true_label"]

    original = calculate_metrics(
        y,
        data["benchmark_label"],
        data["benchmark_score"],
    )

    engine = calculate_metrics(
        y,
        data["engine_label"],
        data["engine_score"],
    )

    report = {
        "model_id": "cnn_full",
        "total_samples": len(data),
        "threshold": threshold,
        "score_tolerance": tolerance,
        "minimum_label_agreement": 0.999,
        "score_matches": int(score_match.sum()),
        "label_matches": int(label_match.sum()),
        "label_agreement": agreement,
        "label_mismatches": len(mismatches),
        "near_threshold_mismatches": int(
            near_threshold.sum()
        ),
        "max_score_difference": float(difference.max()),
        "strict_consistency": summary["status"],
        "deployment_status": status,
        "acceptance_policy": "post_hoc_deployment_assessment",
        "threshold_modified": False,
        "original_metrics": original,
        "engine_metrics": engine,
        "metric_differences": {
            key: engine[key] - original[key]
            for key in original
        },
    }

    (OUTPUT / "deployment_assessment.json").write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )

    pd.DataFrame({
        "tv3_gpu": original,
        "engine_cpu": engine,
        "difference": report["metric_differences"],
    }).rename_axis("metric").to_csv(
        OUTPUT / "deployment_metrics.csv",
        lineterminator="\n",
    )

    print(json.dumps(report, indent=2))

    assert accepted, "Deployment assessment failed"

    print("\nDEPLOYMENT ASSESSMENT:", status)


if __name__ == "__main__":
    main()
