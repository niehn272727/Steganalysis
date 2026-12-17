"""Build the final StegaDetect benchmark report."""

import csv
import json
import math
from pathlib import Path

from inference.stage3_view import (
    load_stage3,
    normalize_metrics,
)
from inference.external_final_view import load_external_final

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FINAL = RESULTS / "final_integration"
OUTPUT = FINAL / "benchmark"

BASELINE_REPORT = (
    RESULTS / "system_benchmark"
    / "report/20261208T061153020437Z/all_metrics.csv"
)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def read_json(path):
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"Empty report: {path}")

    fields = list(dict.fromkeys(
        key for row in rows for key in row
    ))

    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def divide(a, b):
    return a / b if b else 0.0


def checked_metrics(raw):
    m = normalize_metrics(raw)

    tn, fp, fn, tp = (
        m["tn"], m["fp"], m["fn"], m["tp"]
    )

    if min(tn, fp, fn, tp) < 0:
        raise ValueError("Negative confusion count")

    n = tn + fp + fn + tp

    precision = divide(tp, tp + fp)
    recall = divide(tp, tp + fn)
    specificity = divide(tn, tn + fp)

    expected = {
        "accuracy": divide(tn + tp, n),
        "precision": precision,
        "recall": recall,
        "f1": divide(
            2 * precision * recall,
            precision + recall
        ),
        "specificity": specificity,
        "balanced_accuracy": (
            specificity + recall
        ) / 2,
        "fpr": divide(fp, tn + fp),
        "fnr": divide(fn, fn + tp),
    }

    for key, value in expected.items():
        if not math.isclose(
            m[key], value,
            abs_tol=1e-8, rel_tol=0
        ):
            raise ValueError(f"Metric mismatch: {key}")

    m["detection_error"] = (
        m["fpr"] + m["fnr"]
    ) / 2

    return m


def build_row(
    model_id, name, modality, stage,
    group, experiment, raw, source,
    status, validation_ba=None
):
    return {
        "model_id": model_id,
        "model_name": name,
        "modality": modality,
        "stage": stage,
        "comparison_group": group,
        "experiment": experiment,
        "status": status,
        "validation_ba": validation_ba,
        **checked_metrics(raw),
        "source": str(source.relative_to(ROOT)),
    }


def load_baseline():
    rows = []

    for raw in read_csv(BASELINE_REPORT):
        modality = raw["modality"]

        group = (
            "image_pilot" if modality == "image"
            else "audio_full"
        )

        rows.append(build_row(
            raw["model_id"],
            raw["model_name"],
            modality,
            "baseline",
            group,
            "baseline",
            raw,
            BASELINE_REPORT,
            "historical_system_benchmark",
        ))

    return rows


def load_pilot():
    path = (
        RESULTS / "image_ml_optimization"
        / "pilot/comparison/experiment_summary.csv"
    )

    selected = {
        "SPAM": ("E5_balanced_ba", "spam_optimized"),
        "SRM": ("E3_baseline_ba", "srm_optimized"),
    }

    rows = []

    for raw in read_csv(path):
        feature = raw["feature_extractor"].upper()

        if feature not in selected:
            continue

        experiment, model_id = selected[feature]

        if raw["configuration"] != experiment:
            continue

        test = {
            key[5:]: value
            for key, value in raw.items()
            if key.startswith("test_")
        }

        rows.append(build_row(
            model_id,
            f"{feature} + XGBoost (Pilot)",
            "image",
            "pilot",
            "image_pilot",
            experiment,
            test,
            path,
            "historical_pilot",
            float(raw["validation_balanced_accuracy"]),
        ))

    if len(rows) != 2:
        raise ValueError("Expected two selected pilot models")

    return rows


def load_cnn_baseline_full():
    from sklearn.metrics import roc_auc_score

    path = (
        RESULTS / "image_cnn"
        / "baseline_all_1000_tv5/test_predictions.csv"
    )

    rows = read_csv(path)

    labels = [int(r["label"]) for r in rows]
    predictions = [int(r["pred_label"]) for r in rows]
    scores = [float(r["score"]) for r in rows]

    threshold = 0.3107031583786011

    if len(rows) != 4500:
        raise ValueError("CNN baseline sample mismatch")

    if any(y not in (0, 1) for y in labels + predictions):
        raise ValueError("Invalid CNN label")

    if any(not 0 <= s <= 1 for s in scores):
        raise ValueError("Invalid CNN score")

    if any(
        p != int(s >= threshold)
        for p, s in zip(predictions, scores)
    ):
        raise ValueError("CNN baseline threshold mismatch")

    tn = sum(y == 0 and p == 0
             for y, p in zip(labels, predictions))
    fp = sum(y == 0 and p == 1
             for y, p in zip(labels, predictions))
    fn = sum(y == 1 and p == 0
             for y, p in zip(labels, predictions))
    tp = sum(y == 1 and p == 1
             for y, p in zip(labels, predictions))

    precision = divide(tp, tp + fp)
    recall = divide(tp, tp + fn)

    raw = {
        "tn": tn, "fp": fp,
        "fn": fn, "tp": tp,
        "accuracy": divide(tn + tp, len(rows)),
        "precision": precision,
        "recall": recall,
        "f1": divide(
            2 * precision * recall,
            precision + recall
        ),
        "roc_auc": roc_auc_score(labels, scores),
        "threshold": threshold,
    }

    return build_row(
        "cnn_baseline_tv5",
        "Yedroudj-Net (Baseline TV5)",
        "image",
        "baseline",
        "image_full",
        "baseline_all_1000_tv5",
        raw,
        path,
        "historical_research",
    )


def load_final_models():
    data = load_stage3()

    sources = {
        "spam_full": (
            RESULTS / "image_ml_optimization"
            / "full/spam/E3_baseline_ba/metrics.json"
        ),
        "srm_full": (
            RESULTS / "image_ml_optimization"
            / "full/srm/E3_baseline_ba/metrics.json"
        ),
        "cnn_full": (
            RESULTS / "image_cnn"
            / "optimization/comparison/experiment_summary.csv"
        ),
        "audio_optimized": (
            RESULTS / "tables/audio"
            / "optimization/test_metrics.csv"
        ),
    }

    rows = []
    verification = []

    for model in data["models"]:
        model_id = model["model_id"]

        deployment = model["deployment_status"]

        if model["verified"]:
            status = "verified_inference"
        elif deployment == "PASS_WITH_WARNING":
            status = "deployment_with_warning"
        elif deployment == "PENDING":
            status = "research_only"
        else:
            raise ValueError(
                f"Unexpected deployment status: {deployment}"
            )

        rows.append(build_row(
            model_id,
            model["name"],
            model["modality"],
            "stage3",
            model["modality"] + "_full",
            model["experiment"],
            model["test"],
            sources[model_id],
            status,
            model["validation"]["balanced_accuracy"],
        ))

        v = model["verification"] or {}

        verification.append({
            "model_id": model_id,
            "status": deployment,
            "strict_status": v.get("status", "PENDING"),
            "score_tolerance": v.get("score_tolerance", 1e-6)
                if v else None,
            "metric_origin": (
                "original_gpu_experiment"
                if model_id == "cnn_full"
                else "original_experiment"
            ),
            "total_samples": model["test"]["samples"],
            "score_matches": v.get("score_matches"),
            "label_matches": v.get("label_matches"),
            "max_score_difference":
                v.get("max_score_difference"),
            "threshold": model["test"]["threshold"],
        })

    return rows, verification


def main():
    audit = read_json(
        OUTPUT / "sample_audit_summary.json"
    )

    if audit["status"] != "PASS":
        raise ValueError("Sample audit must pass first")

    baseline = load_baseline()
    pilot = load_pilot()
    final, verification = load_final_models()

    rows = (
        baseline + pilot
        + [load_cnn_baseline_full()]
        + final
    )

    expected_groups = {
        "image_pilot": (5, 81),
        "image_full": (4, 4500),
        "audio_full": (3, 3060),
    }

    if len({r["model_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate model ID")

    for group, (count, samples) in expected_groups.items():
        subset = [
            r for r in rows
            if r["comparison_group"] == group
        ]

        if len(subset) != count:
            raise ValueError(f"Model count mismatch: {group}")

        if any(r["samples"] != samples for r in subset):
            raise ValueError(f"Sample count mismatch: {group}")

    external = load_external_final()

    OUTPUT.mkdir(parents=True, exist_ok=True)

    write_csv(OUTPUT / "all_metrics.csv", rows)

    for group in expected_groups:
        write_csv(
            OUTPUT / f"{group}_comparison.csv",
            [r for r in rows
             if r["comparison_group"] == group]
        )

    write_csv(
        OUTPUT / "inference_consistency.csv",
        verification
    )

    write_csv(
        OUTPUT / "external_cover_metrics.csv",
        external["models"]
    )

    verified = [
        r for r in verification
        if r["strict_status"] == "PASS"
        and r["status"] == "PASS"
    ]

    assessed = [
        r for r in verification
        if r["status"] in ("PASS", "PASS_WITH_WARNING")
    ]

    warnings = [
        r["model_id"] for r in verification
        if r["status"] == "PASS_WITH_WARNING"
    ]

    pending = [
        r["model_id"] for r in verification
        if r["status"] == "PENDING"
    ]

    if len(assessed) + len(pending) != len(verification):
        raise ValueError("Unexpected verification status")

    summary = {
        "status": (
            "PARTIAL" if pending
            else "COMPLETE_WITH_WARNING" if warnings
            else "COMPLETE"
        ),
        "metric_validation": "PASS",
        "sample_audit": audit["status"],
        "sample_audit_checks": audit["total_checks"],
        "total_configurations": len(rows),
        "groups": {
            group: {
                "configurations": count,
                "samples_per_configuration": samples,
            }
            for group, (count, samples)
            in expected_groups.items()
        },
        "stage3_models": len(final),
        "verified_stage3_models": len(verified),
        "verified_predictions": sum(
            r["label_matches"] for r in verified
        ),
        "assessed_models": len(assessed),
        "assessed_predictions": sum(
            r["total_samples"] for r in assessed
        ),
        "matched_predictions": sum(
            r["label_matches"] for r in assessed
        ),
        "warning_models": warnings,
        "pending_models": pending,
        "external": external["summary"],
    }

    with (OUTPUT / "summary.json").open(
        "w", encoding="utf-8"
    ) as f:
        json.dump(summary, f, indent=2)

    print("FINAL BENCHMARK SUMMARY")
    print(json.dumps(summary, indent=2))

    for group in expected_groups:
        print("\nGROUP:", group)

        for row in rows:
            if row["comparison_group"] != group:
                continue

            print(
                row["model_id"],
                f"BA={row['balanced_accuracy']:.4f}",
                f"FPR={row['fpr']:.4f}",
                f"AUC={row['roc_auc']:.4f}",
                row["status"],
            )


if __name__ == "__main__":
    main()
