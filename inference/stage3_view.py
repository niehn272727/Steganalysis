"""Stage 3 evaluation dashboard data loader."""

import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FINAL = RESULTS / "final_integration"

METRICS = (
    "accuracy", "precision", "recall",
    "f1", "roc_auc",
)


def read_json(path):
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def read_row(path, key, value):
    with path.open(encoding="utf-8", newline="") as f:
        rows = [
            row for row in csv.DictReader(f)
            if row[key] == value
        ]

    if len(rows) != 1:
        raise ValueError(f"Expected one row: {path}: {value}")

    return rows[0]


def normalize_metrics(raw):
    result = {
        key: float(raw[key])
        for key in METRICS
    }

    for key in ("tn", "fp", "fn", "tp"):
        result[key] = int(raw[key])

    tn = result["tn"]
    fp = result["fp"]
    fn = result["fn"]
    tp = result["tp"]

    result["samples"] = tn + fp + fn + tp
    result["specificity"] = tn / (tn + fp)
    result["fpr"] = fp / (tn + fp)
    result["fnr"] = fn / (fn + tp)

    result["balanced_accuracy"] = (
        result["specificity"] + result["recall"]
    ) / 2

    result["threshold"] = float(raw["threshold"])

    for key in (
        *METRICS, "specificity", "fpr",
        "fnr", "balanced_accuracy", "threshold"
    ):
        if not 0 <= result[key] <= 1:
            raise ValueError(f"Invalid metric: {key}")

    for key in ("specificity", "fpr", "balanced_accuracy"):
        if key in raw:
            if not math.isclose(
                result[key], float(raw[key]),
                abs_tol=1e-8, rel_tol=0
            ):
                raise ValueError(f"Metric mismatch: {key}")

    return result


def load_verification(path, model_id, test):
    if not path.is_file():
        return None

    data = read_json(path)

    if data["model_id"] != model_id:
        raise ValueError("Verification model mismatch")

    if data["total_samples"] != test["samples"]:
        raise ValueError("Verification sample mismatch")

    if not math.isclose(
        data["threshold"], test["threshold"],
        abs_tol=1e-12, rel_tol=0
    ):
        raise ValueError("Verification threshold mismatch")

    if model_id == "cnn_full":
        assessment = read_json(
            path.parent / "deployment_assessment.json"
        )

        n = test["samples"]
        tolerance = 1e-3

        if (
            assessment["model_id"] != model_id
            or assessment["total_samples"] != n
            or assessment["threshold"] != data["threshold"]
            or assessment["score_tolerance"] != tolerance
            or assessment["strict_consistency"] != data["status"]
            or assessment["threshold_modified"] is not False
            or data["score_matches"] != n
            or assessment["score_matches"] != n
            or assessment["label_matches"] != data["label_matches"]
            or not 0 <= data["max_score_difference"] <= tolerance
            or data["label_matches"] / n < 0.999
            or assessment["label_mismatches"] != n - data["label_matches"]
            or assessment["near_threshold_mismatches"] != n - data["label_matches"]
        ):
            raise ValueError("CNN deployment assessment failed")

        expected_status = (
            "PASS" if data["label_matches"] == n
            else "PASS_WITH_WARNING"
        )

        if assessment["deployment_status"] != expected_status:
            raise ValueError("CNN deployment status mismatch")

        for key in (*METRICS, "balanced_accuracy",
                    "specificity", "fpr", "fnr",
                    "tn", "fp", "fn", "tp"):
            if not math.isclose(
                assessment["original_metrics"][key],
                test[key],
                abs_tol=1e-8, rel_tol=0
            ):
                raise ValueError(f"CNN original metric mismatch: {key}")

        return {
            **data,
            "strict_consistency": data["status"],
            "deployment_status": expected_status,
            "assessment": assessment,
            "engine_metrics": normalize_metrics({
                **assessment["engine_metrics"],
                "threshold": data["threshold"],
            }),
        }

    if (
        data["status"] != "PASS"
        or data["score_matches"] != test["samples"]
        or data["label_matches"] != test["samples"]
        or not 0 <= data["max_score_difference"] <= 1e-6
    ):
        raise ValueError("Inference verification failed")

    return data


def build_model(
    model_id, name, modality, experiment,
    validation, test, verification_path
):
    validation = normalize_metrics(validation)
    test = normalize_metrics(test)

    verification = load_verification(
        verification_path, model_id, test
    )

    return {
        "model_id": model_id,
        "name": name,
        "modality": modality,
        "experiment": experiment,
        "validation": validation,
        "test": test,
        "verification": verification,
        "verified": (
            verification is not None
            and verification["status"] == "PASS"
        ),
        "deployment_status": (
            verification.get(
                "deployment_status",
                verification["status"]
            )
            if verification else "PENDING"
        ),
    }


def load_image_ml(feature):
    experiment = "E3_baseline_ba"
    model_id = f"{feature}_full"

    path = (
        RESULTS / "image_ml_optimization"
        / "full" / feature / experiment
        / "metrics.json"
    )

    data = read_json(path)

    return build_model(
        model_id,
        data["model_name"] + " (Full E3)",
        "image",
        experiment,
        data["validation_metrics"],
        data["test_metrics"],
        FINAL / "image_ml" / model_id / "summary.json",
    )


def load_cnn():
    base = (
        RESULTS / "image_cnn"
        / "optimization" / "comparison"
    )

    selection = read_json(base / "selection.json")
    experiment = selection["selected_configuration"]

    row = read_row(
        base / "experiment_summary.csv",
        "configuration",
        experiment,
    )

    validation = {
        key[4:]: value
        for key, value in row.items()
        if key.startswith("val_")
    }

    test = {
        key[5:]: value
        for key, value in row.items()
        if key.startswith("test_")
    }

    validation["threshold"] = row["threshold"]
    test["threshold"] = row["threshold"]

    return build_model(
        "cnn_full",
        "Yedroudj-Net (Full E1)",
        "image",
        experiment,
        validation,
        test,
        FINAL / "image_cnn" / "cnn_full" / "summary.json",
    )


def load_audio():
    base = RESULTS / "tables" / "audio" / "optimization"

    selection = read_json(base / "selection.json")
    experiment = selection["selected_experiment"]

    validation = read_row(
        base / "validation_metrics.csv",
        "experiment",
        experiment,
    )

    test = read_row(
        base / "test_metrics.csv",
        "experiment",
        experiment,
    )

    return build_model(
        "audio_optimized",
        "Audio XGBoost (E4 Optimized)",
        "audio",
        experiment,
        validation,
        test,
        FINAL / "audio" / "summary.json",
    )


def load_stage3():
    models = [
        load_image_ml("spam"),
        load_image_ml("srm"),
        load_cnn(),
        load_audio(),
    ]

    verified = [
        model for model in models
        if model["verified"]
    ]

    assessed = [
        m for m in models
        if m["verification"] is not None
    ]

    warnings = [
        m for m in models
        if m["deployment_status"] == "PASS_WITH_WARNING"
    ]

    return {
        "assessed_models": len(assessed),
        "assessed_predictions": sum(
            m["verification"]["total_samples"]
            for m in assessed
        ),
        "matched_predictions": sum(
            m["verification"]["label_matches"]
            for m in assessed
        ),
        "warning_models": [
            m["model_id"] for m in warnings
        ],
        "version": "STAGE 3 - FULL DATASET",
        "models": models,
        "image": [
            m for m in models
            if m["modality"] == "image"
        ],
        "audio": [
            m for m in models
            if m["modality"] == "audio"
        ],
        "total_models": len(models),
        "verified_models": len(verified),
        "verified_predictions": sum(
            m["verification"]["total_samples"]
            for m in verified
        ),
        "pending_models": [
            m["model_id"] for m in models
            if m["verification"] is None
        ],
        "image_test_samples": models[0]["test"]["samples"],
        "audio_test_samples": models[-1]["test"]["samples"],
    }
