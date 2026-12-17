"""Collect inference timing with explicit measurement scopes."""

import csv
import json
import math
from pathlib import Path

from inference.stage3_view import load_stage3

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FINAL = RESULTS / "final_integration"
OUTPUT = FINAL / "benchmark"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def read_json(path):
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def optional_float(value):
    if value is None or value == "":
        return None

    value = float(value)

    if not math.isfinite(value) or value < 0:
        raise ValueError("Invalid inference timing")

    return value


def build_row(
    model_id, modality, scope,
    samples, raw, source, status
):
    row = {
        "model_id": model_id,
        "modality": modality,
        "measurement_scope": scope,
        "samples": int(samples),
        "mean_inference_ms": optional_float(
            raw.get("mean_inference_ms")
        ),
        "median_inference_ms": optional_float(
            raw.get("median_inference_ms")
        ),
        "p95_inference_ms": optional_float(
            raw.get("p95_inference_ms")
        ),
        "total_time_sec": optional_float(
            raw.get("total_time_sec")
        ),
        "status": status,
        "source": str(source.relative_to(ROOT)),
    }

    if row["samples"] <= 0:
        raise ValueError("Invalid sample count")

    return row


def main():
    rows = []

    stage3 = load_stage3()

    assessed = {
        model["model_id"]: model
        for model in stage3["models"]
    }

    baseline = (
        RESULTS / "system_benchmark"
        / "report/20261208T061153020437Z/all_metrics.csv"
    )

    for raw in read_csv(baseline):
        rows.append(build_row(
            raw["model_id"],
            raw["modality"],
            "historical_system_benchmark",
            raw["samples"],
            raw,
            baseline,
            "MEASURED",
        ))

    sources = {
        "spam_full": (
            "image",
            FINAL / "image_ml/spam_full/summary.json",
            4500,
        ),
        "srm_full": (
            "image",
            FINAL / "image_ml/srm_full/summary.json",
            4500,
        ),
        "cnn_full": (
            "image",
            FINAL / "image_cnn/cnn_full/summary.json",
            4500,
        ),
        "audio_optimized": (
            "audio",
            FINAL / "audio/summary.json",
            3060,
        ),
    }

    for model_id, (modality, path, samples) in sources.items():
        if path.is_file():
            raw = read_json(path)

            model = assessed[model_id]
            verification = model["verification"]
            deployment = model["deployment_status"]

            if deployment not in (
                "PASS", "PASS_WITH_WARNING"
            ):
                raise ValueError(
                    "Deployment assessment did not pass"
                )

            if verification["status"] != raw["status"]:
                raise ValueError(
                    "Verification status mismatch"
                )

            if deployment == "PASS_WITH_WARNING":
                if model_id != "cnn_full":
                    raise ValueError(
                        "Unexpected deployment warning"
                    )

                if raw["status"] != "FAIL":
                    raise ValueError(
                        "Unexpected strict status"
                    )

            elif raw["status"] != "PASS":
                raise ValueError(
                    "Strict verification did not pass"
                )

            if raw["model_id"] != model_id:
                raise ValueError("Model ID mismatch")

            if raw["total_samples"] != samples:
                raise ValueError("Sample count mismatch")

            status = "MEASURED"

        else:
            raw = {}
            status = "PENDING"

        rows.append(build_row(
            model_id,
            modality,
            "stage3_inference_verification",
            samples,
            raw,
            path,
            status,
        ))

    external = FINAL / "external/all_metrics.csv"

    for raw in read_csv(external):
        status = (
            "MEASURED"
            if raw.get("mean_inference_ms")
            else "NOT_AVAILABLE"
        )

        rows.append(build_row(
            raw["model_id"],
            raw["modality"],
            "external_cover_benchmark",
            raw["samples"],
            raw,
            external,
            status,
        ))

    OUTPUT.mkdir(parents=True, exist_ok=True)

    path = OUTPUT / "latency_comparison.csv"

    with path.open(
        "w", encoding="utf-8", newline=""
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "total_records": len(rows),
        "measured": sum(
            r["status"] == "MEASURED" for r in rows
        ),
        "pending": sum(
            r["status"] == "PENDING" for r in rows
        ),
        "not_available": sum(
            r["status"] == "NOT_AVAILABLE" for r in rows
        ),
        "measurement_scopes": sorted({
            r["measurement_scope"] for r in rows
        }),
        "unit": "milliseconds_per_sample",
        "classifier_only_timing_included": False,
        "cross_scope_ranking_allowed": False,
    }

    with (OUTPUT / "latency_summary.json").open(
        "w", encoding="utf-8"
    ) as f:
        json.dump(summary, f, indent=2)

    for scope in summary["measurement_scopes"]:
        print("\nSCOPE:", scope)

        for row in rows:
            if row["measurement_scope"] != scope:
                continue

            mean = row["mean_inference_ms"]
            p95 = row["p95_inference_ms"]

            print(
                row["model_id"],
                "mean =",
                f"{mean:.4f}" if mean is not None else "N/A",
                "p95 =",
                f"{p95:.4f}" if p95 is not None else "N/A",
                row["status"],
            )

    print("\nLATENCY SUMMARY")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
