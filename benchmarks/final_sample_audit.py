"""Audit sample consistency for the final benchmark."""

import csv
import json
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "final_integration" / "benchmark"

REPORT = (
    RESULTS / "system_benchmark"
    / "report" / "20261208T061153020437Z"
    / "all_metrics.csv"
)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load_samples(path, model=None):
    rows = read_csv(path)

    if model is not None:
        rows = [r for r in rows if r["model"] == model]

    if not rows:
        raise ValueError(f"Empty predictions: {path}")

    samples = {}

    for row in rows:
        sample_id = row["sample_id"]
        label = int(row["label"])
        group_id = row["group_id"]

        if not sample_id or not group_id:
            raise ValueError(f"Missing sample/group ID: {path}")

        if label not in (0, 1):
            raise ValueError(f"Invalid label: {sample_id}")

        if "true_label" in row:
            if int(row["true_label"]) != label:
                raise ValueError(f"Label mismatch: {sample_id}")

        if "split" in row and row["split"] != "test":
            raise ValueError(f"Non-test sample: {sample_id}")

        if sample_id in samples:
            raise ValueError(f"Duplicate sample: {sample_id}")

        samples[sample_id] = (label, group_id)

    return samples


def compare(reference, candidate, expected):
    reference_ids = set(reference)
    candidate_ids = set(candidate)
    common = reference_ids & candidate_ids

    mismatches = [
        sid for sid in common
        if reference[sid] != candidate[sid]
    ]

    result = {
        "reference_samples": len(reference),
        "candidate_samples": len(candidate),
        "common_samples": len(common),
        "missing_samples": len(reference_ids - candidate_ids),
        "extra_samples": len(candidate_ids - reference_ids),
        "label_or_group_mismatches": len(mismatches),
    }

    passed = (
        len(reference) == expected
        and len(candidate) == expected
        and reference_ids == candidate_ids
        and not mismatches
    )

    result["status"] = "PASS" if passed else "FAIL"

    return result


def main():
    baseline_runs = {
        row["model_id"]: (
            RESULTS / "system_benchmark"
            / row["model_id"]
            / row["run_id"]
            / "predictions.csv"
        )
        for row in read_csv(REPORT)
    }

    ml = RESULTS / "image_ml_optimization"
    cnn = RESULTS / "image_cnn"
    audio = RESULTS / "tables" / "audio"

    groups = {
        "image_pilot": {
            "expected": 81,
            "models": {
                "spam": load_samples(baseline_runs["spam"]),
                "srm": load_samples(baseline_runs["srm"]),
                "cnn": load_samples(baseline_runs["cnn"]),
                "spam_optimized": load_samples(
                    ml / "pilot/spam/E5_balanced_ba/predictions.csv"
                ),
                "srm_optimized": load_samples(
                    ml / "pilot/srm/E3_baseline_ba/predictions.csv"
                ),
            },
        },
        "image_full": {
            "expected": 4500,
            "models": {
                "spam_full": load_samples(
                    ml / "full/spam/E3_baseline_ba/predictions.csv"
                ),
                "srm_full": load_samples(
                    ml / "full/srm/E3_baseline_ba/predictions.csv"
                ),
                "cnn_full": load_samples(
                    cnn / "optimization/E1_balanced_full/test_predictions.csv"
                ),
                "cnn_baseline_tv5": load_samples(
                    cnn / "baseline_all_1000_tv5/test_predictions.csv"
                ),
            },
        },
        "audio_full": {
            "expected": 3060,
            "models": {
                "audio": load_samples(
                    audio / "test_predictions.csv", "baseline"
                ),
                "audio_extended": load_samples(
                    audio / "test_predictions.csv", "extended"
                ),
                "audio_optimized": load_samples(
                    audio / "optimization/E4_weighted_ba/test_predictions.csv"
                ),
                "audio_system": load_samples(
                    baseline_runs["audio"]
                ),
                "audio_extended_system": load_samples(
                    baseline_runs["audio_extended"]
                ),
            },
        },
    }

    audit = []

    for group_name, group in groups.items():
        models = group["models"]
        reference_name = next(iter(models))
        reference = models[reference_name]

        counts = Counter(
            label for label, _ in reference.values()
        )

        print("\nGROUP:", group_name)
        print("REFERENCE:", reference_name)
        print("COVER:", counts[0], "STEGO:", counts[1])

        for name, samples in models.items():
            if name == reference_name:
                continue

            result = {
                "group": group_name,
                "reference": reference_name,
                "candidate": name,
                **compare(
                    reference,
                    samples,
                    group["expected"],
                ),
            }

            audit.append(result)

            print(
                name,
                result["status"],
                "common =", result["common_samples"],
                "missing =", result["missing_samples"],
                "extra =", result["extra_samples"],
                "mismatches =",
                result["label_or_group_mismatches"],
            )

    passed = sum(r["status"] == "PASS" for r in audit)

    summary = {
        "status": "PASS" if passed == len(audit) else "FAIL",
        "total_checks": len(audit),
        "passed": passed,
        "failed": len(audit) - passed,
        "groups": {
            name: {
                "samples": group["expected"],
                "models": list(group["models"]),
            }
            for name, group in groups.items()
        },
        "audit_scope": "sample_id_label_group_id",
    }

    OUTPUT.mkdir(parents=True, exist_ok=True)

    with (OUTPUT / "sample_audit.csv").open(
        "w", encoding="utf-8", newline=""
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=list(audit[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(audit)

    with (OUTPUT / "sample_audit_summary.json").open(
        "w", encoding="utf-8"
    ) as f:
        json.dump(summary, f, indent=2)

    print("\nFINAL SAMPLE AUDIT")
    print(json.dumps(summary, indent=2))

    if summary["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
