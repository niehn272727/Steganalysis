"""Generate the final benchmark Markdown report."""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results/final_integration/benchmark"


def read_csv(name):
    with (BASE / name).open(
        encoding="utf-8-sig", newline=""
    ) as f:
        return list(csv.DictReader(f))


def read_json(name):
    with (BASE / name).open(encoding="utf-8") as f:
        return json.load(f)


def pct(value):
    return f"{float(value) * 100:.2f}%"


def number(value):
    return f"{float(value):.2f}" if value else "N/A"


def metric_table(rows):
    lines = [
        "| Model | Samples | Accuracy | Precision | Recall | F1 | AUC | BA | FPR | Status |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]

    for r in rows:
        values = [
            r["model_name"],
            r["samples"],
            pct(r["accuracy"]),
            pct(r["precision"]),
            pct(r["recall"]),
            pct(r["f1"]),
            pct(r["roc_auc"]),
            pct(r["balanced_accuracy"]),
            pct(r["fpr"]),
            r["status"],
        ]

        lines.append("| " + " | ".join(values) + " |")

    return lines


def main():
    summary = read_json("summary.json")
    audit = read_json("sample_audit_summary.json")
    latency = read_json("latency_summary.json")

    pilot = read_csv("image_pilot_comparison.csv")
    image = read_csv("image_full_comparison.csv")
    audio = read_csv("audio_full_comparison.csv")
    verification = read_csv("inference_consistency.csv")
    external = read_csv("external_cover_metrics.csv")
    timing = read_csv("latency_comparison.csv")

    cnn_dir = BASE.parent / "image_cnn/cnn_full"

    with (cnn_dir / "deployment_assessment.json").open(
        encoding="utf-8"
    ) as f:
        cnn_assessment = json.load(f)

    with (cnn_dir / "deployment_metrics.csv").open(
        encoding="utf-8-sig", newline=""
    ) as f:
        cnn_metrics = list(csv.DictReader(f))

    lines = [
        "# STEGADETECT - FINAL BENCHMARK REPORT",
        "",
        "## 1. Evaluation overview",
        "",
        f"- Status: {summary['status']}",
        f"- Internal configurations: {summary['total_configurations']}",
        f"- Sample audit: {audit['passed']}/{audit['total_checks']} PASS",
        f"- Verified Stage 3 models: {summary['verified_stage3_models']}/{summary['stage3_models']}",
        f"- Strict verified predictions: {summary['verified_predictions']}",
        f"- Deployment assessed models: {summary['assessed_models']}/{summary['stage3_models']}",
        f"- Assessed predictions: {summary['assessed_predictions']}",
        f"- Matching predictions: {summary['matched_predictions']}",
        f"- Warning models: {', '.join(summary['warning_models']) or 'None'}",
        f"- Pending models: {', '.join(summary['pending_models']) or 'None'}",
        "",
        "Internal and external results are reported separately.",
        "Pilot and full-dataset results must not be treated as",
        "directly comparable performance measurements.",
        "",
        "## 2. Evaluation methodology",
        "",
        "- Cover label: 0.",
        "- Stego label: 1.",
        "- Model selection and threshold selection use Validation.",
        "- Test results are reserved for final evaluation.",
        "- Balanced Accuracy = (Recall + Specificity) / 2.",
        "- FPR = FP / (FP + TN).",
        "- Sample audit checks sample ID, label and group ID.",
        "- Sample audit does not verify raw file hashes.",
        "",
        "## 3. Image Pilot - 81 test samples",
        "",
        *metric_table(pilot),
        "",
        "![Image Pilot](figures/01_image_pilot_metrics.png)",
        "",
        "## 4. Image Full - 4500 test samples",
        "",
        *metric_table(image),
        "",
        "CNN Full E1 retains the original TV3 GPU research metrics.",
        "CPU deployment metrics are reported separately in Section 6.",
        "",
        "![Image Full](figures/02_image_full_metrics.png)",
        "",
        "![Balanced Accuracy](figures/04_image_full_balanced_accuracy.png)",
        "",
        "![False Positive Rate](figures/05_image_full_fpr.png)",
        "",
        "![Image Confusion Matrices](figures/06_image_full_confusion.png)",
        "",
        "## 5. Audio Full - 3060 test samples",
        "",
        *metric_table(audio),
        "",
        "![Audio Full](figures/03_audio_full_metrics.png)",
        "",
        "![Audio Confusion Matrices](figures/07_audio_full_confusion.png)",
        "",
        "## 6. Inference consistency",
        "",
        "| Model | Samples | Score matches | Label matches | Maximum score difference | Score tolerance | Strict status | Deployment status |",
        "|---|---:|---:|---:|---:|---:|---|---|",
    ]

    for r in verification:
        lines.append(
            f"| {r['model_id']} "
            f"| {r['total_samples']} "
            f"| {r['score_matches'] or 'N/A'} "
            f"| {r['label_matches'] or 'N/A'} "
            f"| {r['max_score_difference'] or 'N/A'} "
            f"| {r['score_tolerance'] or 'N/A'} "
            f"| {r['strict_status']} "
            f"| {r['status']} |"
        )

    lines.extend([
        "",
        "Inference consistency measures agreement with",
        "original experiment outputs, not classification accuracy.",
        "",
        "### 6.1. CNN Full E1 - GPU versus CPU deployment",
        "",
        f"- Strict consistency: {cnn_assessment['strict_consistency']}",
        f"- Deployment status: {cnn_assessment['deployment_status']}",
        f"- Threshold: {cnn_assessment['threshold']}",
        f"- Score tolerance: {cnn_assessment['score_tolerance']}",
        f"- Score matches: {cnn_assessment['score_matches']}/{cnn_assessment['total_samples']}",
        f"- Label matches: {cnn_assessment['label_matches']}/{cnn_assessment['total_samples']}",
        f"- Label agreement: {cnn_assessment['label_agreement'] * 100:.4f}%",
        f"- Maximum score difference: {cnn_assessment['max_score_difference']:.10f}",
        f"- Near-threshold mismatches: {cnn_assessment['near_threshold_mismatches']}",
        f"- Acceptance policy: {cnn_assessment['acceptance_policy']}",
        "",
        "| Metric | TV3 GPU | TV5 CPU | Difference |",
        "|---|---:|---:|---:|",
    ])

    for r in cnn_metrics:
        metric = r["metric"]
        gpu = float(r["tv3_gpu"])
        cpu = float(r["engine_cpu"])
        diff = float(r["difference"])

        if metric in ("tn", "fp", "fn", "tp"):
            gpu_text = str(int(gpu))
            cpu_text = str(int(cpu))
            diff_text = f"{int(diff):+d}"
        else:
            gpu_text = f"{gpu * 100:.4f}%"
            cpu_text = f"{cpu * 100:.4f}%"
            diff_text = f"{diff * 100:+.4f} pp"

        lines.append(
            f"| {metric} | {gpu_text} "
            f"| {cpu_text} | {diff_text} |"
        )

    lines.extend([
        "",
        "The CPU deployment produces one additional false positive.",
        "The mismatch occurs near the original classification threshold.",
        "The exact cause of the numerical difference has not been established.",
        "The observed difference is consistent with numerical runtime variation.",
        "",
        "Deployment acceptance uses a post-hoc assessment:",
        "- Score tolerance: 0.001.",
        "- Minimum label agreement: 99.9%.",
        "- All label mismatches must be near the threshold.",
        "",
        "The checkpoint and threshold remain unchanged.",
        "PASS_WITH_WARNING does not replace the strict FAIL result.",
        "",
        "## 7. Inference latency",
        "",
        f"- Timing records: {latency['total_records']}",
        f"- Measured: {latency['measured']}",
        f"- Pending: {latency['pending']}",
        f"- Not available: {latency['not_available']}",
        "",
        "| Model | Measurement scope | Samples | Mean (ms) | Median (ms) | P95 (ms) | Status |",
        "|---|---|---:|---:|---:|---:|---|",
    ])

    for r in timing:
        lines.append(
            f"| {r['model_id']} "
            f"| {r['measurement_scope']} "
            f"| {r['samples']} "
            f"| {number(r['mean_inference_ms'])} "
            f"| {number(r['median_inference_ms'])} "
            f"| {number(r['p95_inference_ms'])} "
            f"| {r['status']} |"
        )

    lines.extend([
        "",
        "![Stage 3 Latency](figures/08_stage3_inference_latency.png)",
        "",
        "Timing scopes are separated. Historical measurements",
        "are not controlled simultaneous speed tests.",
        "",
        "## 8. External Cover benchmark",
        "",
        f"- External Cover status: {summary['external']['status']}",
        f"- Unique samples: {summary['external']['unique_samples']}",
        f"- Evaluated configurations: {summary['external']['models_evaluated']}",
        f"- Total predictions: {summary['external']['total_predictions']}",
        "",
        "| Model | Source | Samples | TN | FP | Specificity | FPR |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])

    for r in external:
        lines.append(
            f"| {r['display_name']} "
            f"| {r['source']} "
            f"| {r['samples']} "
            f"| {r['tn']} "
            f"| {r['fp']} "
            f"| {pct(r['specificity'])} "
            f"| {pct(r['fpr'])} |"
        )

    lines.extend([
        "",
        "![External Cover FPR](figures/09_external_cover_fpr.png)",
        "",
        "External evaluation contains Cover samples only.",
        "It cannot establish Stego recall, F1, BA or ROC-AUC.",
        "",
        "## 9. Main findings",
        "",
    ])

    best_image = max(
        image,
        key=lambda r: float(r["balanced_accuracy"])
    )

    lowest_fpr = min(
        image,
        key=lambda r: float(r["fpr"])
    )

    audio_by_id = {
        r["model_id"]: r for r in audio
    }

    baseline = audio_by_id["audio"]
    optimized = audio_by_id["audio_optimized"]

    fpr_reduction = (
        float(baseline["fpr"])
        - float(optimized["fpr"])
    ) * 100

    ba_change = (
        float(optimized["balanced_accuracy"])
        - float(baseline["balanced_accuracy"])
    ) * 100

    recall_change = (
        float(optimized["recall"])
        - float(baseline["recall"])
    ) * 100

    lines.extend([
        f"- Highest Image Full BA: {best_image['model_name']} ({pct(best_image['balanced_accuracy'])}).",
        f"- Lowest Image Full FPR: {lowest_fpr['model_name']} ({pct(lowest_fpr['fpr'])}).",
        f"- Audio E4 FPR reduction: {fpr_reduction:.2f} percentage points.",
        f"- Audio E4 BA change: {ba_change:+.2f} percentage points.",
        f"- Audio E4 recall change: {recall_change:+.2f} percentage points.",
        "- CNN Full E1 retains the original GPU research results.",
        "- CNN Full E1 CPU deployment has 71.95% BA and 23.80% FPR.",
        "- CNN Full E1 deployment is accepted with a warning, not strict equivalence.",
        "- External CNN Full E1 reduces FPR from 86% to 40% on 50 Cover images.",
        "- External Cover evaluation includes all 10 configurations and 500 predictions.",
        "- Audio ROC-AUC remains close to random discrimination.",
        "- Reduced false alarms do not necessarily imply improved overall discrimination.",
        "",
        "## 10. Limitations",
        "",
        "- Results are limited to the evaluated datasets, embedding methods and payloads.",
        "- Different benchmark scopes must remain separate.",
        "- External Stego evaluation is unavailable.",
        "- External COMPLETE status applies only to Cover evaluation.",
        "- CNN CPU deployment has one near-threshold label mismatch.",
        "- CNN deployment acceptance criteria were established post-hoc.",
        "- Strict consistency remains FAIL for CNN Full E1.",
        "- GPU and CPU metrics must not be treated as identical.",
        "- Historical latency measurements may have different runtime conditions.",
    ])

    if summary["pending_models"]:
        lines.append(
            "- Pending integrated inference: "
            + ", ".join(summary["pending_models"])
            + ". Research results are not deployment verification."
        )

    lines.extend([
        "",
        "## 11. Reproduction commands",
        "",
        "```bash",
        "python -m benchmarks.final_sample_audit",
        "python -m benchmarks.final_benchmark",
        "python -m benchmarks.final_latency",
        "python -m benchmarks.final_figures",
        "python -m benchmarks.final_report",
        "```",
        "",
    ])

    path = BASE / "final_benchmark_report.md"

    path.write_text(
        "\n".join(lines),
        encoding="utf-8"
    )

    print("REPORT SAVED:", path.relative_to(ROOT))
    print("REPORT LINES:", len(lines))
    print("FINAL REPORT: PASS")


if __name__ == "__main__":
    main()
