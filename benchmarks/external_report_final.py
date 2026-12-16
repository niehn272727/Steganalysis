"""Summarize pilot and final external Cover benchmarks."""

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "results/external_benchmark"
FINAL = ROOT / "results/final_integration/external"

NAMES = {
    "spam": "SPAM Baseline",
    "spam_optimized": "SPAM Pilot E5",
    "spam_full": "SPAM Full E3",
    "srm": "SRM Baseline",
    "srm_optimized": "SRM Pilot E3",
    "srm_full": "SRM Full E3",
    "cnn": "CNN Baseline",
    "cnn_full": "CNN Full E1",
    "audio": "Audio Baseline",
    "audio_optimized": "Audio E4",
}

ORDER = list(NAMES)


def generate_report():
    frames = []

    for modality in ["image", "audio"]:
        df = pd.read_csv(
            PILOT / f"{modality}_cover/metrics.csv"
        )

        df["modality"] = modality
        df["stage"] = "pilot"
        frames.append(df)

    pending = []

    for model_id in [
        "spam_full",
        "srm_full",
        "audio_optimized",
        "cnn_full",
    ]:
        path = FINAL / model_id / "metrics.csv"

        if not path.is_file():
            pending.append(model_id)
            continue

        df = pd.read_csv(path)
        assert len(df) == 1
        assert df.iloc[0]["model_id"] == model_id

        df["stage"] = "final"
        frames.append(df)

    combined = pd.concat(
        frames, ignore_index=True
    )

    assert combined["model_id"].is_unique
    assert (combined["samples"] == 50).all()
    assert (
        combined["tn"] + combined["fp"]
        == combined["samples"]
    ).all()

    combined["display_name"] = (
        combined["model_id"].map(NAMES)
    )

    combined["evaluation_scope"] = "cover_only"

    combined["order"] = (
        combined["model_id"].map(
            {m: i for i, m in enumerate(ORDER)}
        )
    )

    combined = combined.sort_values(
        "order"
    ).drop(columns="order")

    baseline_map = {
        "spam_optimized": "spam",
        "spam_full": "spam",
        "srm_optimized": "srm",
        "srm_full": "srm",
        "cnn_full": "cnn",
        "audio_optimized": "audio",
    }

    by_id = combined.set_index("model_id")
    comparisons = []

    for model_id, baseline in baseline_map.items():
        if model_id not in by_id.index:
            continue

        old = by_id.loc[baseline]
        new = by_id.loc[model_id]

        comparisons.append({
            "baseline": baseline,
            "model_id": model_id,
            "baseline_fpr": old["fpr"],
            "new_fpr": new["fpr"],
            "fpr_reduction_pp": round(
                (old["fpr"] - new["fpr"]) * 100, 6
            ),
            "false_positives_reduced": int(
                old["fp"] - new["fp"]
            ),
        })

    combined.to_csv(
        FINAL / "all_metrics.csv",
        index=False,
    )

    for modality in ["image", "audio"]:
        combined[
            combined["modality"] == modality
        ].to_csv(
            FINAL / f"{modality}_metrics.csv",
            index=False,
        )

    pd.DataFrame(comparisons).to_csv(
        FINAL / "comparison.csv",
        index=False,
    )

    summary = {
        "evaluation_scope": "cover_only",
        "image_cover_samples": 50,
        "audio_cover_samples": 50,
        "unique_samples": 100,
        "models_evaluated": len(combined),
        "total_predictions": int(
            combined["samples"].sum()
        ),
        "pending_models": pending,
        "external_stego_available": False,
        "status": "PARTIAL" if pending else "COMPLETE",
    }

    (FINAL / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print(combined[[
        "display_name",
        "samples",
        "tn",
        "fp",
        "specificity",
        "fpr",
    ]].to_string(index=False))

    print("\n========== SUMMARY ==========")
    print(json.dumps(summary, indent=2))
    print("REPORT GENERATION: PASS")


if __name__ == "__main__":
    generate_report()
