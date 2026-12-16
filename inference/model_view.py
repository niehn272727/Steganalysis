"""Presentation groups for deployed model configurations."""

MODEL_GROUPS = {
    "baseline": {
        "title": "Baseline Models",
        "ids": ("spam", "srm", "cnn", "audio"),
    },
    "pilot": {
        "title": "Pilot Optimization",
        "ids": ("spam_optimized", "srm_optimized"),
    },
    "stage3": {
        "title": "Stage 3 - Full Dataset",
        "ids": (
            "spam_full",
            "srm_full",
            "cnn_full",
            "audio_optimized",
        ),
    },
}


def group_models(models):
    """Group registry entries without changing inference."""
    by_id = {model["id"]: model for model in models}
    groups = []
    assigned = set()

    for key, config in MODEL_GROUPS.items():
        items = [
            by_id[model_id]
            for model_id in config["ids"]
            if model_id in by_id
        ]

        assigned.update(model["id"] for model in items)

        groups.append({
            "id": key,
            "title": config["title"],
            "models": items,
        })

    remaining = [
        model for model in models
        if model["id"] not in assigned
    ]

    if remaining:
        groups.append({
            "id": "other",
            "title": "Other Models",
            "models": remaining,
        })

    return groups
