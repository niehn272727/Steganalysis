"""Create balanced audio training set - StegaDetect TV4."""

from pathlib import Path

import numpy as np
import pandas as pd


SEED = 42

FEATURE_PATH = Path(
    "data/processed/audio_full_features.csv"
)

OUTPUT = Path(
    "runs/audio_optimization/balanced_train.csv"
)


def main():
    df = pd.read_csv(FEATURE_PATH)

    train = df[df["split"] == "train"].copy()

    cover = train[train["label"] == 0].copy()
    stego = train[train["label"] == 1].copy()

    cover_ids = np.array(
        sorted(cover["cover_id"].unique())
    )

    rng = np.random.default_rng(SEED)
    rng.shuffle(cover_ids)

    payloads = np.resize(
        np.array([0.1, 0.2, 0.4]),
        len(cover_ids)
    )

    assignments = pd.DataFrame({
        "cover_id": cover_ids,
        "payload": payloads
    })

    selected_stego = stego.merge(
        assignments,
        on=["cover_id", "payload"],
        how="inner",
        validate="one_to_one"
    )

    balanced = pd.concat(
        [cover, selected_stego],
        ignore_index=True
    )

    balanced = balanced.sample(
        frac=1,
        random_state=SEED
    ).reset_index(drop=True)

    assert len(selected_stego) == len(cover)
    assert balanced["sample_id"].is_unique
    assert set(balanced["split"]) == {"train"}

    assert (
        selected_stego["cover_id"].is_unique
    )

    assert (
        set(selected_stego["cover_id"])
        == set(cover["cover_id"])
    )

    assert (
        balanced["label"].value_counts()[0]
        == balanced["label"].value_counts()[1]
    )

    assert not set(balanced["sample_id"]).intersection(
        df[df["split"] != "train"]["sample_id"]
    )

    assert not set(balanced["group_id"]).intersection(
        df[df["split"] != "train"]["group_id"]
    )

    assert not set(balanced["cover_id"]).intersection(
        df[df["split"] != "train"]["cover_id"]
    )

    OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    balanced[
        [
            "sample_id",
            "group_id",
            "cover_id",
            "label",
            "payload",
            "split"
        ]
    ].to_csv(OUTPUT, index=False)

    print("=" * 55)
    print("AUDIO BALANCED TRAINING SET")
    print("=" * 55)

    print("Random seed:", SEED)
    print("Original training samples:", len(train))
    print("Balanced training samples:", len(balanced))

    print("\nOriginal class distribution:")
    print(train["label"].value_counts().sort_index())

    print("\nBalanced class distribution:")
    print(balanced["label"].value_counts().sort_index())

    print("\nBalanced payload distribution:")
    print(balanced["payload"].value_counts().sort_index())

    print("\nDuplicate sample IDs: 0")
    print("Validation/Test overlap: NONE")
    print("Speaker leakage: NONE")
    print("Cover leakage: NONE")

    print("\nValidation samples unchanged:",
          len(df[df["split"] == "val"]))

    print("Test samples unchanged:",
          len(df[df["split"] == "test"]))

    print("\nSaved to:", OUTPUT)


if __name__ == "__main__":
    main()