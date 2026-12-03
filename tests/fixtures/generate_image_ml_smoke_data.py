
"""
Generate synthetic SPAM-shaped features for smoke testing.

IMPORTANT:
This dataset is for software testing only.
It must not be used as scientific evaluation evidence.
"""

from pathlib import Path

import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[2]

OUTPUT_DIR = (
    ROOT_DIR / "data" / "processed" / "image_ml_smoke"
)

NUM_FEATURES = 686
RANDOM_STATE = 42


def main():
    rng = np.random.default_rng(RANDOM_STATE)

    split_groups = {
        "train": 70,
        "val": 15,
        "test": 15,
    }

    rows = []
    features = []

    group_index = 0

    for split, group_count in split_groups.items():

        for _ in range(group_count):

            group_index += 1
            group_id = f"synthetic_{group_index:04d}"

            for label in (0, 1):

                vector = rng.random(NUM_FEATURES)

                # Artificial class signal for testing only.
                if label == 1:
                    vector[:10] += 0.5

                # Normalize both SPAM-shaped feature blocks.
                vector[:343] /= vector[:343].sum()
                vector[343:] /= vector[343:].sum()

                features.append(
                    vector.astype(np.float32)
                )

                class_name = (
                    "cover" if label == 0 else "stego"
                )

                rows.append({
                    "file": (
                        f"synthetic/{class_name}/"
                        f"{group_id}.png"
                    ),
                    "modality": "image",
                    "label": label,
                    "group_id": group_id,
                    "source": "synthetic_smoke_test",
                    "embed_method": (
                        "" if label == 0 else "synthetic"
                    ),
                    "payload": (
                        "" if label == 0 else "0.4"
                    ),
                    "split": split,
                })

    X = np.asarray(features, dtype=np.float32)
    metadata = pd.DataFrame(rows)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    np.save(
        OUTPUT_DIR / "spam_features.npy",
        X,
    )

    metadata.to_csv(
        OUTPUT_DIR / "spam_metadata.csv",
        index=False,
    )

    print("=" * 50)
    print("SYNTHETIC SMOKE TEST DATA")
    print("NOT FOR SCIENTIFIC EVALUATION")
    print("=" * 50)

    print(f"Feature matrix: {X.shape}")
    print(f"Feature dtype: {X.dtype}")
    print(f"All finite: {np.isfinite(X).all()}")

    print("\nDataset distribution:")

    print(
        metadata.groupby(
            ["split", "label"]
        ).size().unstack(fill_value=0)
    )

    print(f"\nOutput directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
