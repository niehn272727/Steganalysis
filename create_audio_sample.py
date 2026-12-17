
import argparse
import shutil
import wave
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SEED = 42


def read_pcm(path):
    with wave.open(str(path), "rb") as wav:
        assert wav.getnchannels() == 1
        assert wav.getsampwidth() == 2
        assert wav.getframerate() == 16000
        assert wav.getnframes() == 48000
        assert wav.getcomptype() == "NONE"

        samples = np.frombuffer(
            wav.readframes(48000), dtype="<i2"
        )
        assert len(samples) == 48000
        return samples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=ROOT,
        help="Project directory containing the full audio dataset",
    )
    args = parser.parse_args()

    dataset_root = args.dataset_root.resolve()

    meta = pd.read_csv(
        ROOT / "data/metadata/audio_metadata.csv"
    )

    splits = pd.read_csv(
        ROOT / "data/metadata/splits.csv"
    )

    splits = splits[splits["modality"] == "audio"]

    df = meta.merge(
        splits[["sample_id", "group_id", "split"]],
        on=["sample_id", "group_id"],
        validate="one_to_one",
    )

    assert len(df) == 20268

    test = df[df["split"] == "test"]
    assert len(test) == 3060

    covers = test[test["label"] == 0]
    assert len(covers) == 765

    selected = (
        covers.sort_values("sample_id")
        .sample(n=5, random_state=SEED)
        .reset_index(drop=True)
    )

    payloads = [0.1, 0.2, 0.4, 0.1, 0.2]
    manifest = []
    copy_jobs = []

    for i, cover in selected.iterrows():
        payload = payloads[i]

        matches = test[
            (test["cover_id"] == cover["cover_id"])
            & (test["label"] == 1)
            & (test["payload"] == payload)
        ]

        assert len(matches) == 1
        stego = matches.iloc[0]

        cover_path = dataset_root / cover["file_path"]
        stego_path = dataset_root / stego["file_path"]

        cover_pcm = read_pcm(cover_path)
        stego_pcm = read_pcm(stego_path)

        xor = np.bitwise_xor(cover_pcm, stego_pcm)

        assert np.all((xor == 0) | (xor == 1))
        assert np.any(xor == 1)

        changed_ratio = float(
            np.mean(cover_pcm != stego_pcm)
        )

        print(
            f"Pair {i}: payload={payload}, "
            f"changed={changed_ratio:.2%}, "
            f"LSB verification=PASS"
        )

        for row, label, src in [
            (cover, "cover", cover_path),
            (stego, "stego", stego_path),
        ]:
            dst = (
                ROOT / "data/audio"
                / label / f"{label}_{i}.wav"
            )

            copy_jobs.append((src, dst))

            manifest.append({
                "demo_file": str(dst.relative_to(ROOT)),
                "sample_id": row["sample_id"],
                "group_id": row["group_id"],
                "cover_id": row["cover_id"],
                "label": int(row["label"]),
                "payload": float(row["payload"]),
                "split": row["split"],
                "source": row["source"],
                "original_file": row["file_path"],
                "sample_rate": 16000,
                "duration_s": 3,
                "license": "CC BY 4.0",
            })

    for src, dst in copy_jobs:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)

    manifest_path = ROOT / "data/audio/demo_manifest.csv"

    pd.DataFrame(manifest).to_csv(
        manifest_path, index=False
    )

    print("\nCover samples: 5")
    print("Stego samples: 5")
    print("Total WAV files: 10")
    print("Format: PCM16, mono, 16000 Hz, 3 seconds")
    print("Source: LibriSpeech dev-clean")
    print("Split: test")
    print("Manifest:", manifest_path)
    print("AUDIO SAMPLE GENERATION: PASS")


if __name__ == "__main__":
    main()
