"""Prepare verified demo samples for StegaDetect regression tests."""

import hashlib
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/demo_samples"

SAMPLES = {
    "cover_3.pgm": (
        "data/raw/zenodo/cover/cover/3.pgm",
        "369f735c5e5d67cb58f4b9c6a90d37ce50546c637e0f26efb867ec92bbae7ed7",
    ),
    "suniward_3.pgm": (
        "data/raw/zenodo/Suniward/stego/3.pgm",
        "e23400221a1b8099800118da9e3385a63dec3d020cea1e2762d4f859be5a078e",
    ),
    "wow_3.pgm": (
        "data/raw/zenodo/Wow/stego/3.pgm",
        "c528e6bb38d92e8c1baf7c3ba7440f8929d5cfd7e9de8870c1419aad362c4a7c",
    ),
    "audio_cover.wav": (
        "data/processed/audio/cover/1462/aud_1462-170138-0000_s0.wav",
        "daa6b302fe76901ccc41bf3f602e867c6da8477fc39a40fe3056221a031227d8",
    ),
    "audio_lsb_01.wav": (
        "data/processed/audio/lsb_0.1/1462/aud_1462-170138-0000_s0.wav",
        "5ed5bb1f723dcfd1a15437dfeb940b703858073b7839441352b3451018530d11",
    ),
}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    print("=== DEMO SAMPLE SOURCE CHECK ===")

    errors = []

    for name, (relative_path, expected_hash) in SAMPLES.items():
        source = ROOT / relative_path
        destination = OUT / name

        if not source.is_file():
            errors.append(f"Missing source: {source}")
            continue

        if sha256(source) != expected_hash:
            errors.append(f"Source hash mismatch: {name}")
            continue

        if destination.exists():
            if sha256(destination) != expected_hash:
                errors.append(f"Existing demo hash mismatch: {name}")
                continue

        print(f"PASS | {name}")

    if errors:
        for error in errors:
            print("ERROR:", error)

        raise SystemExit(
            "Demo preparation aborted. Check source datasets."
        )

    OUT.mkdir(parents=True, exist_ok=True)

    print("\n=== PREPARE DEMO SAMPLES ===")

    for name, (relative_path, expected_hash) in SAMPLES.items():
        source = ROOT / relative_path
        destination = OUT / name

        if destination.is_file():
            print(f"EXISTS | {name}")
        else:
            shutil.copy2(source, destination)
            print(f"COPIED | {name}")

        if sha256(destination) != expected_hash:
            raise RuntimeError(f"Verification failed: {name}")

    print(f"\nDEMO PREPARATION: {len(SAMPLES)}/{len(SAMPLES)} PASS")
    print("Output:", OUT)


if __name__ == "__main__":
    main()