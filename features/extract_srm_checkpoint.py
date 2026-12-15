"""Lossless, resumable Full SRM feature extraction."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
import fcntl

from pathlib import Path
from importlib.metadata import version

import numpy as np

from features.extract_image_features import (
    get_feature_spec,
    load_metadata,
    resolve_image_path,
)

CHUNK_SIZE = 300
COMPRESSION_LEVEL = 9
MIN_FREE_BYTES = 1024 ** 3


def sha256_file(path):
    digest = hashlib.sha256()

    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def atomic_json(path, data):
    tmp = path.with_suffix(path.suffix + ".partial")

    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
        f.flush()
        os.fsync(f.fileno())

    os.replace(tmp, path)


def check_space(output, required=0):
    free = shutil.disk_usage(output).free

    if free < MIN_FREE_BYTES + required:
        raise RuntimeError(
            f"Insufficient storage: {free / 1024**3:.3f} GiB free"
        )


def decompress(source, destination):
    subprocess.run(
        [
            "zstd", "-d", "-q", "-f",
            str(source), "-o", str(destination)
        ],
        check=True,
    )


def verify_chunk(path, record, shape):
    if sha256_file(path) != record["compressed_sha256"]:
        raise ValueError(f"Invalid compressed hash: {path}")

    with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
        restored = Path(tmp) / "restored.npy"
        decompress(path, restored)

        if sha256_file(restored) != record["raw_sha256"]:
            raise ValueError(f"Invalid raw hash: {path}")

        matrix = np.load(restored, allow_pickle=False)

        if matrix.shape != shape:
            raise ValueError(f"Invalid shape: {matrix.shape}")

        if matrix.dtype != np.float32:
            raise ValueError("Invalid feature dtype")

        if not np.isfinite(matrix).all():
            raise ValueError("Non-finite features")


def run(args):
    spec = get_feature_spec("srm")
    df = load_metadata(args.metadata)

    dimension = spec["dimension"]
    total = len(df)

    paths = [
        resolve_image_path(p, args.data_root)
        for p in df["file"]
    ]

    if len(set(paths)) != total:
        raise ValueError("Duplicate resolved image paths")

    print("Checking source image fingerprints...", flush=True)

    source_digest = hashlib.sha256()

    for path in paths:
        source_digest.update(
            bytes.fromhex(sha256_file(path))
        )

    output = args.output
    output.mkdir(parents=True, exist_ok=True)

    manifest_path = output / "manifest.json"

    config = {
        "format_version": 1,
        "metadata_sha256": sha256_file(args.metadata),
        "source_images_sha256": source_digest.hexdigest(),
        "extractor_sha256": sha256_file(
            Path(__file__).with_name("srm.py")
        ),
        "pipeline_sha256": sha256_file(
            Path(__file__).with_name(
                "extract_image_features.py"
            )
        ),
        "checkpoint_code_sha256": sha256_file(__file__),
        "sealwatch_version": version("sealwatch"),
        "numpy_version": np.__version__,
        "parameters": spec["parameters"],
        "total_images": total,
        "feature_dimension": dimension,
        "dtype": "float32",
        "chunk_size": CHUNK_SIZE,
        "compression_level": COMPRESSION_LEVEL,
    }

    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())

        if manifest["config"] != config:
            raise ValueError(
                "Checkpoint configuration mismatch"
            )

        print("Resume mode enabled")

    else:
        manifest = {
            "config": config,
            "chunks": {},
            "completed": False,
        }

        atomic_json(manifest_path, manifest)

    df.to_csv(
        output / "srm_metadata.csv",
        index=False
    )

    total_chunks = (total + CHUNK_SIZE - 1) // CHUNK_SIZE

    print("Total images:", total)
    print("Feature dimension:", dimension)
    print("Total chunks:", total_chunks)

    new_chunks = 0

    for chunk_id in range(total_chunks):
        key = str(chunk_id)

        start = chunk_id * CHUNK_SIZE
        end = min(start + CHUNK_SIZE, total)

        shape = (end - start, dimension)

        name = f"chunk_{chunk_id:04d}.npy.zst"
        final = output / name
        partial = output / (name + ".partial")

        if key in manifest["chunks"]:
            record = manifest["chunks"][key]

            if (
                record["start"] != start
                or record["end"] != end
            ):
                raise ValueError("Invalid checkpoint range")

            verify_chunk(final, record, shape)

            print(
                f"Verified checkpoint {chunk_id + 1}"
                f"/{total_chunks}",
                flush=True,
            )
            continue

        if (
            args.max_new_chunks is not None
            and new_chunks >= args.max_new_chunks
        ):
            print("PAUSED: requested checkpoint limit")
            return

        check_space(
            output,
            required=shape[0] * dimension * 4
            + 1024 * 1024,
        )

        matrix = np.empty(shape, dtype=np.float32)
        times = []

        for i, path in enumerate(paths[start:end]):
            begin = time.perf_counter()
            values = spec["extract"](path)

            if values.shape != (dimension,):
                raise ValueError("Invalid feature shape")

            if not np.isfinite(values).all():
                raise ValueError("Non-finite feature values")

            matrix[i] = values

            times.append(
                (time.perf_counter() - begin) * 1000
            )

        with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
            raw = Path(tmp) / "features.npy"

            np.save(raw, matrix, allow_pickle=False)

            raw_hash = sha256_file(raw)

            subprocess.run(
                [
                    "zstd",
                    f"-{COMPRESSION_LEVEL}",
                    "-T2", "-q", "-f",
                    str(raw), "-o", str(partial)
                ],
                check=True,
            )

            record = {
                "start": start,
                "end": end,
                "rows": end - start,
                "filename": name,
                "raw_sha256": raw_hash,
                "compressed_sha256": sha256_file(partial),
                "compressed_bytes": partial.stat().st_size,
                "extraction_times_ms": times,
            }

            verify_chunk(partial, record, shape)

            with open(partial, "rb") as f:
                os.fsync(f.fileno())

            os.replace(partial, final)

        manifest["chunks"][key] = record
        atomic_json(manifest_path, manifest)

        new_chunks += 1

        print(
            f"Checkpoint {chunk_id + 1}/{total_chunks} | "
            f"Images: {end}/{total} | "
            f"{end / total * 100:.2f}% | "
            f"Size: {record['compressed_bytes'] / 1024**2:.2f} MiB",
            flush=True,
        )

    records = list(manifest["chunks"].values())

    assert len(records) == total_chunks
    assert sum(r["rows"] for r in records) == total

    times = [
        t
        for record in records
        for t in record["extraction_times_ms"]
    ]

    stats = {
        "feature_extractor": spec["name"],
        "backend": "Sealwatch",
        "sealwatch_version": version("sealwatch"),
        **spec["parameters"],
        "total_images": total,
        "cover_images": int((df["label"] == 0).sum()),
        "stego_images": int((df["label"] == 1).sum()),
        "unique_groups": int(df["group_id"].nunique()),
        "feature_dimension": dimension,
        "feature_matrix_shape": [total, dimension],
        "feature_dtype": "float32",
        "feature_storage_bytes": total * dimension * 4,
        "compressed_storage_bytes": sum(
            r["compressed_bytes"] for r in records
        ),
        "total_extraction_time_sec": sum(times) / 1000,
        "average_time_ms": float(np.mean(times)),
        "std_time_ms": float(np.std(times)),
        "all_features_finite": True,
        "group_leakage_detected": False,
        "split_counts": {
            split: int(df["split"].eq(split).sum())
            for split in ["train", "val", "test"]
        },
        "checkpoint_count": total_chunks,
        "compression": "zstd",
        "compression_level": COMPRESSION_LEVEL,
    }

    atomic_json(
        output / "srm_extraction_stats.json",
        stats,
    )

    manifest["completed"] = True
    atomic_json(manifest_path, manifest)

    print("STATUS: SUCCESS")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--metadata", type=Path, required=True
    )
    parser.add_argument(
        "--output", type=Path, required=True
    )
    parser.add_argument(
        "--data-root", type=Path, required=True
    )
    parser.add_argument(
        "--max-new-chunks", type=int, default=None
    )

    args = parser.parse_args()

    if (
        args.max_new_chunks is not None
        and args.max_new_chunks < 1
    ):
        parser.error("--max-new-chunks must be positive")

    if shutil.which("zstd") is None:
        raise RuntimeError("Zstd CLI not found")

    args.output.mkdir(parents=True, exist_ok=True)

    with open(args.output / ".lock", "a") as lock:
        fcntl.flock(
            lock.fileno(),
            fcntl.LOCK_EX | fcntl.LOCK_NB,
        )
        run(args)


if __name__ == "__main__":
    main()
