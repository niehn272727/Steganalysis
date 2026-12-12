"""Memory-efficient data loading for Full SRM."""

import json
import tempfile
from pathlib import Path

import numpy as np
import xgboost as xgb

from features.extract_srm_checkpoint import (
    sha256_file,
    decompress,
)

from features.extract_image_features import load_metadata

from models.train_image_ml import (
    prepare_splits,
    balance_training_data,
)


class SRMCheckpointStore:

    def __init__(self, root):
        self.root = Path(root)

        self.manifest = json.loads(
            (self.root / "manifest.json").read_text()
        )

        if not self.manifest["completed"]:
            raise ValueError("Extraction is incomplete")

        self.config = self.manifest["config"]

        self.metadata = load_metadata(
            self.root / "srm_metadata.csv"
        )

        self.dimension = self.config["feature_dimension"]
        self.total = self.config["total_images"]
        self.chunk_size = self.config["chunk_size"]

        if len(self.metadata) != self.total:
            raise ValueError("Metadata size mismatch")

        expected = (
            self.total + self.chunk_size - 1
        ) // self.chunk_size

        records = self.manifest["chunks"]

        if set(records) != {
            str(i) for i in range(expected)
        }:
            raise ValueError("Missing or unexpected chunks")

        for i in range(expected):
            record = records[str(i)]

            start = i * self.chunk_size
            end = min(start + self.chunk_size, self.total)

            if (
                record["start"] != start
                or record["end"] != end
                or record["rows"] != end - start
            ):
                raise ValueError("Invalid chunk range")

        self.labels = self.metadata[
            "label"
        ].to_numpy(dtype=np.int32)

    def load_chunk(self, chunk_id):
        record = self.manifest["chunks"][str(chunk_id)]
        source = self.root / record["filename"]

        if sha256_file(source) != record["compressed_sha256"]:
            raise ValueError(f"Corrupted checkpoint: {source}")

        with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
            raw = Path(tmp) / "features.npy"

            decompress(source, raw)

            if sha256_file(raw) != record["raw_sha256"]:
                raise ValueError("Raw checksum mismatch")

            X = np.load(raw, allow_pickle=False)

        expected = (record["rows"], self.dimension)

        if X.shape != expected or X.dtype != np.float32:
            raise ValueError("Invalid feature matrix")

        if not np.isfinite(X).all():
            raise ValueError("Non-finite features")

        return X

    def datasets(self, balance_mode="baseline"):
        indices = np.arange(
            self.total, dtype=np.int64
        ).reshape(-1, 1)

        datasets = prepare_splits(
            indices,
            self.labels,
            self.metadata,
        )

        return balance_training_data(
            datasets,
            balance_mode=balance_mode,
        )

    def iter_batches(self, indices):
        indices = np.asarray(
            indices, dtype=np.int64
        ).reshape(-1)

        if len(indices) == 0:
            raise ValueError("Empty dataset")

        if indices.min() < 0 or indices.max() >= self.total:
            raise ValueError("Invalid row indices")

        if np.any(np.diff(indices) <= 0):
            raise ValueError("Indices must be sorted and unique")

        chunk_ids = indices // self.chunk_size

        for chunk_id in np.unique(chunk_ids):
            selected = indices[chunk_ids == chunk_id]

            matrix = self.load_chunk(int(chunk_id))

            local = selected - chunk_id * self.chunk_size

            for start in range(0, len(local), 64):
                end = start + 64
                yield (
                    matrix[local[start:end]],
                    self.labels[selected[start:end]],
                )


class SRMDataIter(xgb.DataIter):

    def __init__(self, store, indices, cache_prefix):
        self.store = store
        self.indices = indices
        self.iterator = None

        super().__init__(
            cache_prefix=str(cache_prefix),
            release_data=True,
            on_host=False,
        )

    def reset(self):
        self.iterator = self.store.iter_batches(
            self.indices
        )

    def next(self, input_data):
        if self.iterator is None:
            self.reset()

        try:
            X, y = next(self.iterator)
        except StopIteration:
            return False

        input_data(data=X, label=y)

        return True
