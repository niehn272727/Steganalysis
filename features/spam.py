
"""
SPAM-686 feature extractor for StegaDetect.

Backend: Sealwatch 2026.6.
Reference: Pevny, Bas and Fridrich (2010).
DOI: 10.1109/TIFS.2010.2045842

Library:
https://github.com/uibk-uncover/sealwatch

The original experimental implementation is preserved
in features/spam_custom.py.
"""

from pathlib import Path

import numpy as np
import sealwatch as sw
from PIL import Image


T = 3
NUM_FEATURES = 686


def load_image(file_path):
    """Load an 8-bit grayscale image without resizing."""
    with Image.open(Path(file_path)) as img:
        if img.mode != "L":
            raise ValueError(
                "Expected an 8-bit grayscale image."
            )

        return np.array(img, dtype=np.uint8)


def extract_spam(image, T=3):
    """Extract SPAM-686 features using Sealwatch."""

    image = np.asarray(image)

    if image.ndim != 2:
        raise ValueError(
            "SPAM requires a grayscale image."
        )

    if min(image.shape) < 4:
        raise ValueError("Image is too small.")

    if image.dtype != np.uint8:
        raise ValueError(
            "Expected uint8 pixel values."
        )

    if T != 3:
        raise ValueError(
            "SPAM-686 requires T=3."
        )

    result = sw.spam.extract(
        image,
        T=T,
        rounded=False
    )

    features = np.concatenate([
        result["straight"],
        result["diagonal"]
    ]).astype(np.float32)

    if features.shape != (NUM_FEATURES,):
        raise RuntimeError(
            f"Invalid feature shape: {features.shape}"
        )

    if not np.all(np.isfinite(features)):
        raise RuntimeError(
            "SPAM features contain invalid values."
        )

    return features


def extract_spam_from_file(file_path):
    """Extract SPAM-686 features from an image file."""
    image = load_image(file_path)
    return extract_spam(image, T=T)


if __name__ == "__main__":
    rng = np.random.default_rng(42)

    image = rng.integers(
        0, 256,
        size=(256, 256),
        dtype=np.uint8
    )

    features = extract_spam(image)

    print("Backend: Sealwatch")
    print("Feature shape:", features.shape)
    print("Feature dtype:", features.dtype)
    print("Feature sum:", features.sum())
    print("Straight sum:", features[:343].sum())
    print("Diagonal sum:", features[343:].sum())
    print("All finite:", np.all(np.isfinite(features)))
