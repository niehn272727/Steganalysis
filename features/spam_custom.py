
"""SPAM-686 feature extraction for image steganalysis."""

from pathlib import Path

import numpy as np
from PIL import Image


T = 3
NUM_FEATURES = 686


def load_image(file_path):
    """Read an 8-bit grayscale image."""
    with Image.open(file_path) as img:
        if img.mode != "L":
            raise ValueError("Expected an 8-bit grayscale image.")
        return np.asarray(img, dtype=np.int32)


def markov_second_order(d1, d2, d3, T=3):
    """Calculate second-order Markov probabilities."""

    n = 2 * T + 1

    d1 = d1.ravel()
    d2 = d2.ravel()
    d3 = d3.ravel()

    valid = (
        (np.abs(d1) <= T)
        & (np.abs(d2) <= T)
        & (np.abs(d3) <= T)
    )

    u = d3[valid] + T
    v = d2[valid] + T
    w = d1[valid] + T

    indices = u * n * n + v * n + w

    counts = np.bincount(
        indices,
        minlength=n ** 3
    ).reshape(n, n, n).astype(np.float64)

    totals = counts.sum(axis=0, keepdims=True)

    probabilities = np.divide(
        counts,
        totals,
        out=np.zeros_like(counts),
        where=totals != 0
    )

    return probabilities


def directional_features(image, dy, dx, T=3):
    """Extract Markov features in one direction."""

    h, w = image.shape

    y0 = max(0, -3 * dy)
    y1 = min(h, h - 3 * dy)

    x0 = max(0, -3 * dx)
    x1 = min(w, w - 3 * dx)

    pixels = [
        image[
            y0 + k * dy:y1 + k * dy,
            x0 + k * dx:x1 + k * dx
        ]
        for k in range(4)
    ]

    d1 = pixels[0] - pixels[1]
    d2 = pixels[1] - pixels[2]
    d3 = pixels[2] - pixels[3]

    return markov_second_order(d1, d2, d3, T)


def extract_spam(image, T=3):
    """Extract a SPAM feature vector from a grayscale image."""

    image = np.asarray(image, dtype=np.int32)

    if image.ndim != 2:
        raise ValueError("SPAM requires a grayscale image.")

    if min(image.shape) < 4:
        raise ValueError("Image is too small.")

    axial_directions = [
        (0, 1),
        (0, -1),
        (1, 0),
        (-1, 0)
    ]

    diagonal_directions = [
        (1, 1),
        (1, -1),
        (-1, 1),
        (-1, -1)
    ]

    axial = np.mean(
        [
            directional_features(image, dy, dx, T)
            for dy, dx in axial_directions
        ],
        axis=0
    )

    diagonal = np.mean(
        [
            directional_features(image, dy, dx, T)
            for dy, dx in diagonal_directions
        ],
        axis=0
    )

    features = np.concatenate([
        axial.ravel(),
        diagonal.ravel()
    ])

    return features.astype(np.float32)


def extract_spam_from_file(file_path):
    """Read an image and return its SPAM-686 vector."""

    image = load_image(file_path)
    return extract_spam(image, T=3)


if __name__ == "__main__":

    rng = np.random.default_rng(42)

    sample = rng.integers(
        0, 256,
        size=(256, 256),
        dtype=np.int32
    )

    features = extract_spam(sample)

    print("SPAM-686 FEATURE EXTRACTION")
    print("-" * 40)
    print("Image shape:", sample.shape)
    print("Feature shape:", features.shape)
    print("Feature count:", len(features))
    print("Data type:", features.dtype)
    print("Minimum:", features.min())
    print("Maximum:", features.max())
    print("First 10 features:", features[:10])
    print("All finite:", np.isfinite(features).all())

    assert features.shape == (NUM_FEATURES,)
    assert np.isfinite(features).all()

    print("Basic SPAM test: PASSED")
