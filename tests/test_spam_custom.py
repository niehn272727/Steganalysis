
import numpy as np
import pytest
from PIL import Image

from features.spam_custom import (
    extract_spam,
    extract_spam_from_file,
    markov_second_order,
    NUM_FEATURES,
)


def test_feature_dimension():
    """Check the number of SPAM features."""
    rng = np.random.default_rng(42)
    image = rng.integers(0, 256, (64, 64))

    features = extract_spam(image)

    assert features.shape == (NUM_FEATURES,)
    assert len(features) == 686
    assert features.dtype == np.float32


def test_feature_values():
    """Check valid probability values."""
    rng = np.random.default_rng(42)
    image = rng.integers(0, 256, (64, 64))

    features = extract_spam(image)

    assert np.isfinite(features).all()
    assert np.all(features >= 0)
    assert np.all(features <= 1)


def test_deterministic():
    """The same image must produce the same features."""
    rng = np.random.default_rng(42)
    image = rng.integers(0, 256, (64, 64))

    first = extract_spam(image)
    second = extract_spam(image)

    np.testing.assert_array_equal(first, second)


def test_constant_image():
    """Check an image with constant pixel values."""
    image = np.full((64, 64), 128)

    features = extract_spam(image)

    assert np.count_nonzero(features) == 2
    assert features[171] == 1.0
    assert features[514] == 1.0


def test_markov_probability():
    """Verify conditional probabilities manually."""
    d1 = np.array([0, 0, 0, 0])
    d2 = np.array([0, 0, 0, 0])
    d3 = np.array([0, 0, 1, -1])

    result = markov_second_order(d1, d2, d3)

    assert result.shape == (7, 7, 7)
    assert result[3, 3, 3] == pytest.approx(0.50)
    assert result[4, 3, 3] == pytest.approx(0.25)
    assert result[2, 3, 3] == pytest.approx(0.25)

    assert result[:, 3, 3].sum() == pytest.approx(1.0)


def test_invalid_rgb_image():
    """Reject RGB arrays."""
    image = np.zeros((64, 64, 3))

    with pytest.raises(ValueError):
        extract_spam(image)


def test_small_image():
    """Reject images smaller than the required size."""
    image = np.zeros((3, 3))

    with pytest.raises(ValueError):
        extract_spam(image)


def test_extract_from_file(tmp_path):
    """Check feature extraction from an image file."""
    image = np.full((64, 64), 128, dtype=np.uint8)

    file_path = tmp_path / "sample.png"
    Image.fromarray(image).save(file_path)

    features = extract_spam_from_file(file_path)

    assert features.shape == (686,)
    np.testing.assert_array_equal(
        features, extract_spam(image)
    )
