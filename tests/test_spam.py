
import numpy as np
import pytest
import sealwatch as sw

from PIL import Image

from features.spam import (
    extract_spam,
    extract_spam_from_file,
    NUM_FEATURES,
)


def sample_image():
    rng = np.random.default_rng(42)
    return rng.integers(
        0, 256,
        size=(64, 64),
        dtype=np.uint8
    )


def test_feature_dimension():
    features = extract_spam(sample_image())

    assert features.shape == (NUM_FEATURES,)
    assert features.dtype == np.float32


def test_feature_values():
    features = extract_spam(sample_image())

    assert np.all(np.isfinite(features))
    assert np.all(features >= 0)
    assert np.all(features <= 1)


def test_deterministic():
    image = sample_image()

    a = extract_spam(image)
    b = extract_spam(image)

    np.testing.assert_array_equal(a, b)


def test_constant_image():
    image = np.full((64, 64), 128, dtype=np.uint8)
    features = extract_spam(image)

    assert np.count_nonzero(features) == 2
    assert np.isclose(features[171], 1.0)
    assert np.isclose(features[514], 1.0)


def test_normalization():
    features = extract_spam(sample_image())

    assert np.isclose(features[:343].sum(), 1.0)
    assert np.isclose(features[343:].sum(), 1.0)
    assert np.isclose(features.sum(), 2.0)


def test_sealwatch_equivalence():
    image = sample_image()

    actual = extract_spam(image)

    reference = sw.spam.extract(image, T=3)

    expected = np.concatenate([
        reference["straight"],
        reference["diagonal"]
    ]).astype(np.float32)

    np.testing.assert_allclose(
        actual,
        expected,
        rtol=1e-6,
        atol=1e-8
    )


def test_invalid_rgb_image():
    image = np.zeros((64, 64, 3), dtype=np.uint8)

    with pytest.raises(ValueError):
        extract_spam(image)


def test_small_image():
    image = np.zeros((3, 3), dtype=np.uint8)

    with pytest.raises(ValueError):
        extract_spam(image)


def test_invalid_dtype():
    image = np.zeros((64, 64), dtype=np.float32)

    with pytest.raises(ValueError):
        extract_spam(image)


def test_invalid_threshold():
    with pytest.raises(ValueError):
        extract_spam(sample_image(), T=4)


def test_extract_from_file(tmp_path):
    image = sample_image()
    file_path = tmp_path / "sample.png"

    Image.fromarray(image).save(file_path)

    actual = extract_spam_from_file(file_path)
    expected = extract_spam(image)

    np.testing.assert_array_equal(actual, expected)
