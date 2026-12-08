"""
Unit tests for Full SRM feature extraction.

Reference:
    Fridrich, J., & Kodovsky, J. (2012).
    Rich Models for Steganalysis of Digital Images.
    DOI: 10.1109/TIFS.2012.2190402

Reference implementation:
    https://github.com/uibk-uncover/sealwatch
"""

import numpy as np
import pytest
import sealwatch as sw

from PIL import Image

from features.srm import (
    NUM_FEATURES,
    NUM_SUBMODELS,
    QS,
    DIRECTIONAL,
    extract_srm,
    extract_srm_from_file,
)


# ==========================================
# 1. TEST FIXTURES
# ==========================================

@pytest.fixture(scope="module")
def grayscale_image():
    rng = np.random.default_rng(42)

    return rng.integers(
        0,
        256,
        size=(256, 256),
        dtype=np.uint8,
    )


@pytest.fixture(scope="module")
def srm_features(grayscale_image):
    return extract_srm(grayscale_image)


# ==========================================
# 2. FEATURE CONFIGURATION TESTS
# ==========================================

def test_srm_configuration():
    assert NUM_FEATURES == 34671
    assert NUM_SUBMODELS == 106
    assert DIRECTIONAL is True

    assert QS == (
        (1, 2),
        (1, 1.5, 2),
        (1, 1.5, 2),
        (1, 1.5, 2),
        (1, 1.5, 2),
    )


# ==========================================
# 3. FEATURE OUTPUT TESTS
# ==========================================

def test_srm_feature_dimension(srm_features):
    assert srm_features.shape == (34671,)


def test_srm_feature_dtype(srm_features):
    assert srm_features.dtype == np.float32


def test_srm_features_are_finite(srm_features):
    assert np.all(np.isfinite(srm_features))


def test_srm_feature_storage_size(srm_features):
    assert srm_features.nbytes == 138684


# ==========================================
# 4. REFERENCE IMPLEMENTATION TESTS
# ==========================================

def test_srm_matches_sealwatch(
    grayscale_image,
    srm_features,
):
    reference_submodels = sw.srm.extract(
        grayscale_image
    )

    assert len(reference_submodels) == 106

    reference_features = sw.tools.flatten(
        reference_submodels
    ).astype(np.float32)

    np.testing.assert_array_equal(
        srm_features,
        reference_features,
    )


def test_srm_is_deterministic(
    grayscale_image,
    srm_features,
):
    second_result = extract_srm(grayscale_image)

    np.testing.assert_array_equal(
        srm_features,
        second_result,
    )


def test_srm_does_not_modify_input(
    grayscale_image,
):
    image = grayscale_image.copy()
    original = image.copy()

    extract_srm(image)

    np.testing.assert_array_equal(
        image,
        original,
    )


# ==========================================
# 5. INPUT VALIDATION TESTS
# ==========================================

def test_srm_rejects_rgb_image():
    image = np.zeros(
        (256, 256, 3),
        dtype=np.uint8,
    )

    with pytest.raises(
        ValueError,
        match="grayscale",
    ):
        extract_srm(image)


def test_srm_rejects_invalid_dtype():
    image = np.zeros(
        (256, 256),
        dtype=np.float32,
    )

    with pytest.raises(
        ValueError,
        match="uint8",
    ):
        extract_srm(image)


def test_srm_rejects_small_image():
    image = np.zeros(
        (8, 8),
        dtype=np.uint8,
    )

    with pytest.raises(
        ValueError,
        match="too small",
    ):
        extract_srm(image)


# ==========================================
# 6. FILE-BASED EXTRACTION TESTS
# ==========================================

def test_srm_extract_from_pgm(
    tmp_path,
    grayscale_image,
    srm_features,
):
    image_path = tmp_path / "sample.pgm"

    Image.fromarray(
        grayscale_image
    ).save(image_path)

    result = extract_srm_from_file(
        image_path
    )

    np.testing.assert_array_equal(
        result,
        srm_features,
    )


def test_srm_rejects_rgb_file(tmp_path):
    image_path = tmp_path / "rgb.png"

    image = np.zeros(
        (256, 256, 3),
        dtype=np.uint8,
    )

    Image.fromarray(image).save(image_path)

    with pytest.raises(ValueError):
        extract_srm_from_file(image_path)


def test_srm_missing_file(tmp_path):
    missing_path = tmp_path / "missing.pgm"

    with pytest.raises(FileNotFoundError):
        extract_srm_from_file(missing_path)


# ==========================================
# 7. INVALID OUTPUT PROTECTION TESTS
# ==========================================

def test_srm_rejects_invalid_submodel_count(
    monkeypatch,
    grayscale_image,
):
    monkeypatch.setattr(
        sw.srm,
        "extract",
        lambda *args, **kwargs: {},
    )

    with pytest.raises(
        RuntimeError,
        match="submodels",
    ):
        extract_srm(grayscale_image)


def test_srm_rejects_invalid_feature_shape(
    monkeypatch,
    grayscale_image,
):
    monkeypatch.setattr(
        sw.tools,
        "flatten",
        lambda *args, **kwargs: np.zeros(
            100,
            dtype=np.float32,
        ),
    )

    with pytest.raises(
        RuntimeError,
        match="Invalid SRM feature shape",
    ):
        extract_srm(grayscale_image)


@pytest.mark.parametrize(
    "invalid_value",
    [np.nan, np.inf, -np.inf],
)
def test_srm_rejects_nonfinite_features(
    monkeypatch,
    grayscale_image,
    invalid_value,
):
    invalid_features = np.zeros(
        NUM_FEATURES,
        dtype=np.float32,
    )

    invalid_features[0] = invalid_value

    monkeypatch.setattr(
        sw.tools,
        "flatten",
        lambda *args, **kwargs: invalid_features,
    )

    with pytest.raises(
        RuntimeError,
        match="invalid values",
    ):
        extract_srm(grayscale_image)