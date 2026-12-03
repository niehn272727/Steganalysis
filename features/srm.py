"""
Full Spatial Rich Model (SRM) feature extraction.

References:
    Fridrich, J., & Kodovsky, J. (2012).
    Rich Models for Steganalysis of Digital Images.
    IEEE Transactions on Information Forensics
    and Security, 7(3), 868-882.
    DOI: 10.1109/TIFS.2012.2190402

Reference implementation:
    https://dde.binghamton.edu/download/feature_extractors/

Python implementation:
    https://github.com/uibk-uncover/sealwatch

This module wraps the Sealwatch implementation.
It does not reimplement the original SRM algorithm.
"""

import numpy as np
import sealwatch as sw

from features.spam import load_image


# ==========================================
# 1. FEATURE CONFIGURATION
# ==========================================

NUM_FEATURES = 34671
NUM_SUBMODELS = 106
FEATURE_NAME = "Full SRM"

QS = (
    (1, 2),
    (1, 1.5, 2),
    (1, 1.5, 2),
    (1, 1.5, 2),
    (1, 1.5, 2),
)

DIRECTIONAL = True


# ==========================================
# 2. SRM FEATURE EXTRACTION
# ==========================================

def extract_srm(image: np.ndarray) -> np.ndarray:
    """
    Extract 34671 Full SRM features from
    an 8-bit grayscale image.
    """

    image = np.asarray(image)

    if image.ndim != 2:
        raise ValueError(
            "SRM requires a grayscale image."
        )

    if image.dtype != np.uint8:
        raise ValueError(
            "Expected uint8 pixel values."
        )

    if min(image.shape) < 16:
        raise ValueError(
            "Image is too small for this pipeline."
        )

    # Use the reference library implementation.
    submodels = sw.srm.extract(
        image,
        qs=[list(q) for q in QS],
        directional=DIRECTIONAL,
    )

    # Validate the number of SRM submodels.
    if len(submodels) != NUM_SUBMODELS:
        raise RuntimeError(
            f"Expected {NUM_SUBMODELS} submodels, "
            f"got {len(submodels)}."
        )

    # Use the official Sealwatch flatten function.
    features = sw.tools.flatten(submodels)

    features = np.asarray(
        features,
        dtype=np.float32,
    )

    # Validate feature dimensionality.
    if features.shape != (NUM_FEATURES,):
        raise RuntimeError(
            f"Invalid SRM feature shape: "
            f"{features.shape}"
        )

    # Reject invalid numerical values.
    if not np.all(np.isfinite(features)):
        raise RuntimeError(
            "SRM features contain invalid values."
        )

    return features


# ==========================================
# 3. FILE-BASED FEATURE EXTRACTION
# ==========================================

def extract_srm_from_file(file_path) -> np.ndarray:
    """
    Load an 8-bit grayscale image and
    extract Full SRM features.

    No resizing, compression or modification
    is applied to the input image.
    """

    image = load_image(file_path)

    return extract_srm(image)