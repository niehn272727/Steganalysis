
"""Audio feature extraction for StegaDetect - TV4."""

from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import stats


EPS = 1e-12


def entropy(counts):
    """Shannon entropy in bits."""
    counts = np.asarray(counts, dtype=np.float64)
    total = counts.sum()

    if total <= 0:
        return 0.0

    p = counts[counts > 0] / total
    return float(-np.sum(p * np.log2(p)))


def read_audio(file_path):
    """Read PCM16 audio without destroying LSB information."""
    info = sf.info(str(file_path))

    if info.format != "WAV" or info.subtype != "PCM_16":
        raise ValueError("Audio must be WAV PCM16")

    if info.samplerate != 16000:
        raise ValueError("Sample rate must be 16000 Hz")

    if info.channels != 1:
        raise ValueError("Audio must be mono")

    samples, sr = sf.read(
        str(file_path),
        dtype="int16"
    )

    if len(samples) != 48000:
        raise ValueError("Audio must be exactly 3 seconds")

    return samples.astype(np.int32), sr


def extract_features(file_path, extended=False):
    """Extract baseline or extended audio features."""
    x, sr = read_audio(file_path)
    f = {}

    # 1. LSB and bit-plane features (10)
    for bit in range(4):
        plane = (x >> bit) & 1

        f[f"bit{bit}_ratio"] = float(plane.mean())
        f[f"bit{bit}_entropy"] = entropy(
            np.bincount(plane, minlength=2)
        )

    lsb = x & 1

    f["lsb_transition"] = float(
        np.mean(lsb[1:] != lsb[:-1])
    )

    f["lsb_pair_agreement"] = float(
        np.mean(lsb[::2] == lsb[1::2])
    )

    # 2. Histogram and entropy features (6)
    hist = np.bincount(
        x + 32768,
        minlength=65536
    ).astype(np.float64)

    even = hist[::2]
    odd = hist[1::2]
    pair_sum = even + odd

    f["sample_entropy"] = entropy(hist)

    f["hist_pair_chi2"] = float(
        np.sum((even - odd) ** 2 / (pair_sum + EPS))
        / len(x)
    )

    f["hist_pair_difference"] = float(
        np.sum(np.abs(even - odd)) / len(x)
    )

    f["hist_nonzero_ratio"] = float(
        np.count_nonzero(hist) / len(hist)
    )

    f["even_entropy"] = entropy(even)
    f["odd_entropy"] = entropy(odd)

    # 3. Residual and difference features (12)
    for order in (1, 2):
        d = np.diff(x, n=order).astype(np.float64)
        prefix = f"diff{order}"

        f[f"{prefix}_mean_abs"] = float(
            np.mean(np.abs(d))
        )

        f[f"{prefix}_std"] = float(np.std(d))

        f[f"{prefix}_zero_ratio"] = float(
            np.mean(d == 0)
        )

        f[f"{prefix}_entropy"] = entropy(
            np.unique(d, return_counts=True)[1]
        )

        if np.std(d) > EPS:
            f[f"{prefix}_skew"] = float(stats.skew(d))
            f[f"{prefix}_kurtosis"] = float(
                stats.kurtosis(d)
            )
        else:
            f[f"{prefix}_skew"] = 0.0
            f[f"{prefix}_kurtosis"] = 0.0

    # 4. Signal statistics (4)
    y = x.astype(np.float64) / 32768.0

    f["signal_mean"] = float(np.mean(y))
    f["signal_std"] = float(np.std(y))
    f["signal_rms"] = float(np.sqrt(np.mean(y ** 2)))

    f["zero_crossing_rate"] = float(
        np.mean(np.signbit(y[1:]) != np.signbit(y[:-1]))
    )

    # 5. Optional spectral and MFCC features (32)
    if extended:
        import librosa

        power = np.abs(np.fft.rfft(y)) ** 2
        freqs = np.fft.rfftfreq(len(y), 1 / sr)

        total_power = power.sum()
        p = power / (total_power + EPS)

        centroid = np.sum(freqs * p)

        f["spectral_entropy"] = entropy(power)
        f["spectral_centroid"] = float(centroid)

        f["spectral_bandwidth"] = float(
            np.sqrt(np.sum((freqs - centroid) ** 2 * p))
        )

        f["spectral_flatness"] = float(
            np.exp(np.mean(np.log(power + EPS)))
            / (np.mean(power) + EPS)
        )

        f["low_freq_ratio"] = float(
            p[freqs < 2000].sum()
        )

        f["high_freq_ratio"] = float(
            p[freqs >= 4000].sum()
        )

        mfcc = librosa.feature.mfcc(
            y=y,
            sr=sr,
            n_mfcc=13
        )

        for i in range(13):
            f[f"mfcc_{i + 1}_mean"] = float(
                mfcc[i].mean()
            )

            f[f"mfcc_{i + 1}_std"] = float(
                mfcc[i].std()
            )

    # Ensure all feature values are finite
    return {
        key: float(np.nan_to_num(
            value, nan=0.0, posinf=0.0, neginf=0.0
        ))
        for key, value in f.items()
    }


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser()
    parser.add_argument("file_path")
    parser.add_argument("--extended", action="store_true")
    args = parser.parse_args()

    features = extract_features(
        Path(args.file_path),
        extended=args.extended
    )

    print(json.dumps(features, indent=2))
    print(f"\nTotal features: {len(features)}")
