import base64
from io import BytesIO

import numpy as np
import soundfile as sf
from PIL import Image

from inference.preview import build_preview


def test_image_preview(tmp_path):
    path = tmp_path / "sample.pgm"

    pixels = np.arange(
        256 * 256, dtype=np.uint16
    ).reshape(256, 256).astype(np.uint8)

    Image.fromarray(pixels).save(path)
    original = path.read_bytes()

    result = build_preview(path, "image")

    assert result["type"] == "image"
    assert result["width"] == 256
    assert result["height"] == 256
    assert result["bit_depth"] == 8
    assert result["format"] == "PGM"

    encoded = result["src"].split(",", 1)[1]
    decoded = base64.b64decode(encoded)

    with Image.open(BytesIO(decoded)) as img:
        assert img.format == "PNG"
        assert img.mode == "L"
        assert np.array_equal(
            np.asarray(img), pixels
        )

    assert path.read_bytes() == original


def test_audio_preview(tmp_path):
    path = tmp_path / "sample.wav"

    sr = 16000
    t = np.arange(sr * 3) / sr
    samples = 0.5 * np.sin(2 * np.pi * 440 * t)

    sf.write(path, samples, sr, subtype="PCM_16")

    result = build_preview(path, "audio")

    assert result["type"] == "audio"
    assert result["sample_rate"] == 16000
    assert result["channels"] == 1
    assert result["bit_depth"] == 16
    assert result["duration"] == 3.0
    assert result["samples"] == 48000

    assert len(result["waveform"]) == 240

    actual, _ = sf.read(path, dtype="float32")

    for point, chunk in zip(
        result["waveform"],
        np.array_split(actual, 240)
    ):
        assert point["y1"] == round(
            90 - float(np.max(chunk)) * 75, 2
        )
        assert point["y2"] == round(
            90 - float(np.min(chunk)) * 75, 2
        )


def test_audio_playback(tmp_path):
    path = tmp_path / "playback.wav"

    sf.write(
        path,
        np.zeros(48000),
        16000,
        subtype="PCM_16"
    )

    original = path.read_bytes()

    result = build_preview(path, "audio")

    assert result["audio_src"].startswith(
        "data:audio/wav;base64,"
    )

    encoded = result["audio_src"].split(",", 1)[1]

    assert base64.b64decode(encoded) == original
    assert path.read_bytes() == original
