"""Buoc dau cua pipeline inference: kiem tra file dau vao."""
from __future__ import annotations

import os

IMAGE_EXT = {".png", ".pgm", ".bmp", ".tif", ".tiff"}
AUDIO_EXT = {".wav", ".flac"}
MAX_MB = 50


def detect_modality(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    if ext in IMAGE_EXT:
        return "image"
    if ext in AUDIO_EXT:
        return "audio"
    raise ValueError(f"Dinh dang khong ho tro: {ext}")


def validate_file(path: str) -> str:
    """Kiem tra ton tai, dung luong, dinh dang; tra ve 'image' hoac 'audio'."""
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    if os.path.getsize(path) > MAX_MB * 1024 * 1024:
        raise ValueError(f"File vuot qua {MAX_MB} MB")
    return detect_modality(path)


def validate_input(path: str) -> str:
    """Validate input content for StegaDetect inference."""

    modality = validate_file(path)
    ext = os.path.splitext(path)[1].lower()

    if modality == "image":
        from PIL import Image

        expected_formats = {
            ".pgm": "PPM",
            ".png": "PNG",
            ".bmp": "BMP",
            ".tif": "TIFF",
            ".tiff": "TIFF",
        }

        try:
            with Image.open(path) as img:
                if img.format != expected_formats[ext]:
                    raise ValueError(
                        "Image content does not match extension"
                    )

                if img.mode != "L":
                    raise ValueError(
                        "Image must be 8-bit grayscale"
                    )

                if img.size != (256, 256):
                    raise ValueError(
                        "Image must be 256x256 pixels"
                    )

                img.load()

        except OSError as e:
            raise ValueError("Invalid image file") from e

    elif modality == "audio":
        import soundfile as sf

        if ext != ".wav":
            raise ValueError("Audio must be WAV")

        try:
            info = sf.info(path)
        except (RuntimeError, OSError) as e:
            raise ValueError("Invalid audio file") from e

        if info.format != "WAV":
            raise ValueError("Audio must be WAV")

        if info.subtype != "PCM_16":
            raise ValueError("Audio must be PCM 16-bit")

        if info.samplerate != 16000:
            raise ValueError("Audio must be 16000 Hz")

        if info.channels != 1:
            raise ValueError("Audio must be mono")

        if info.frames != 48000:
            raise ValueError(
                "Audio must be exactly 3 seconds"
            )

    return modality
