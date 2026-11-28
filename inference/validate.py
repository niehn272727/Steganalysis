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
