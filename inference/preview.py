"""Generate display-only previews for validated input."""

import base64
from pathlib import Path
from io import BytesIO

import numpy as np
import soundfile as sf
from PIL import Image


def build_preview(file_path, modality):
    if modality == "image":
        with Image.open(file_path) as img:
            buffer = BytesIO()
            img.save(buffer, format="PNG")

            encoded = base64.b64encode(
                buffer.getvalue()
            ).decode("ascii")

            return {
                "type": "image",
                "src": "data:image/png;base64," + encoded,
                "format": file_path.suffix.upper().lstrip("."),
                "width": img.width,
                "height": img.height,
                "mode": "Grayscale",
                "bit_depth": 8,
            }

    if modality == "audio":
        samples, sr = sf.read(
            file_path, dtype="float32"
        )

        chunks = np.array_split(samples, 240)

        waveform = []

        for i, chunk in enumerate(chunks):
            low = float(np.min(chunk))
            high = float(np.max(chunk))

            waveform.append({
                "x": round(10 + i * 580 / 239, 2),
                "y1": round(90 - high * 75, 2),
                "y2": round(90 - low * 75, 2),
            })

        return {
            "type": "audio",
            "audio_src": (
                "data:audio/wav;base64,"
                + base64.b64encode(
                    Path(file_path).read_bytes()
                ).decode("ascii")
            ),
            "waveform": waveform,
            "format": "WAV",
            "sample_rate": sr,
            "channels": 1,
            "bit_depth": 16,
            "duration": len(samples) / sr,
            "samples": len(samples),
        }

    raise ValueError("Unsupported preview modality")
