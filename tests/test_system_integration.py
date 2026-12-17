"""Integration tests for StegaDetect system."""

from io import BytesIO

import numpy as np
import pytest
import soundfile as sf
from PIL import Image

from app import app
from inference.engine import (
    MODEL_REGISTRY,
    list_models,
    missing_files,
    predict_file,
    get_threshold,
)
from inference.validate import validate_input


@pytest.fixture
def client():
    app.config["TESTING"] = True

    with app.test_client() as client:
        yield client


@pytest.fixture
def sample_image(tmp_path):
    path = tmp_path / "sample.pgm"

    rng = np.random.default_rng(42)
    pixels = rng.integers(
        0, 256, (256, 256), dtype=np.uint8
    )

    Image.fromarray(pixels).save(path)

    return path


@pytest.fixture
def sample_audio(tmp_path):
    path = tmp_path / "sample.wav"

    rng = np.random.default_rng(42)
    samples = rng.integers(
        -10000, 10000, 48000, dtype=np.int16
    )

    sf.write(path, samples, 16000, subtype="PCM_16")

    return path


def upload(client, path, model):
    return client.post(
        "/",
        data={
            "model": model,
            "file": (
                BytesIO(path.read_bytes()),
                path.name,
            ),
        },
        content_type="multipart/form-data",
    )


def assert_error(response, message):
    html = response.get_data(as_text=True)

    assert response.status_code in (200, 413)
    assert 'class="error-message"' in html
    assert message.lower() in html.lower()


# ========================================
# 1. MODEL REGISTRY
# ========================================

def test_model_registry():
    assert set(MODEL_REGISTRY) == {
        "spam", "srm", "cnn", "audio",
        "spam_optimized", "srm_optimized", "audio_optimized",
        "spam_full", "srm_full", "cnn_full"
    }


def test_model_status():
    models = list_models()

    assert len(models) == 10

    for model in models:
        assert model["available"] == (
            not missing_files(model["id"])
        )


# ========================================
# 2. FLASK AND FRONTEND
# ========================================

def test_homepage(client):
    response = client.get("/")

    assert response.status_code == 200
    assert b"StegaDetect" in response.data


@pytest.mark.parametrize(
    "path",
    [
        "/static/css/style.css",
        "/static/js/app.js",
    ],
)
def test_static_files(client, path):
    response = client.get(path)

    assert response.status_code == 200
    assert len(response.data) > 0


# ========================================
# 3. INPUT VALIDATION
# ========================================

def test_valid_image(sample_image):
    assert validate_input(str(sample_image)) == "image"


def test_valid_audio(sample_audio):
    assert validate_input(str(sample_audio)) == "audio"


# ========================================
# 4. REAL MODEL INFERENCE
# ========================================

@pytest.mark.parametrize("model", ["spam", "srm", "audio", "cnn", "cnn_full"])
def test_model_inference(model, sample_image, sample_audio):
    path = (
        sample_audio if model == "audio"
        else sample_image
    )

    prediction = predict_file(path, model)
    threshold = get_threshold(model)

    assert prediction.label in (0, 1)
    assert 0 <= prediction.score <= 1
    assert 0 <= threshold <= 1
    assert prediction.model_name
    assert prediction.label == int(
        prediction.score >= threshold
    )


# ========================================
# 5. END-TO-END UPLOAD
# ========================================

@pytest.mark.parametrize("model", ["spam", "srm", "audio", "cnn", "cnn_full"])
def test_upload_prediction(
    client, model, sample_image, sample_audio
):
    path = (
        sample_audio if model == "audio"
        else sample_image
    )

    expected = predict_file(path, model)
    response = upload(client, path, model)

    html = response.get_data(as_text=True)

    assert response.status_code == 200
    assert 'class="error-message"' not in html
    assert path.name in html
    assert "Điểm dự đoán Stego" in html
    assert expected.model_name in html
    assert f"{expected.score * 100:.2f}%" in html

    expected_class = (
        "STEGO" if expected.label == 1
        else "COVER"
    )

    assert f'<span class="verdict-label">{expected_class}</span>' in " ".join(html.split()).replace("> ", ">").replace(" <", "<")

    expected_verdict = (
        "PHÁT HIỆN DẤU HIỆU ẨN MÃ"
        if expected.label == 1
        else "CHƯA PHÁT HIỆN DẤU HIỆU ẨN MÃ"
    )

    assert f'<h2 class="verdict-title">{expected_verdict}</h2>' in " ".join(html.split()).replace("> ", ">").replace(" <", "<")

    threshold = get_threshold(model)
    assert expected.label == int(expected.score >= threshold)
    assert f"{threshold * 100:.2f}%" in html


# ========================================
# 6. EXCEPTION HANDLING
# ========================================

def test_missing_file(client):
    response = client.post(
        "/", data={"model": "spam"}
    )

    assert_error(response, "Vui lòng chọn file")


def test_invalid_model(client, sample_image):
    response = upload(
        client, sample_image, "unknown"
    )

    assert_error(response, "Mô hình không hợp lệ")


def test_invalid_extension(client, tmp_path):
    path = tmp_path / "invalid.txt"
    path.write_text("Invalid input")

    assert_error(
        upload(client, path, "spam"),
        "Định dạng không được hỗ trợ",
    )


def test_rgb_image(client, tmp_path):
    path = tmp_path / "rgb.png"
    Image.new("RGB", (256, 256)).save(path)

    assert_error(
        upload(client, path, "spam"),
        "grayscale",
    )


def test_wrong_image_size(client, tmp_path):
    path = tmp_path / "small.png"
    Image.new("L", (128, 128)).save(path)

    assert_error(
        upload(client, path, "spam"),
        "256",
    )


def test_short_audio(client, tmp_path):
    path = tmp_path / "short.wav"

    sf.write(
        path,
        np.zeros(16000),
        16000,
        subtype="PCM_16",
    )

    assert_error(
        upload(client, path, "audio"),
        "3 seconds",
    )


def test_wrong_modality(client, sample_audio):
    assert_error(
        upload(client, sample_audio, "spam"),
        "requires image",
    )


def test_corrupted_image(client, tmp_path):
    path = tmp_path / "broken.png"
    path.write_bytes(b"Invalid image content")

    assert_error(
        upload(client, path, "spam"),
        "image",
    )


def test_oversized_file(client):
    response = client.post(
        "/",
        data={
            "model": "spam",
            "file": (
                BytesIO(b"\x00" * (50 * 1024 * 1024 + 1)),
                "large.pgm",
            ),
        },
        content_type="multipart/form-data",
    )

    assert_error(response, "50 MB")


# ========================================
# 7. CNN INTEGRATION
# ========================================

def test_cnn_integration(client, sample_image):
    response = upload(client, sample_image, "cnn")

    if missing_files("cnn"):
        assert_error(
            response,
            "Mô hình chưa sẵn sàng",
        )
    else:
        html = response.get_data(as_text=True)

        assert response.status_code == 200
        assert 'class="error-message"' not in html
        assert "Điểm dự đoán Stego" in html
        assert "Yedroudj-Net" in html