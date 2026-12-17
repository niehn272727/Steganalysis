"""Regression tests for the final StegaDetect dashboard."""

from io import BytesIO

import pytest
from PIL import Image

from app import app
from inference.engine import list_models
from inference.model_view import group_models
from inference.stage3_view import load_stage3
from inference.external_final_view import load_external_final


def test_model_grouping():
    models = list_models()
    groups = group_models(models)

    ids = [
        model["id"]
        for group in groups
        for model in group["models"]
    ]

    assert len(ids) == len(set(ids))
    assert set(ids) == {m["id"] for m in models}


def test_stage3_dashboard_data():
    data = load_stage3()

    assert data["total_models"] == 4
    assert data["image_test_samples"] == 4500
    assert data["audio_test_samples"] == 3060

    assert data["verified_models"] == 3
    assert data["verified_predictions"] == 12060
    assert data["assessed_models"] == 4
    assert data["assessed_predictions"] == 16560
    assert data["matched_predictions"] == 16559
    assert data["warning_models"] == ["cnn_full"]
    assert data["pending_models"] == []

    cnn = next(
        m for m in data["models"]
        if m["model_id"] == "cnn_full"
    )

    assert cnn["verified"] is False
    assert cnn["deployment_status"] == "PASS_WITH_WARNING"
    assert cnn["verification"]["status"] == "FAIL"
    assert cnn["verification"]["score_matches"] == 4500
    assert cnn["verification"]["label_matches"] == 4499

    cpu = cnn["verification"]["engine_metrics"]

    assert cpu["tn"] == 1143
    assert cpu["fp"] == 357
    assert cpu["fn"] == 969
    assert cpu["tp"] == 2031

    assert cpu["balanced_accuracy"] == pytest.approx(0.7195)
    assert cpu["fpr"] == pytest.approx(0.238)



def test_external_final_data():
    data = load_external_final()
    summary = data["summary"]

    assert summary["unique_samples"] == 100
    assert summary["evaluation_scope"] == "cover_only"
    assert summary["models_evaluated"] == 10
    assert summary["total_predictions"] == 500
    assert summary["pending_models"] == []
    assert summary["status"] == "COMPLETE"
    assert summary["external_stego_available"] is False


def test_final_homepage():
    with app.test_client() as client:
        response = client.get("/")

    assert response.status_code == 200

    html = response.get_data(as_text=True)

    assert 'id="stage3-evaluation"' in html
    assert 'id="external-final"' in html
    assert 'class="model-group"' in html

    assert "Baseline Models" in html
    assert "Pilot Optimization" in html
    assert "Stage 3 - Full Dataset" in html
    assert "PASS_WITH_WARNING" in html
    assert "Strict: FAIL" in html
    assert "CNN Full E1 - GPU vs CPU Deployment" in html
    assert "71.9500%" in html
    assert "23.8000%" in html



@pytest.mark.parametrize("filename", [
    "image_cover_comparison.png",
    "image_cover_confusion.png",
    "audio_cover_comparison.png",
    "fpr_reduction.png",
    "final_inference_time.png",
])
def test_external_final_figure(filename):
    with app.test_client() as client:
        response = client.get(
            "/external-final/figures/" + filename
        )

    assert response.status_code == 200

    with Image.open(BytesIO(response.data)) as img:
        assert img.format == "PNG"
        img.verify()


@pytest.mark.parametrize("filename", [
    "missing.png",
    "summary.json",
    "all_metrics.csv",
    "app.py",
])
def test_external_final_invalid_figure(filename):
    with app.test_client() as client:
        response = client.get(
            "/external-final/figures/" + filename
        )

    assert response.status_code == 404


# Final model upload tests

from pathlib import Path

DEMO_DIR = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "demo_samples"
)


@pytest.mark.parametrize("model_id,filename,expected", [
    ("spam_full", "cover_3.pgm", "Cover"),
    ("srm_full", "suniward_3.pgm", "Stego"),
    ("audio_optimized", "audio_cover.wav", "Cover"),
    ("audio_optimized", "audio_lsb_01.wav", "Stego"),
])
def test_final_model_upload(model_id, filename, expected):
    path = DEMO_DIR / filename

    if not path.is_file():
        pytest.skip(f"Demo sample unavailable: {filename}")

    with app.test_client() as client:
        with path.open("rb") as file:
            response = client.post(
                "/",
                data={
                    "model": model_id,
                    "file": (file, filename),
                },
                content_type="multipart/form-data",
            )

    assert response.status_code == 200

    html = response.get_data(as_text=True)

    assert 'class="verdict-title"' in html
    assert filename in html

    if expected == "Cover":
        assert "CHƯA PHÁT HIỆN DẤU HIỆU ẨN MÃ" in html
    else:
        assert "PHÁT HIỆN DẤU HIỆU ẨN MÃ" in html
        assert "CHƯA PHÁT HIỆN DẤU HIỆU ẨN MÃ" not in html


def test_final_upload_invalid_extension():
    with app.test_client() as client:
        response = client.post(
            "/",
            data={
                "model": "spam_full",
                "file": (BytesIO(b"invalid data"), "invalid.txt"),
            },
            content_type="multipart/form-data",
        )

    assert response.status_code == 200
    assert 'class="verdict-title"' not in response.get_data(
        as_text=True
    )


def test_final_upload_corrupted_image():
    with app.test_client() as client:
        response = client.post(
            "/",
            data={
                "model": "srm_full",
                "file": (BytesIO(b"invalid image"), "broken.pgm"),
            },
            content_type="multipart/form-data",
        )

    assert response.status_code == 200
    assert 'class="verdict-title"' not in response.get_data(
        as_text=True
    )
