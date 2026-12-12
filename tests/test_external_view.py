"""Tests for External Cover evaluation dashboard."""

from io import BytesIO

import pytest
from PIL import Image

from app import app
from inference import external_view
from inference.external_view import (
    load_external,
    EXTERNAL_FIGURES,
)


@pytest.fixture
def client():
    with app.test_client() as client:
        yield client


def test_external_load():
    assert load_external() is not None


def test_image_sample_count():
    assert load_external()["image_samples"] == 50


def test_audio_sample_count():
    assert load_external()["audio_samples"] == 50


def test_total_predictions():
    assert load_external()["total_predictions"] == 300


def test_image_model_ids():
    rows = load_external()["image"]

    assert {r["model_id"] for r in rows} == {
        "spam",
        "srm",
        "cnn",
        "spam_optimized",
        "srm_optimized",
    }


def test_spam_fpr_reduction():
    assert load_external()["spam_reduction"] == pytest.approx(58)


def test_srm_fpr_reduction():
    assert load_external()["srm_reduction"] == pytest.approx(34)


def test_audio_external_fpr():
    assert load_external()["audio"]["fpr"] == pytest.approx(0.92)


def test_audio_internal_fpr():
    assert load_external()["internal_audio_fpr"] == pytest.approx(714 / 765)


def test_audio_speakers():
    assert load_external()["audio"]["speakers"] == 40


@pytest.mark.parametrize(
    "model_id,tn,fp",
    [
        ("spam", 1, 49),
        ("srm", 0, 50),
        ("cnn", 7, 43),
        ("spam_optimized", 30, 20),
        ("srm_optimized", 17, 33),
    ],
)
def test_image_metrics(model_id, tn, fp):
    rows = load_external()["image"]

    row = next(
        r for r in rows
        if r["model_id"] == model_id
    )

    assert row["samples"] == 50
    assert row["tn"] == tn
    assert row["fp"] == fp
    assert row["specificity"] == pytest.approx(tn / 50)
    assert row["fpr"] == pytest.approx(fp / 50)


def test_homepage_external(client):
    response = client.get("/")
    html = response.get_data(as_text=True)

    assert response.status_code == 200
    assert "EXTERNAL EVALUATION" in html
    assert "External Image - BOWS2" in html
    assert "External Audio - LibriSpeech" in html
    assert "58.00" in html
    assert "34.00" in html


def test_previous_dashboards_preserved(client):
    html = client.get("/").get_data(as_text=True)

    assert "BASELINE V2" in html.upper()
    assert "OPTIMIZATION V3" in html


@pytest.mark.parametrize(
    "filename",
    [name for name, _ in EXTERNAL_FIGURES],
)
def test_external_figure(client, filename):
    response = client.get(
        f"/external/figures/{filename}"
    )

    assert response.status_code == 200
    assert response.mimetype == "image/png"

    with Image.open(BytesIO(response.data)) as im:
        assert im.format == "PNG"
        im.verify()


@pytest.mark.parametrize(
    "filename",
    [
        "invalid.png",
        "metrics.csv",
        "predictions.csv",
        "app.py",
    ],
)
def test_invalid_figure(client, filename):
    response = client.get(
        f"/external/figures/{filename}"
    )

    assert response.status_code == 404


def test_missing_external_data(monkeypatch, tmp_path):
    monkeypatch.setattr(
        external_view,
        "EXTERNAL_DIR",
        tmp_path,
    )

    assert load_external() is None


def test_missing_data_homepage(
    client, monkeypatch, tmp_path
):
    monkeypatch.setattr(
        external_view,
        "EXTERNAL_DIR",
        tmp_path,
    )

    response = client.get("/")
    html = response.get_data(as_text=True)

    assert response.status_code == 200
    assert "Chưa có dữ liệu External Evaluation" in html
