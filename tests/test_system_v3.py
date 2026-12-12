"""Regression tests for StegaDetect V3."""

import io

import numpy as np
import pytest
from PIL import Image

from app import app
from inference.engine import (
    MODEL_REGISTRY,
    predict_file,
    get_threshold,
)
from inference.optimization_view import (
    load_optimization,
    OPTIMIZATION_FIGURES,
)
from inference.benchmark_view import FIGURES


@pytest.mark.parametrize(
    "model_id,expected_threshold",
    [
        ("spam_optimized", 0.5391827821731567),
        ("srm_optimized", 0.6550536155700684),
    ],
)
def test_optimized_inference(
    tmp_path, model_id, expected_threshold
):
    rng = np.random.default_rng(42)
    pixels = rng.integers(
        0, 256, (256, 256), dtype=np.uint8
    )

    path = tmp_path / "sample.pgm"
    Image.fromarray(pixels).save(path)

    result = predict_file(path, model_id)
    threshold = get_threshold(model_id)

    assert threshold == pytest.approx(expected_threshold)
    assert 0 <= result.score <= 1
    assert result.label == int(result.score >= threshold)
    assert result.model_name == MODEL_REGISTRY[model_id]["name"]


def test_optimization_data():
    data = load_optimization()

    assert data is not None

    for feature, selected in [
        ("SPAM", "E5"),
        ("SRM", "E3"),
    ]:
        group = data["groups"][feature]
        rows = group["rows"]

        assert len(rows) == 6
        assert {r["experiment"] for r in rows} == {
            "E0", "E1", "E2", "E3", "E4", "E5"
        }

        assert group["baseline"]["experiment"] == "E0"
        assert group["optimized"]["experiment"] == selected

        best = max(
            rows,
            key=lambda r: r["validation_balanced_accuracy"]
        )

        assert best["experiment"] == selected

        for row in rows:
            assert row["validation_threshold"] == pytest.approx(
                row["test_threshold"]
            )

            assert sum(
                row["test_" + key]
                for key in ["tn", "fp", "fn", "tp"]
            ) == 81


def test_v3_homepage():
    with app.test_client() as client:
        response = client.get("/")

        assert response.status_code == 200
        assert b"BASELINE V2" in response.data
        assert b"OPTIMIZATION V3" in response.data
        assert b"spam_optimized" in response.data
        assert b"srm_optimized" in response.data


@pytest.mark.parametrize(
    "filename",
    [name for name, _ in OPTIMIZATION_FIGURES],
)
def test_optimization_figures(filename):
    with app.test_client() as client:
        response = client.get(
            "/optimization/figures/" + filename
        )

        assert response.status_code == 200
        assert response.mimetype == "image/png"

        with Image.open(io.BytesIO(response.data)) as img:
            img.verify()


@pytest.mark.parametrize(
    "filename",
    [
        name
        for figures in FIGURES.values()
        for name, _ in figures
    ],
)
def test_baseline_figures(filename):
    with app.test_client() as client:
        response = client.get(
            "/benchmark/figures/" + filename
        )

        assert response.status_code == 200
        assert response.mimetype == "image/png"

        with Image.open(io.BytesIO(response.data)) as img:
            img.verify()


@pytest.mark.parametrize(
    "url",
    [
        "/optimization/figures/unknown.png",
        "/benchmark/figures/unknown.png",
        "/optimization/figures/experiment_summary.csv",
        "/benchmark/figures/all_metrics.csv",
    ],
)
def test_invalid_figure(url):
    with app.test_client() as client:
        assert client.get(url).status_code == 404


@pytest.mark.parametrize(
    "model_id",
    ["spam_optimized", "srm_optimized"],
)
def test_optimized_web_upload(model_id):
    rng = np.random.default_rng(42)

    pixels = rng.integers(
        0, 256, (256, 256), dtype=np.uint8
    )

    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="PPM")
    buffer.seek(0)

    with app.test_client() as client:
        response = client.post(
            "/",
            data={
                "model": model_id,
                "file": (buffer, "sample.pgm"),
            },
            content_type="multipart/form-data",
        )

        assert response.status_code == 200
        assert b"data:image/png;base64," in response.data

        assert MODEL_REGISTRY[model_id]["name"].encode(
            "utf-8"
        ) in response.data
