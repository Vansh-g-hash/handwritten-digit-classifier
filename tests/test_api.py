"""FastAPI endpoint tests. Skipped automatically if no trained model artifacts exist."""

from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image

from src.utils.paths import MODEL_FILE

pytestmark = pytest.mark.skipif(
    not MODEL_FILE.exists(),
    reason="Requires trained model artifacts (run scripts/train.py + export_model.py).",
)


@pytest.fixture
def client():
    from fastapi.testclient import TestClient

    from api.main import app

    with TestClient(app) as c:
        yield c


@pytest.fixture
def digit_png_bytes():
    arr = np.full((40, 40), 200, dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def test_api_health(client):
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


def test_api_model_info(client):
    response = client.get("/api/v1/model-info")
    assert response.status_code == 200
    body = response.json()
    assert "model_version" in body
    assert body["input_shape"] == [28, 28, 1]


def test_api_predict(client, digit_png_bytes):
    response = client.post("/api/v1/predict", files={"file": ("digit.png", digit_png_bytes, "image/png")})
    assert response.status_code == 200
    body = response.json()
    assert body["predicted_class"] in [str(i) for i in range(10)]
    assert 0.0 <= body["calibrated_probability"] <= 1.0


def test_api_predict_batch(client, digit_png_bytes):
    response = client.post(
        "/api/v1/predict-batch",
        files=[
            ("files", ("a.png", digit_png_bytes, "image/png")),
            ("files", ("b.png", digit_png_bytes, "image/png")),
        ],
    )
    assert response.status_code == 200
    assert len(response.json()) == 2


def test_api_predict_invalid_upload(client):
    response = client.post("/api/v1/predict", files={"file": ("bad.txt", b"not an image", "text/plain")})
    assert response.status_code == 422
    assert "detail" in response.json()


def test_api_predict_no_raw_traceback_on_error(client):
    response = client.post("/api/v1/predict", files={"file": ("bad.png", b"", "image/png")})
    assert response.status_code in (422, 500)
    body = response.json()
    assert "Traceback" not in str(body)
