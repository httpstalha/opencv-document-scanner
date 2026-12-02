import base64

import pytest
from fastapi.testclient import TestClient

from api import app

client = TestClient(app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_modes():
    response = client.get("/modes")
    assert response.status_code == 200
    assert set(response.json()["modes"]) == {"color", "gray", "bw"}
    assert response.json()["default"] == "bw"


def test_scan_endpoint(photo_bytes):
    response = client.post(
        "/scan?mode=bw",
        files={"file": ("photo.png", photo_bytes, "image/png")},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["detected"] is True
    assert body["confidence"] > 0.2
    assert len(body["corners"]) == 4
    assert body["mode"] == "bw"
    assert body["quality"]["output_width"] > 0
    png = base64.b64decode(body["image_png_base64"])
    assert png[:8] == b"\x89PNG\r\n\x1a\n"


def test_scan_endpoint_color_mode(photo_bytes):
    response = client.post(
        "/scan?mode=color",
        files={"file": ("photo.png", photo_bytes, "image/png")},
    )
    assert response.status_code == 200
    assert response.json()["mode"] == "color"


def test_scan_endpoint_rejects_garbage():
    response = client.post(
        "/scan",
        files={"file": ("photo.png", b"not an image", "image/png")},
    )
    assert response.status_code == 400


def test_scan_endpoint_requires_file():
    response = client.post("/scan")
    assert response.status_code == 422
