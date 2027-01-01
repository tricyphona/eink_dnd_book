"""API tests with a stub recognizer; no model or Keras required."""

import io

import pytest
from fastapi.testclient import TestClient
from ocr_service.app import create_app
from ocr_service.preprocessing import EmptyImageError
from ocr_service.recognizer import StubRecognizer
from PIL import Image, ImageDraw


def _png_bytes(ink: bool = True) -> bytes:
    image = Image.new("RGB", (40, 40), (255, 255, 255))
    if ink:
        ImageDraw.Draw(image).rectangle((10, 10, 30, 30), fill=(0, 0, 0))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.fixture
def client() -> TestClient:
    return TestClient(create_app(StubRecognizer(text="-12")))


def test_health(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_recognize_raw_body(client: TestClient) -> None:
    response = client.post(
        "/recognize", content=_png_bytes(), headers={"content-type": "image/png"}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["text"] == "-12"
    assert [s["char"] for s in body["segments"]] == ["-", "1", "2"]


def test_recognize_multipart_upload(client: TestClient) -> None:
    response = client.post("/recognize", files={"file": ("digit.png", _png_bytes(), "image/png")})
    assert response.status_code == 200
    assert response.json()["text"] == "-12"


def test_recognize_empty_body_returns_400(client: TestClient) -> None:
    assert client.post("/recognize", content=b"").status_code == 400


def test_recognize_corrupt_image_returns_400(client: TestClient) -> None:
    assert client.post("/recognize", content=b"not an image").status_code == 400


def test_recognize_blank_image_returns_422() -> None:
    class BlankStub(StubRecognizer):
        def recognize(self, image):
            raise EmptyImageError("no ink found in image")

    client = TestClient(create_app(BlankStub()))
    response = client.post("/recognize", content=_png_bytes(ink=False))
    assert response.status_code == 422


def test_collect_mode_saves_training_files(tmp_path) -> None:
    client = TestClient(create_app(StubRecognizer(text="-12"), collect_dir=tmp_path))
    response = client.post(
        "/recognize", content=_png_bytes(), headers={"content-type": "image/png"}
    )
    assert response.status_code == 200

    images = list(tmp_path.glob("img_*.png"))
    assert len(images) == 1
    assert images[0].name.startswith("img_-12_")
    sidecar = images[0].with_suffix(".json")
    assert sidecar.exists()
    import json

    data = json.loads(sidecar.read_text(encoding="utf-8"))
    assert data["predicted"] == "-12"
    assert data["confidence"] == 0.5


def test_collect_mode_saves_unknown_for_empty_results(tmp_path) -> None:
    class BlankStub(StubRecognizer):
        def recognize(self, image):
            raise EmptyImageError("no ink found in image")

    client = TestClient(create_app(BlankStub(), collect_dir=tmp_path))
    response = client.post("/recognize", content=_png_bytes(ink=False))
    assert response.status_code == 422
    images = list(tmp_path.glob("img_unknown_*.png"))
    assert len(images) == 1


def test_no_collect_dir_writes_nothing(tmp_path) -> None:
    client = TestClient(create_app(StubRecognizer(text="-12")))
    response = client.post(
        "/recognize", content=_png_bytes(), headers={"content-type": "image/png"}
    )
    assert response.status_code == 200
    assert list(tmp_path.iterdir()) == []
