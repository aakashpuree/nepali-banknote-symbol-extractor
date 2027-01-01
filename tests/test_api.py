from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from nepali_banknote_scanner import api
from nepali_banknote_scanner.pipeline import BanknoteScanner

from test_pipeline import FakeNoteClassifier, FakeSerialReader, _note_image, _serial_result


class _FakeScanner:
    def __init__(self, label: str, serial: dict | None = None):
        self.inner = BanknoteScanner(
            device="cpu",
            note_classifier=FakeNoteClassifier(label),
            serial_reader=FakeSerialReader(serial) if serial is not None else None,
        )

    def scan(self, image_bgr, filename="image", include_annotated=False):
        return self.inner.scan(image_bgr, filename=filename, include_annotated=include_annotated)


def _png_bytes() -> bytes:
    ok, buf = cv2.imencode(".png", _note_image())
    assert ok
    return buf.tobytes()


def test_index_and_favicon(monkeypatch) -> None:
    client = TestClient(api.app)
    r = client.get("/")
    assert r.status_code == 200
    assert "Nepali Banknote Reader" in r.text
    assert client.get("/favicon.ico").status_code == 204


def test_health_reports_offline_and_models(monkeypatch) -> None:
    import nepali_banknote_scanner.models as models

    monkeypatch.setattr(models, "require_model_file", lambda filename: Path("ok.pt"))
    client = TestClient(api.app)
    for path in ("/health", "/api/health"):
        r = client.get(path)
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "ok"
        assert body["offline"] is True
        assert set(body["models"]) == {"note_classifier", "digit_detector", "digit_classifier"}


def test_scan_endpoints_with_front_serial(monkeypatch) -> None:
    monkeypatch.setattr(api, "get_scanner", lambda: _FakeScanner("nepali_front", _serial_result("०७०८०२")))
    client = TestClient(api.app)
    for path in ("/scan", "/api/scan"):
        r = client.post(path + "?include_annotated=true", files={"image": ("front.png", _png_bytes(), "image/png")})
        assert r.status_code == 200
        body = r.json()
        assert body["action"] == "read_serial"
        assert body["serial"]["english"] == "070802"
        assert body["filename"] == "front.png"
        assert body["annotated_image"].startswith("data:image/jpeg;base64,")


def test_scan_back_returns_turn_around(monkeypatch) -> None:
    monkeypatch.setattr(api, "get_scanner", lambda: _FakeScanner("nepali_back"))
    client = TestClient(api.app)
    r = client.post("/api/scan", files={"image": ("back.jpg", _png_bytes(), "image/jpeg")})
    assert r.status_code == 200
    body = r.json()
    assert body["action"] == "turn_around"
    assert "Turn around" in body["message"]
    assert "annotated_image" not in body


def test_scan_rejects_bad_uploads(monkeypatch) -> None:
    monkeypatch.setattr(api, "get_scanner", lambda: _FakeScanner("nepali_back"))
    client = TestClient(api.app)
    r = client.post("/api/scan", files={"image": ("note.gif", b"GIF89a", "image/gif")})
    assert r.status_code == 415
    r = client.post("/api/scan", files={"image": ("note.jpg", b"", "image/jpeg")})
    assert r.status_code == 422
    r = client.post("/api/scan", files={"image": ("note.jpg", b"not an image", "image/jpeg")})
    assert r.status_code == 422
    r = client.post("/api/scan", files={"image": ("big.jpg", b"x" * (15 * 1024 * 1024 + 1), "image/jpeg")})
    assert r.status_code == 413
    r = client.post("/api/scan")
    assert r.status_code == 422
