import base64
from pathlib import Path

import cv2
import numpy as np
import pytest

from nepali_banknote_scanner.geometry import build_strip_view
from nepali_banknote_scanner.pipeline import (
    BanknoteScanner,
    MESSAGE_FRONT_BOTH_CORNERS,
    MESSAGE_FRONT_ONE_CORNER,
    MESSAGE_TURN_AROUND,
    decode_image_bytes,
    scan_array,
    scan_path,
)
from nepali_banknote_scanner.serial_reader import DigitDetection


def _note_image(w: int = 640, h: int = 320) -> np.ndarray:
    img = np.full((h, w, 3), 210, dtype=np.uint8)
    cv2.rectangle(img, (5, 5), (w - 6, h - 6), (40, 90, 140), 4)
    cv2.circle(img, (w // 2, h // 2), h // 4, (30, 70, 110), 3)
    cv2.putText(img, "100", (40, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (20, 60, 100), 3)
    return img


class FakeNoteClassifier:
    def __init__(self, label: str, confidence: float = 0.95, probs: dict | None = None):
        self.label = label
        self.confidence = confidence
        self.probs = probs or {label: confidence}

    def predict(self, image_bgr: np.ndarray) -> dict:
        probs = {k: 0.0 for k in ("nepali_front", "nepali_back", "other_banknote", "not_note")}
        probs.update(self.probs)
        return {"label": self.label, "confidence": self.confidence, "probabilities": probs}


class FakeSerialReader:
    def __init__(self, result: dict | None = None, exc: Exception | None = None):
        self.result = result
        self.exc = exc

    def read(self, rectified_bgr: np.ndarray, band_fraction: float = 0.27) -> dict:
        if self.exc is not None:
            raise self.exc
        assert self.result is not None
        return self.result


def _serial_result(digits: str = "070802", corners: str = "both") -> dict:
    note = _note_image()
    view = build_strip_view(note, "bottom", rotated=True)
    det = DigitDetection(cls=0, conf=0.9, x1=100, y1=40, x2=130, y2=100)
    side_boxes = [("left", [det] * 6)] if corners == "single" else [("left", [det] * 6), ("right", [det] * 6)]
    ascii_digits = digits.translate(str.maketrans("०१२३४५६७८९", "0123456789"))
    return {
        "status": "ok",
        "serial_devanagari": digits,
        "serial_english": ascii_digits,
        "confidence": 0.91,
        "corners": corners,
        "view": view.name,
        "candidates": [{"digits": digits, "ascii": ascii_digits, "confidence": 0.91, "corners": corners, "view": view.name}],
        "view_by_name": {view.name: view},
        "side_boxes": side_boxes,
        "detections_by_view": {},
        "per_view_candidates": [],
    }


def _unreadable_result() -> dict:
    return {
        "status": "unreadable",
        "serial_devanagari": None,
        "serial_english": None,
        "confidence": 0.3,
        "corners": "none",
        "view": None,
        "candidates": [],
        "view_by_name": {},
        "side_boxes": [],
        "detections_by_view": {},
        "per_view_candidates": [],
    }


def _scanner(label: str, serial: FakeSerialReader | None = None, confidence: float = 0.95, probs: dict | None = None) -> BanknoteScanner:
    return BanknoteScanner(
        device="cpu",
        note_classifier=FakeNoteClassifier(label, confidence, probs),
        serial_reader=serial,  # type: ignore[arg-type]
    )


def test_back_side_triggers_turn_around_and_skips_serial_reader() -> None:
    scanner = _scanner("nepali_back", FakeSerialReader(exc=AssertionError("should not read back")))
    result = scanner.scan(_note_image(), filename="back.jpg")
    assert result["is_nepali_banknote"] is True
    assert result["side"] == "back"
    assert result["action"] == "turn_around"
    assert result["message"] == MESSAGE_TURN_AROUND
    assert "Turn around" in result["message"]
    assert result["serial"]["valid"] is False
    assert result["serial"]["status"] == "not_applicable"


def test_front_with_valid_serial_reports_six_digits_and_both_corners() -> None:
    scanner = _scanner("nepali_front", FakeSerialReader(_serial_result("०७०८०२", "both")))
    result = scanner.scan(_note_image(), include_annotated=True)
    assert result["side"] == "front"
    assert result["action"] == "read_serial"
    serial = result["serial"]
    assert serial["valid"] is True
    assert serial["english"] == "070802"
    assert serial["devanagari"] == "०७०८०२"
    assert serial["corners"] == "both"
    assert "070802" in result["message"]
    assert MESSAGE_FRONT_BOTH_CORNERS.strip() in result["message"]
    assert result["annotated_image"].startswith("data:image/jpeg;base64,")
    decoded = base64.b64decode(result["annotated_image"].split(",", 1)[1])
    assert len(decoded) > 100


def test_front_single_corner_read_is_marked_as_such() -> None:
    scanner = _scanner("nepali_front", FakeSerialReader(_serial_result("०००१०२", "single")))
    result = scanner.scan(_note_image())
    assert result["action"] == "read_serial"
    assert result["serial"]["english"] == "000102"
    assert result["serial"]["corners"] == "single"
    assert MESSAGE_FRONT_ONE_CORNER.strip() in result["message"]


def test_front_unreadable_asks_for_retake() -> None:
    scanner = _scanner("nepali_front", FakeSerialReader(_unreadable_result()))
    result = scanner.scan(_note_image())
    assert result["side"] == "front"
    assert result["action"] == "retake"
    assert result["serial"]["valid"] is False
    assert "could not be read" in result["message"]


def test_front_serial_reader_failure_is_reported_as_retake() -> None:
    scanner = _scanner("nepali_front", FakeSerialReader(exc=RuntimeError("detector broke")))
    result = scanner.scan(_note_image())
    assert result["action"] == "retake"
    assert result["serial"]["valid"] is False
    assert "could not be read" in result["message"]


def test_other_banknote_is_rejected_with_specific_message() -> None:
    scanner = _scanner("other_banknote")
    result = scanner.scan(_note_image(), filename="dollar.jpg")
    assert result["is_nepali_banknote"] is False
    assert result["side"] is None
    assert result["action"] == "reject"
    assert "not a nepali banknote" in result["message"].lower()


def test_non_note_image_is_rejected() -> None:
    scanner = _scanner("not_note", probs={"not_note": 0.97, "other_banknote": 0.02})
    result = scanner.scan(_note_image(), filename="cat.jpg")
    assert result["is_nepali_banknote"] is False
    assert result["action"] == "reject"
    assert "No Nepali banknote detected" in result["message"]


def test_low_confidence_nepali_front_is_not_accepted() -> None:
    scanner = _scanner("nepali_front", FakeSerialReader(_serial_result()), confidence=0.35, probs={"nepali_front": 0.35, "not_note": 0.6})
    result = scanner.scan(_note_image())
    assert result["is_nepali_banknote"] is False
    assert result["serial"]["valid"] is False


def test_scan_path_and_decode_errors(tmp_path: Path) -> None:
    scanner = _scanner("nepali_back")
    img_path = tmp_path / "note.png"
    cv2.imwrite(str(img_path), _note_image())
    result = scan_path(img_path, scanner=scanner)
    assert result["filename"] == "note.png"
    assert result["action"] == "turn_around"

    bad = tmp_path / "note.gif"
    bad.write_bytes(b"GIF89a")
    with pytest.raises(ValueError):
        scan_path(bad, scanner=scanner)
    with pytest.raises(ValueError):
        decode_image_bytes(b"not an image")
    with pytest.raises(ValueError):
        scan_array(np.zeros((0, 0, 3), dtype=np.uint8), scanner=scanner)
