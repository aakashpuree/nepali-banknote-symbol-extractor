"""End-to-end offline Nepali banknote verification and serial reading pipeline."""

from __future__ import annotations

import base64
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .classifier import NoteClassifier
from .geometry import BAND_FRACTION, STRIP_HEIGHT, STRIP_WIDTH, note_band_views, segment_and_rectify, strip_to_note_boxes
from .models import NOTE_CLASSIFIER_FILE, NOTE_CLASSES, resolve_device
from .serial_reader import SerialReader

ALLOWED_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
MAX_UPLOAD_BYTES = 15 * 1024 * 1024

# A Nepali note is accepted only when the classifier's top class is a Nepali
# side and its probability clears this threshold.
ACCEPT_THRESHOLD = 0.50

MESSAGE_FRONT_OK = "Nepali banknote front detected. Serial number: {english} ({devanagari})."
MESSAGE_FRONT_ONE_CORNER = " Read from one corner."
MESSAGE_FRONT_BOTH_CORNERS = " Confirmed on both corners."
MESSAGE_TURN_AROUND = (
    "Turn around - this is the back side of a Nepali banknote. "
    "Flip the note to the front to read the 6-digit serial number."
)
MESSAGE_FRONT_UNREADABLE = (
    "Nepali banknote front detected, but the 6-digit serial number could not be read reliably. "
    "Retake the photo with the whole note in frame, flat and evenly lit."
)
MESSAGE_OTHER_BANKNOTE = (
    "This looks like a banknote, but it is not a Nepali banknote. Only Nepali banknotes are supported."
)
MESSAGE_NOT_BANKNOTE = (
    "No Nepali banknote detected in this image. Upload a clear photo of a Nepali banknote (Rs. 5 to Rs. 1000)."
)


def read_image_file(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("The file is not a readable image.")
    return image


def decode_image_bytes(data: bytes) -> np.ndarray:
    arr = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("The uploaded data is not a readable image.")
    return image


def _wrap_text(text: str, width: int) -> list[str]:
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if len(candidate) <= width:
            current = candidate
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def _annotate(
    note_bgr: np.ndarray,
    label: str,
    message: str,
    serial_english: str | None,
    boxes_note: list[tuple[float, float, float, float]],
    accent_bgr: tuple[int, int, int],
) -> np.ndarray:
    vis = note_bgr.copy()
    h, w = vis.shape[:2]
    thickness = max(2, int(round(min(h, w) / 180)))
    cv2.rectangle(vis, (thickness, thickness), (w - thickness - 1, h - thickness - 1), accent_bgr, thickness)
    for x1, y1, x2, y2 in boxes_note:
        cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 220, 0), max(2, thickness - 1))
    banner_h = max(44, int(h * 0.115))
    overlay = vis.copy()
    cv2.rectangle(overlay, (0, 0), (w, banner_h), (24, 24, 24), -1)
    cv2.addWeighted(overlay, 0.72, vis, 0.28, 0, vis)
    font_scale = max(0.45, min(0.95, w / 1400.0))
    text = label.replace("_", " ").upper()
    if serial_english:
        text += f"  |  SERIAL {serial_english}"
    cv2.putText(vis, text, (14, int(banner_h * 0.42)), cv2.FONT_HERSHEY_SIMPLEX, font_scale, accent_bgr, max(1, int(round(font_scale * 2))), cv2.LINE_AA)
    lines = _wrap_text(message, max(40, int(w / (font_scale * 13))))
    y = int(banner_h * 0.76)
    for line in lines[:2]:
        cv2.putText(vis, line, (14, y), cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.66, (235, 235, 235), 1, cv2.LINE_AA)
        y += int(banner_h * 0.34)
    return vis


def _encode_data_url(image_bgr: np.ndarray, quality: int = 88) -> str:
    ok, buffer = cv2.imencode(".jpg", image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(buffer.tobytes()).decode("ascii")


class BanknoteScanner:
    """Loads the local models and scans images end to end."""

    def __init__(
        self,
        device: str | None = None,
        note_classifier: NoteClassifier | None = None,
        serial_reader: SerialReader | None = None,
        accept_threshold: float = ACCEPT_THRESHOLD,
    ):
        self.device = resolve_device(device)
        self.accept_threshold = float(accept_threshold)
        self.note_classifier = note_classifier or NoteClassifier(device=self.device)
        self._serial_reader = serial_reader
        self._serial_reader_error: str | None = None

    def _get_serial_reader(self) -> SerialReader:
        if self._serial_reader is None:
            try:
                self._serial_reader = SerialReader(device=self.device)
            except Exception as exc:  # pragma: no cover - missing/broken detector
                self._serial_reader_error = str(exc)
                raise
        return self._serial_reader

    def scan(self, image_bgr: np.ndarray, filename: str = "image", include_annotated: bool = False) -> dict[str, Any]:
        started = time.perf_counter()
        if image_bgr is None or image_bgr.size == 0:
            raise ValueError("Image is empty.")
        height, width = image_bgr.shape[:2]
        rect = segment_and_rectify(image_bgr)
        work = rect.image
        if work.shape[0] > work.shape[1] * 1.08:
            work = cv2.rotate(work, cv2.ROTATE_90_CLOCKWISE)
            rect.image = work

        classification = self.note_classifier.predict(work)
        label = classification["label"]
        label_conf = float(classification["confidence"])
        probs = classification["probabilities"]
        nepali_prob = float(probs.get("nepali_front", 0.0) + probs.get("nepali_back", 0.0))
        accepted = label in ("nepali_front", "nepali_back") and label_conf >= self.accept_threshold

        side: str | None = None
        action = "reject"
        message = MESSAGE_NOT_BANKNOTE
        serial: dict[str, Any] = {
            "status": "not_attempted",
            "valid": False,
            "devanagari": None,
            "english": None,
            "confidence": 0.0,
            "corners": "none",
            "view": None,
            "candidates": [],
        }
        accent = (60, 60, 220)  # red-ish in BGR
        boxes_note: list[tuple[float, float, float, float]] = []
        serial_reading: dict[str, Any] | None = None

        if accepted and label == "nepali_front":
            side = "front"
            try:
                reader = self._get_serial_reader()
                serial_reading = reader.read(work, BAND_FRACTION)
            except Exception as exc:  # pragma: no cover - defensive
                serial_reading = None
                serial_err = str(exc)
            else:
                serial_err = None
            if serial_reading is not None:
                valid = serial_reading["status"] == "ok" and bool(serial_reading.get("serial_english"))
                serial = {
                    "status": serial_reading["status"],
                    "valid": valid,
                    "devanagari": serial_reading["serial_devanagari"],
                    "english": serial_reading["serial_english"],
                    "confidence": float(serial_reading["confidence"]),
                    "corners": serial_reading["corners"],
                    "view": serial_reading["view"],
                    "candidates": serial_reading["candidates"],
                }
                if valid:
                    action = "read_serial"
                    suffix = MESSAGE_FRONT_BOTH_CORNERS if serial["corners"] == "both" else MESSAGE_FRONT_ONE_CORNER
                    message = MESSAGE_FRONT_OK.format(english=serial["english"], devanagari=serial["devanagari"]) + suffix
                    accent = (60, 190, 60)
                    view = serial_reading.get("view_by_name", {}).get(str(serial["view"]))
                    if view is not None:
                        for _, side_boxes in serial_reading.get("side_boxes", []):
                            boxes_note.extend(strip_to_note_boxes([(b.x1, b.y1, b.x2, b.y2) for b in side_boxes], view, work, BAND_FRACTION))
                else:
                    action = "retake"
                    message = MESSAGE_FRONT_UNREADABLE
                    accent = (0, 170, 255)
            else:
                action = "retake"
                message = MESSAGE_FRONT_UNREADABLE + (f" (reader error: {serial_err})" if serial_err else "")
                accent = (0, 170, 255)
        elif accepted and label == "nepali_back":
            side = "back"
            action = "turn_around"
            message = MESSAGE_TURN_AROUND
            accent = (230, 140, 30)
            serial["status"] = "not_applicable"
        elif label == "other_banknote" or nepali_prob >= 0.30:
            message = MESSAGE_OTHER_BANKNOTE if label == "other_banknote" else MESSAGE_NOT_BANKNOTE
        else:
            message = MESSAGE_NOT_BANKNOTE

        # cv2.putText cannot draw Devanagari; keep the preview banner ASCII-only
        # (the JSON/API message itself keeps both scripts).
        preview_message = message
        if serial.get("devanagari"):
            preview_message = message.replace(f" ({serial['devanagari']})", "")
        annotated = _annotate(work, label, preview_message, serial.get("english"), boxes_note, accent) if include_annotated else None

        result: dict[str, Any] = {
            "filename": filename,
            "is_nepali_banknote": bool(accepted),
            "banknote_type": label if accepted else ("nepali_uncertain" if nepali_prob >= 0.5 else label),
            "side": side,
            "action": action,
            "message": message,
            "serial": serial,
            "classification": {
                "label": label,
                "confidence": label_conf,
                "probabilities": probs,
                "accepted": bool(accepted),
            },
            "detection": {
                "method": rect.method,
                "quad_score": round(float(rect.quad_score), 4),
                "detected_note": rect.quad is not None,
                "rectified_size": [int(work.shape[1]), int(work.shape[0])],
            },
            "image": {"width": int(width), "height": int(height)},
            "elapsed_ms": None,
        }
        if include_annotated and annotated is not None:
            result["annotated_image"] = _encode_data_url(annotated)
        result["elapsed_ms"] = round((time.perf_counter() - started) * 1000.0, 1)
        return result


_SCANNER: BanknoteScanner | None = None


def get_scanner(**kwargs: Any) -> BanknoteScanner:
    global _SCANNER
    if _SCANNER is None or kwargs:
        _SCANNER = BanknoteScanner(**kwargs)
    return _SCANNER


def reset_scanner() -> None:
    global _SCANNER
    _SCANNER = None


def scan_array(image_bgr: np.ndarray, filename: str = "image", include_annotated: bool = False, scanner: BanknoteScanner | None = None) -> dict[str, Any]:
    """Scan an in-memory BGR image."""
    active = scanner or get_scanner()
    return active.scan(image_bgr, filename=filename, include_annotated=include_annotated)


def scan_path(path: str | Path, include_annotated: bool = False, scanner: BanknoteScanner | None = None) -> dict[str, Any]:
    """Scan an image file from disk."""
    image_path = Path(path)
    if image_path.suffix.lower() not in ALLOWED_SUFFIXES:
        raise ValueError(f"Unsupported image type: {image_path.suffix}. Use JPEG, PNG, WEBP or BMP.")
    image = read_image_file(image_path)
    return scan_array(image, filename=image_path.name, include_annotated=include_annotated, scanner=scanner)


# Backwards-compatible alias retained for early scripts.
scan_image = scan_path
