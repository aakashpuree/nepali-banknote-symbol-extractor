"""Devanagari serial number reader: YOLO digit detector + CNN glyph verifier.

The reader never guesses a serial number.  It accepts a reading only when six
Devanagari digits are detected on a single printed baseline, and it prefers the
strongest possible evidence: identical six-digit serials decoded at both the
left and right corners of the note.  A serial is only reported when the
confidence clears ``OK_THRESHOLD``; otherwise the status is ``"unreadable"``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from .devanagari import DEV_DIGITS, SERIAL_LENGTH, to_ascii_digits
from .digit_cnn import GlyphCNN
from .geometry import BAND_FRACTION, STRIP_HEIGHT, STRIP_WIDTH, StripView, note_band_views
from .models import DIGIT_CLASSIFIER_FILE, DIGIT_DETECTOR_FILE, require_model_file, resolve_device

# A reading below this confidence is reported as unreadable instead of guessed.
OK_THRESHOLD = 0.62


@dataclass
class DigitDetection:
    cls: int
    conf: float
    x1: float
    y1: float
    x2: float
    y2: float
    clf_cls: int | None = None
    clf_conf: float | None = None

    @property
    def w(self) -> float:
        return self.x2 - self.x1

    @property
    def h(self) -> float:
        return self.y2 - self.y1

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) / 2.0

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) / 2.0

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "cls": self.cls,
            "digit": DEV_DIGITS[self.cls],
            "conf": round(self.conf, 4),
            "box": [round(self.x1, 1), round(self.y1, 1), round(self.x2, 1), round(self.y2, 1)],
        }
        if self.clf_cls is not None:
            out["clf_digit"] = DEV_DIGITS[self.clf_cls]
            out["clf_conf"] = round(float(self.clf_conf or 0.0), 4)
        return out


@dataclass
class SerialCandidate:
    view: str
    side: str
    digits: str
    boxes: list[DigitDetection]
    confidence: float
    mean_height: float
    clf_digits: str | None = None
    agreement: float | None = None

    @property
    def ascii_digits(self) -> str:
        return to_ascii_digits(self.digits)

    def to_dict(self, include_boxes: bool = False) -> dict[str, Any]:
        out: dict[str, Any] = {
            "view": self.view,
            "side": self.side,
            "digits": self.digits,
            "ascii": self.ascii_digits,
            "confidence": round(self.confidence, 4),
            "box": [
                round(min(b.x1 for b in self.boxes), 1),
                round(min(b.y1 for b in self.boxes), 1),
                round(max(b.x2 for b in self.boxes), 1),
                round(max(b.y2 for b in self.boxes), 1),
            ],
        }
        if self.clf_digits is not None:
            out["clf_digits"] = self.clf_digits
            out["clf_agreement"] = round(float(self.agreement or 0.0), 3)
        if include_boxes:
            out["digit_boxes"] = [b.to_dict() for b in self.boxes]
        return out


# ---------------------------------------------------------------------------
# Grouping logic (pure functions, unit-tested)
# ---------------------------------------------------------------------------

def _chain_candidates(detections: list[DigitDetection], strip_w: float = STRIP_WIDTH, strip_h: float = STRIP_HEIGHT) -> list[SerialCandidate]:
    dets = [
        d
        for d in detections
        if d.h >= strip_h * 0.10 and d.h <= strip_h * 0.68 and d.w >= 3.0 and d.conf > 0.0
    ]
    dets.sort(key=lambda d: (d.x1, d.x2))
    n = len(dets)
    if n < SERIAL_LENGTH:
        return []

    chains: list[list[int]] = [[i] for i in range(n)]
    complete: list[list[int]] = []

    def chain_stats(chain: list[int]) -> tuple[float, float]:
        hs = [dets[i].h for i in chain]
        mean_h = sum(hs) / len(hs)
        mean_cy = sum(dets[i].cy for i in chain) / len(chain)
        return mean_h, mean_cy

    while chains:
        chain = chains.pop()
        if len(chain) == SERIAL_LENGTH:
            complete.append(chain)
            continue
        last = dets[chain[-1]]
        mean_h, _ = chain_stats(chain)
        for j in range(chain[-1] + 1, n):
            d = dets[j]
            gap = d.x1 - last.x2
            if gap < -0.35 * mean_h or gap > 0.60 * mean_h:
                continue
            ratio = d.h / mean_h
            if ratio < 0.68 or ratio > 1.47:
                continue
            # Neighbouring glyphs on a slightly tilted serial line drift by a
            # fraction of the glyph height; the full-chain check fits a line.
            if abs(d.cy - last.cy) > 0.45 * mean_h:
                continue
            # A genuine next glyph must start after the previous glyph's left edge.
            if d.cx <= last.cx:
                continue
            chains.append(chain + [j])

    candidates: list[SerialCandidate] = []
    for chain in complete:
        candidate = _evaluate_chain([dets[i] for i in chain], strip_w=strip_w, strip_h=strip_h)
        if candidate is not None:
            candidates.append(candidate)

    # keep the best candidate per (side, digits) and then top few overall
    best: dict[tuple[str, str], SerialCandidate] = {}
    for c in candidates:
        key = (c.side, c.digits)
        if key not in best or c.confidence > best[key].confidence:
            best[key] = c
    ordered = sorted(best.values(), key=lambda c: c.confidence, reverse=True)
    return ordered


def _evaluate_chain(boxes: list[DigitDetection], strip_w: float, strip_h: float) -> SerialCandidate | None:
    if len(boxes) != SERIAL_LENGTH:
        return None
    hs = [b.h for b in boxes]
    mean_h = float(np.mean(hs))
    if mean_h <= 0 or min(hs) / max(hs) < 0.68:
        return None
    cv_h = float(np.std(hs) / mean_h)
    if cv_h > 0.14:
        return None
    # Serials can be printed along a slightly slanted baseline in tilted crops:
    # allow a consistent linear slope but reject glyphs that jump off the line.
    cxs = np.array([b.cx for b in boxes], dtype=np.float64)
    cys = np.array([b.cy for b in boxes], dtype=np.float64)
    line = np.polyfit(cxs, cys, 1)
    if abs(float(line[0])) > 0.55:
        return None
    residuals = np.abs(cys - np.polyval(line, cxs))
    if float(residuals.max()) > 0.18 * mean_h:
        return None
    gaps = [boxes[i + 1].x1 - boxes[i].x2 for i in range(SERIAL_LENGTH - 1)]
    if any(g < -0.35 * mean_h or g > 0.60 * mean_h for g in gaps):
        return None
    total_w = boxes[-1].x2 - boxes[0].x1
    width_ratio = total_w / mean_h
    if width_ratio < 2.3 or width_ratio > 7.4:
        return None
    cx = (boxes[0].x1 + boxes[-1].x2) / 2.0
    if cx < 0.45 * strip_w:
        side = "left"
    elif cx > 0.55 * strip_w:
        side = "right"
    else:
        return None

    all_have_clf = all(b.clf_cls is not None for b in boxes)
    chosen: list[int] = []
    digit_confs: list[float] = []
    agree_count = 0
    for b in boxes:
        if b.clf_cls is None:
            chosen.append(b.cls)
            digit_confs.append(b.conf)
            continue
        clf_conf = float(b.clf_conf or 0.0)
        if int(b.clf_cls) == b.cls:
            agree_count += 1
            chosen.append(b.cls)
            # Both models agree: trust the glyph CNN's calibrated confidence
            # while still accounting for detector support.
            digit_confs.append(0.75 * clf_conf + 0.25 * b.conf)
        elif clf_conf >= 0.80:
            # The detector's digit head can confuse visually similar real
            # glyphs (e.g. २/८, ४/५); a confident glyph-CNN correction wins,
            # with a small disagreement penalty.
            chosen.append(int(b.clf_cls))
            digit_confs.append(clf_conf * 0.85)
        else:
            chosen.append(b.cls)
            digit_confs.append(b.conf * 0.85)

    digits = "".join(DEV_DIGITS[c] for c in chosen)
    clf_digits = None
    agreement = None
    if all_have_clf:
        clf_digits = "".join(DEV_DIGITS[int(b.clf_cls)] for b in boxes)
        agreement = agree_count / SERIAL_LENGTH
    mean_conf = float(np.mean(digit_confs))
    min_conf = float(np.min(digit_confs))
    if mean_conf < 0.50 or min_conf < 0.25:
        return None
    conf_factor = 0.72 + 0.28 * min_conf
    height_factor = 1.0 - min(0.15, cv_h)
    agree_factor = 0.88 + 0.12 * agreement if agreement is not None else 1.0
    score = mean_conf * conf_factor * height_factor * agree_factor
    return SerialCandidate(
        view="",
        side=side,
        digits=digits,
        boxes=list(boxes),
        confidence=float(score),
        mean_height=mean_h,
        clf_digits=clf_digits,
        agreement=agreement,
    )


def aggregate_candidates(view_candidates: list[tuple[str, list[SerialCandidate]]]) -> dict[str, Any]:
    """Combine candidates from several strip views into one serial estimate.

    ``view_candidates`` is a list of ``(view_name, candidates)`` pairs.  Left and
    right corner groups that decode to the same six digits in the same view are
    the strongest evidence; single-corner reads are accepted at a discount.
    """
    by_digits: dict[str, dict[str, Any]] = {}

    def entry(digits: str) -> dict[str, Any]:
        return by_digits.setdefault(digits, {"pairs": [], "singles": []})

    for view_name, candidates in view_candidates:
        for c in candidates:
            c.view = view_name
            entry(c.digits)["singles"].append(c)
        left = [c for c in candidates if c.side == "left"]
        right = [c for c in candidates if c.side == "right"]
        for l in left:
            for r in right:
                if l.digits == r.digits:
                    pair_conf = 0.60 * ((l.confidence + r.confidence) / 2.0) + 0.40 * min(l.confidence, r.confidence) + 0.04
                    entry(l.digits)["pairs"].append((min(1.0, pair_conf), l, r, view_name))

    ranked: list[dict[str, Any]] = []
    for digits, groups in by_digits.items():
        best_pair = max(groups["pairs"], key=lambda t: t[0]) if groups["pairs"] else None
        best_single = max(groups["singles"], key=lambda c: c.confidence) if groups["singles"] else None
        if best_pair is not None:
            pair_conf, l, r, view_name = best_pair
            quality = pair_conf
            corners = "both"
            view = view_name
            conf = pair_conf
        elif best_single is not None:
            quality = best_single.confidence * 0.88
            corners = "single"
            view = best_single.view
            conf = quality
        else:
            continue
        ranked.append(
            {
                "digits": digits,
                "confidence": min(1.0, conf),
                "corners": corners,
                "view": view,
                "pair": best_pair,
                "single": best_single,
            }
        )

    ranked.sort(key=lambda r: r["confidence"], reverse=True)
    if not ranked:
        return {
            "status": "unreadable",
            "serial_devanagari": None,
            "serial_english": None,
            "confidence": 0.0,
            "corners": "none",
            "view": None,
            "candidates": [],
        }

    best = ranked[0]
    second_conf = ranked[1]["confidence"] if len(ranked) > 1 else 0.0
    margin = best["confidence"] - second_conf
    # Ambiguity between two different readings lowers the final confidence.
    ambiguity_factor = 0.82 + 0.18 * min(1.0, margin / 0.25)
    final_conf = float(np.clip(best["confidence"] * ambiguity_factor, 0.0, 1.0))
    valid = final_conf >= OK_THRESHOLD

    chosen_boxes: list[DigitDetection] = []
    chosen_side_boxes: list[tuple[str, list[DigitDetection]]] = []
    if best["pair"] is not None:
        _, l, r, _ = best["pair"]
        chosen_boxes = l.boxes + r.boxes
        chosen_side_boxes = [("left", l.boxes), ("right", r.boxes)]
    elif best["single"] is not None:
        s = best["single"]
        chosen_boxes = s.boxes
        chosen_side_boxes = [(s.side, s.boxes)]

    return {
        "status": "ok" if valid else "unreadable",
        "serial_devanagari": best["digits"] if valid else None,
        "serial_english": to_ascii_digits(best["digits"]) if valid else None,
        "confidence": round(final_conf, 4),
        "raw_confidence": round(best["confidence"], 4),
        "corners": best["corners"],
        "view": best["view"],
        "boxes": chosen_boxes,
        "side_boxes": chosen_side_boxes,
        "candidates": [
            {
                "digits": r["digits"],
                "ascii": to_ascii_digits(r["digits"]),
                "confidence": round(r["confidence"], 4),
                "corners": r["corners"],
                "view": r["view"],
            }
            for r in ranked[:5]
        ],
    }


# ---------------------------------------------------------------------------
# Glyph crop helper
# ---------------------------------------------------------------------------

def crop_glyph_patch(strip_bgr: np.ndarray, detection: DigitDetection, out_size: int = 64) -> np.ndarray:
    """Crop a square patch around a detected glyph, matching training crops."""
    h, w = strip_bgr.shape[:2]
    bw = max(2.0, detection.w)
    bh = max(2.0, detection.h)
    cx, cy = detection.cx, detection.cy
    side = max(bw, bh) * 1.32
    side = max(side, 16.0)
    sx1 = int(round(cx - side / 2))
    sy1 = int(round(cy - side / 2))
    sx2 = sx1 + int(round(side))
    sy2 = sy1 + int(round(side))
    patch = np.zeros((sy2 - sy1, sx2 - sx1, 3), dtype=np.uint8)
    ix1, iy1 = max(0, sx1), max(0, sy1)
    ix2, iy2 = min(w, sx2), min(h, sy2)
    if ix2 > ix1 and iy2 > iy1:
        patch[iy1 - sy1 : iy2 - sy1, ix1 - sx1 : ix2 - sx1] = strip_bgr[iy1:iy2, ix1:ix2]
    return cv2.resize(patch, (out_size, out_size), interpolation=cv2.INTER_AREA)


# ---------------------------------------------------------------------------
# Model wrappers
# ---------------------------------------------------------------------------

class DigitDetector:
    """Wrapper around the Ultralytics YOLO Devanagari digit detector."""

    def __init__(self, checkpoint: Path | None = None, device: str | None = None):
        from ultralytics import YOLO

        path = checkpoint or require_model_file(DIGIT_DETECTOR_FILE)
        self.model = YOLO(str(path))
        device_name = resolve_device(device)
        self.device_arg: Any = 0 if device_name in ("cuda", "cuda:0") else device_name
        self.names = self.model.names

    def detect(self, strip_bgr: np.ndarray, conf: float = 0.10, iou: float = 0.45, imgsz: int = 1280) -> list[DigitDetection]:
        results = self.model.predict(
            strip_bgr,
            imgsz=imgsz,
            conf=conf,
            iou=iou,
            device=self.device_arg,
            verbose=False,
            max_det=80,
            save=False,
        )
        if not results:
            return []
        result = results[0]
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return []
        xyxy = boxes.xyxy.detach().cpu().numpy()
        confs = boxes.conf.detach().cpu().numpy()
        clss = boxes.cls.detach().cpu().numpy().astype(int)
        out: list[DigitDetection] = []
        for (x1, y1, x2, y2), c, k in zip(xyxy, confs, clss):
            out.append(DigitDetection(cls=int(k), conf=float(c), x1=float(x1), y1=float(y1), x2=float(x2), y2=float(y2)))
        return out


class DigitClassifier:
    """CNN verifier for 64x64 glyph crops."""

    def __init__(self, checkpoint: Path | None = None, device: str | None = None):
        path = checkpoint or require_model_file(DIGIT_CLASSIFIER_FILE)
        self.device_name = resolve_device(device)
        self.device = torch.device(self.device_name if self.device_name in ("cpu", "cuda") else ("cuda" if self.device_name.isdigit() else self.device_name))
        ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
        self.img_size = int(ckpt.get("img_size", 64))
        self.classes = list(ckpt.get("classes", list(DEV_DIGITS)))
        self.model = GlyphCNN(num_classes=len(self.classes))
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.to(self.device).eval()

    @torch.no_grad()
    def predict_batch(self, patches_bgr: list[np.ndarray]) -> list[tuple[int, float]]:
        if not patches_bgr:
            return []
        batch = []
        for p in patches_bgr:
            arr = cv2.cvtColor(p, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            arr = (arr - 0.5) / 0.5
            batch.append(arr.transpose(2, 0, 1))
        tensor = torch.from_numpy(np.stack(batch)).float().to(self.device)
        logits = self.model(tensor)
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        out: list[tuple[int, float]] = []
        for row in probs:
            idx = int(row.argmax())
            out.append((idx, float(row[idx])))
        return out


class SerialReader:
    """Reads the 6-digit Devanagari serial number from a rectified note front."""

    def __init__(
        self,
        detector: DigitDetector | None = None,
        digit_classifier: DigitClassifier | None = None,
        detector_checkpoint: Path | None = None,
        classifier_checkpoint: Path | None = None,
        device: str | None = None,
    ):
        self.detector = detector or DigitDetector(detector_checkpoint, device)
        if digit_classifier is not None:
            self.digit_classifier: DigitClassifier | None = digit_classifier
        else:
            try:
                self.digit_classifier = DigitClassifier(classifier_checkpoint, device)
            except FileNotFoundError:
                self.digit_classifier = None

    def read_views(self, views: list[StripView], conf: float = 0.10) -> dict[str, Any]:
        per_view: list[tuple[str, list[SerialCandidate]]] = []
        view_by_name: dict[str, StripView] = {}
        detections_by_view: dict[str, list[DigitDetection]] = {}
        for view in views:
            view_by_name[view.name] = view
            dets = self.detector.detect(view.strip, conf=conf)
            if dets and self.digit_classifier is not None:
                patches = [crop_glyph_patch(view.strip, d) for d in dets]
                preds = self.digit_classifier.predict_batch(patches)
                for d, (c, p) in zip(dets, preds):
                    d.clf_cls = c
                    d.clf_conf = p
            detections_by_view[view.name] = dets
            cands = _chain_candidates(dets)
            for c in cands:
                c.view = view.name
            per_view.append((view.name, cands))

        agg = aggregate_candidates(per_view)
        agg["view_by_name"] = view_by_name
        agg["detections_by_view"] = detections_by_view
        agg["per_view_candidates"] = [
            {"view": name, "candidates": [c.to_dict() for c in cands]} for name, cands in per_view
        ]
        return agg

    def read(self, rectified_bgr: np.ndarray, band_fraction: float = BAND_FRACTION) -> dict[str, Any]:
        h, w = rectified_bgr.shape[:2]
        landscape = rectified_bgr
        if h > w * 1.08:
            # Sideways note that rectification left vertical: normalize for reading.
            landscape = cv2.rotate(rectified_bgr, cv2.ROTATE_90_CLOCKWISE)
        views = note_band_views(landscape, band_fraction)
        result = self.read_views(views)
        return result
