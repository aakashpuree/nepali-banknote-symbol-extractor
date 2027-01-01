"""Banknote localization, perspective rectification and serial strip views.

The classical quad detector below is a cleaned-up, library-friendly version of
``scripts/crop_banknotes.py``.  It finds the largest banknote-shaped convex
quadrilateral in an image using edge and saturation masks, then perspective
warps it to a flat rectangle.  It is fast, offline and needs no learned
weights, which makes it a reliable default for isolated or photographed notes.

If the detector finds nothing, the trimmed source image is returned unchanged
and the downstream classifier decides whether it contains a Nepali banknote.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

# Fraction of the rectified note height used for serial strip extraction.
# Serial numbers sit in the bottom corners of Nepali notes; an upside-down
# upload turns them into the top corners, which is why both edges are checked.
BAND_FRACTION = 0.27
STRIP_WIDTH = 1280
STRIP_HEIGHT = 224


@dataclass
class RectificationResult:
    image: np.ndarray
    method: str
    quad: np.ndarray | None
    quad_score: float
    source_size: tuple[int, int]  # (width, height) of the input image

    @property
    def size(self) -> tuple[int, int]:
        return int(self.image.shape[1]), int(self.image.shape[0])


def trim_black_bars(gray: np.ndarray, thresh: int = 20) -> tuple[int, int]:
    """Return (top, bottom) row bounds with letterbox bars removed."""
    h = gray.shape[0]
    row_mean = gray.mean(axis=1)
    mask = row_mean > thresh
    top = 0
    while top < h and not mask[top]:
        top += 1
    bottom = h
    while bottom > top and not mask[bottom - 1]:
        bottom -= 1
    if (top > int(h * 0.02) or bottom < int(h * 0.98)) and (bottom - top) > int(h * 0.5):
        return top, bottom
    return 0, h


def order_points(pts: np.ndarray) -> np.ndarray:
    """Order four points as top-left, top-right, bottom-right, bottom-left."""
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def expand_quad(quad: np.ndarray, img_w: int, img_h: int, pad: float) -> np.ndarray:
    if pad <= 0:
        return quad
    center = quad.mean(axis=0)
    expanded = center + (quad - center) * (1.0 + pad)
    expanded[:, 0] = np.clip(expanded[:, 0], 0, img_w - 1)
    expanded[:, 1] = np.clip(expanded[:, 1], 0, img_h - 1)
    return expanded.astype("float32")


def quad_score(contour_area: float, img_area: float, quad: np.ndarray) -> float:
    """Score a candidate quad. Higher is better; rejects tiny/wrong-aspect shapes."""
    area_ratio = contour_area / max(img_area, 1)
    if area_ratio < 0.07:
        return 0.0
    rect = cv2.minAreaRect(quad.astype(np.float32))
    rw, rh = rect[1]
    if min(rw, rh) < 1:
        return 0.0
    ratio = max(rw, rh) / min(rw, rh)
    if 1.4 <= ratio <= 2.9:
        aspect = 1.0
    elif 1.2 <= ratio <= 3.5:
        aspect = 0.5
    else:
        aspect = 0.15
    x, y, bw, bh = cv2.boundingRect(quad.astype(np.int32))
    fill = contour_area / max(float(bw * bh), 1.0)
    return area_ratio * aspect * (0.5 + 0.5 * fill)


def _collect_quad_candidates(mask: np.ndarray, img_area: float) -> list[tuple[float, np.ndarray]]:
    out: list[tuple[float, np.ndarray]] = []
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:15]
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < img_area * 0.05:
            continue
        for eps in (0.02, 0.035, 0.06):
            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, eps * peri, True)
            if len(approx) == 4 and cv2.isContourConvex(approx):
                quad = approx.reshape(4, 2).astype(np.float32)
                score = quad_score(area, img_area, quad)
                if score > 0:
                    out.append((score, quad))
                break
        # Rescue wavy/curved borders (approx not convex): use the min-area rect.
        rect = cv2.minAreaRect(cnt)
        box = cv2.boxPoints(rect).astype(np.float32)
        score_box = quad_score(area, img_area, box) * 0.85
        if score_box > 0:
            out.append((score_box, box))
    return out


def find_note_quad(image: np.ndarray) -> tuple[np.ndarray | None, float, str]:
    """Locate a banknote quad. Returns (quad or None, score, method tag)."""
    orig_h, orig_w = image.shape[:2]
    max_side = 1000
    scale = min(1.0, max_side / max(orig_h, orig_w))
    small = cv2.resize(image, (int(orig_w * scale), int(orig_h * scale))) if scale < 1.0 else image.copy()
    sh, sw = small.shape[:2]
    img_area = float(sh * sw)

    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(gray, 40, 120)
    k9 = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    mask_a = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, k9, iterations=2)
    mask_a = cv2.dilate(mask_a, k9, iterations=1)

    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    sat = cv2.medianBlur(hsv[:, :, 1], 5)
    _, mask_b = cv2.threshold(sat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if (mask_b > 0).mean() > 0.5:
        mask_b = cv2.bitwise_not(mask_b)
    k15 = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    mask_b = cv2.morphologyEx(mask_b, cv2.MORPH_CLOSE, k15, iterations=2)
    k5 = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    mask_b = cv2.morphologyEx(mask_b, cv2.MORPH_OPEN, k5, iterations=1)

    candidates = _collect_quad_candidates(mask_a, img_area)
    candidates += _collect_quad_candidates(mask_b, img_area)
    if not candidates:
        return None, 0.0, "none"
    candidates.sort(key=lambda t: t[0], reverse=True)
    best_score, best_quad = candidates[0]
    return order_points((best_quad / scale).astype(np.float32)), float(best_score), "quad"


def warp_quad(image: np.ndarray, quad: np.ndarray) -> np.ndarray:
    tl, tr, br, bl = quad
    max_w = int(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl)))
    max_h = int(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr)))
    max_w, max_h = max(max_w, 10), max(max_h, 10)
    dst = np.array([[0, 0], [max_w - 1, 0], [max_w - 1, max_h - 1], [0, max_h - 1]], dtype="float32")
    matrix = cv2.getPerspectiveTransform(quad.astype("float32"), dst)
    return cv2.warpPerspective(image, matrix, (max_w, max_h))


def rectification_quad_scale(image: np.ndarray, rect: RectificationResult) -> tuple[np.ndarray | None, float]:
    """Return (quad in rectified-crop coordinates, scale) for overlays.

    ``scale`` is rectified_width / source_width, so a source-point ``p`` maps to
    ``(p - crop_origin) * scale`` inside the rectified image.
    """
    if rect.quad is None:
        return None, 1.0
    tl, tr, br, bl = rect.quad
    max_w = max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))
    max_h = max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))
    dst = np.array([[0, 0], [max_w - 1, 0], [max_w - 1, max_h - 1], [0, max_h - 1]], dtype="float32")
    matrix = cv2.getPerspectiveTransform(rect.quad.astype("float32"), dst)
    return matrix, float(max_w / max(rect.image.shape[1], 1))


def _outside_looks_like_background(image: np.ndarray, quad: np.ndarray, min_edge: float = 0.012, max_sat: float = 22.0) -> bool:
    """Return True when the area outside ``quad`` is plain background.

    Tightly cropped banknote photos fill the whole frame.  Running quad
    detection on them can lock onto an inner design panel or print region,
    which crops away the serial corners.  When the region outside the candidate
    quad still contains banknote texture (edges and colour), the input is
    already a cropped note and the full frame should be kept instead.
    """
    h, w = image.shape[:2]
    scale = min(1.0, 1000.0 / max(h, w))
    small = cv2.resize(image, (max(1, int(round(w * scale))), max(1, int(round(h * scale))))) if scale < 1.0 else image
    sh, sw = small.shape[:2]
    q = (quad * scale).astype(np.float32)
    mask = np.zeros((sh, sw), np.uint8)
    cv2.fillConvexPoly(mask, np.round(q).astype(np.int32), 255)
    k = max(3, int(round(min(sh, sw) * 0.02)) | 1)
    outside = cv2.dilate(mask, np.ones((k, k), np.uint8)) == 0
    if int(outside.sum()) < 0.01 * sh * sw:
        return True
    gray = cv2.Canny(cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0), 60, 140) > 0
    edge_density = float(gray[outside].mean())
    sat_mean = float(cv2.cvtColor(small, cv2.COLOR_BGR2HSV)[:, :, 1][outside].mean())
    return edge_density < min_edge and sat_mean < max_sat


def segment_and_rectify(image: np.ndarray, padding: float = 0.015) -> RectificationResult:
    """Trim letterbox bars, find the banknote and perspective-rectify it."""
    if image is None or image.size == 0:
        raise ValueError("Image is empty or unreadable.")
    src_h, src_w = image.shape[:2]
    source_size = (int(src_w), int(src_h))

    gray_full = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    top, bottom = trim_black_bars(gray_full)
    work = image[top:bottom, :] if bottom - top < src_h else image
    h, w = work.shape[:2]

    quad, score, _ = find_note_quad(work)
    if quad is not None:
        q = expand_quad(quad, w, h, pad=padding)
        if not _outside_looks_like_background(work, q):
            # The image is already a tight crop of the note: an inner quad
            # would cut off the serial corners, so keep the full frame.
            quad = None
    if quad is not None:
        q = expand_quad(quad, w, h, pad=padding)
        warped = warp_quad(work, q)
        top_len = float(np.linalg.norm(q[1] - q[0]))
        left_len = float(np.linalg.norm(q[3] - q[0]))
        # A note photographed sideways arrives with the long edge vertical.
        if left_len > top_len * 1.15:
            warped = cv2.rotate(warped, cv2.ROTATE_90_CLOCKWISE)
        return RectificationResult(image=warped, method="quad", quad=q, quad_score=score, source_size=source_size)

    margin = 0.0
    crop = work[int(h * margin) : int(h * (1 - margin)), int(w * margin) : int(w * (1 - margin))]
    return RectificationResult(image=crop.copy(), method="full-frame", quad=None, quad_score=0.0, source_size=source_size)


@dataclass
class StripView:
    """One orientation hypothesis for the serial band of a rectified note."""

    name: str          # bottom_upright | bottom_rotated | top_upright | top_rotated
    edge: str          # bottom | top
    rotated: bool
    strip: np.ndarray  # STRIP_WIDTH x STRIP_HEIGHT BGR image


def resize_band_to_strip(band: np.ndarray) -> np.ndarray:
    """Resize a serial band to the fixed detector input size."""
    return cv2.resize(band, (STRIP_WIDTH, STRIP_HEIGHT), interpolation=cv2.INTER_AREA if band.shape[1] > STRIP_WIDTH else cv2.INTER_LINEAR)


def build_strip_view(rectified: np.ndarray, edge: str, rotated: bool, band_fraction: float = BAND_FRACTION) -> StripView:
    h, w = rectified.shape[:2]
    bh = max(8, int(round(h * band_fraction)))
    if edge == "bottom":
        band = rectified[h - bh : h, :]
    elif edge == "top":
        band = rectified[0:bh, :]
    else:
        raise ValueError(f"Unknown edge {edge!r}")
    strip = resize_band_to_strip(band)
    if rotated:
        strip = cv2.rotate(strip, cv2.ROTATE_180)
    return StripView(name=f"{edge}_{'rotated' if rotated else 'upright'}", edge=edge, rotated=rotated, strip=strip)


def note_band_views(rectified: np.ndarray, band_fraction: float = BAND_FRACTION) -> list[StripView]:
    """Return the four serial band hypotheses for a rectified landscape note.

    * bottom upright  - old-series notes whose serials read upright
    * bottom rotated  - new-series notes whose serials are printed upside-down
    * top upright     - upside-down new-series upload
    * top rotated     - upside-down old-series upload
    """
    views: list[StripView] = []
    for edge in ("bottom", "top"):
        for rotated in (False, True):
            views.append(build_strip_view(rectified, edge, rotated, band_fraction))
    return views


def strip_to_note_boxes(boxes: list[tuple[float, float, float, float]], view: StripView, rectified: np.ndarray, band_fraction: float = BAND_FRACTION) -> list[tuple[float, float, float, float]]:
    """Map boxes from a 1280x224 strip view back to rectified-note pixel coordinates."""
    h, w = rectified.shape[:2]
    bh = max(8, int(round(h * band_fraction)))
    y_offset = h - bh if view.edge == "bottom" else 0
    out: list[tuple[float, float, float, float]] = []
    for x1, y1, x2, y2 in boxes:
        if view.rotated:
            x1, y1, x2, y2 = STRIP_WIDTH - x2, STRIP_HEIGHT - y2, STRIP_WIDTH - x1, STRIP_HEIGHT - y1
        nx1 = x1 / STRIP_WIDTH * w
        nx2 = x2 / STRIP_WIDTH * w
        ny1 = y_offset + y1 / STRIP_HEIGHT * bh
        ny2 = y_offset + y2 / STRIP_HEIGHT * bh
        out.append((nx1, ny1, nx2, ny2))
    return out
