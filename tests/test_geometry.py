import cv2
import numpy as np

from nepali_banknote_scanner.geometry import (
    STRIP_HEIGHT,
    STRIP_WIDTH,
    _outside_looks_like_background,
    build_strip_view,
    find_note_quad,
    note_band_views,
    order_points,
    segment_and_rectify,
    strip_to_note_boxes,
    trim_black_bars,
    warp_quad,
)


def _synthetic_note(w: int = 900, h: int = 440, bg=(40, 40, 40)) -> np.ndarray:
    """Draw a saturated landscape quad on a dark background."""
    canvas = np.full((h, w, 3), bg, dtype=np.uint8)
    note = np.full((260, 560, 3), (70, 150, 190), dtype=np.uint8)
    cv2.rectangle(note, (4, 4), (555, 255), (30, 90, 140), 6)
    cv2.circle(note, (280, 130), 70, (20, 70, 120), 4)
    canvas[80:340, 170:730] = note
    return canvas


def test_trim_black_bars_removes_letterbox_rows() -> None:
    gray = np.zeros((400, 300), dtype=np.uint8)
    gray[30:380, :] = 120
    top, bottom = trim_black_bars(gray)
    assert top == 30
    assert bottom == 380
    # Light images without bars are untouched
    assert trim_black_bars(np.full((100, 100), 120, np.uint8)) == (0, 100)


def test_order_points_returns_tl_tr_br_bl() -> None:
    pts = np.array([[100, 100], [10, 10], [10, 100], [100, 10]], dtype="float32")
    ordered = order_points(pts)
    assert ordered.tolist() == [[10.0, 10.0], [100.0, 10.0], [100.0, 100.0], [10.0, 100.0]]


def test_find_note_quad_and_rectify_landscape_note() -> None:
    image = _synthetic_note()
    quad, score, method = find_note_quad(image)
    assert quad is not None
    assert score > 0
    assert method == "quad"
    rect = segment_and_rectify(image)
    assert rect.method == "quad"
    h, w = rect.image.shape[:2]
    assert w > h * 1.5
    assert abs(w - (560 + 2 * 0.015 * 560)) < 40
    assert abs(h - (260 + 2 * 0.015 * 260)) < 30


def test_segment_rotates_sideways_note_to_landscape() -> None:
    image = cv2.rotate(_synthetic_note(), cv2.ROTATE_90_CLOCKWISE)
    rect = segment_and_rectify(image)
    assert rect.method == "quad"
    h, w = rect.image.shape[:2]
    assert w > h


def test_fallback_full_frame_for_blank_image() -> None:
    blank = np.full((120, 200, 3), 128, dtype=np.uint8)
    rect = segment_and_rectify(blank)
    assert rect.method == "full-frame"
    assert rect.quad is None
    assert rect.image.shape == blank.shape


def test_warp_quad_gives_requested_output_shape() -> None:
    quad = np.array([[20, 10], [420, 10], [420, 210], [20, 210]], dtype="float32")
    img = np.zeros((240, 460, 3), dtype=np.uint8)
    warped = warp_quad(img, quad)
    assert warped.shape[1] in (400, 401)
    assert warped.shape[0] in (200, 201)


def test_four_band_views_are_rotations_of_bottom_and_top_bands() -> None:
    # Create a note whose bottom band is dark and top band is bright
    note = np.full((300, 600, 3), 128, dtype=np.uint8)
    note[-70:, :] = 40
    note[:70, :] = 220
    views = note_band_views(note)
    names = [v.name for v in views]
    assert names == ["bottom_upright", "bottom_rotated", "top_upright", "top_rotated"]
    by_name = {v.name: v for v in views}
    for v in views:
        assert v.strip.shape == (STRIP_HEIGHT, STRIP_WIDTH, 3)

    bottom_upright = by_name["bottom_upright"].strip
    bottom_rotated = by_name["bottom_rotated"].strip
    assert np.array_equal(cv2.rotate(bottom_upright, cv2.ROTATE_180), bottom_rotated)
    # Bottom band is dark, top band is bright
    assert bottom_upright.mean() < 80
    assert by_name["top_upright"].strip.mean() > 180


def test_outside_background_check_rejects_inner_quad_on_tight_crop() -> None:
    # Texture everywhere means the note fills the frame: an inner quad must
    # not be treated as the note boundary.
    img = np.full((300, 620, 3), (120, 160, 190), dtype=np.uint8)
    for x in range(0, 620, 20):
        cv2.line(img, (x, 0), (x, 299), (70, 110, 150), 2)
    for y in range(0, 300, 20):
        cv2.line(img, (0, y), (619, y), (170, 120, 90), 2)
    inner = np.array([[80, 50], [540, 50], [540, 250], [80, 250]], dtype="float32")
    assert _outside_looks_like_background(img, inner) is False

    # A note on a plain background is a genuine quad.
    canvas = np.full((440, 900, 3), (40, 40, 40), dtype=np.uint8)
    note_quad = np.array([[170, 80], [730, 80], [730, 340], [170, 340]], dtype="float32")
    canvas[80:340, 170:730] = (70, 150, 190)
    assert _outside_looks_like_background(canvas, note_quad) is True


def test_strip_to_note_boxes_round_trip_bottom_rotated() -> None:
    note = np.zeros((300, 600, 3), dtype=np.uint8)
    view = build_strip_view(note, "bottom", rotated=True)
    # A box at strip top-left, when rotated back and scaled, maps to note bottom-right
    mapped = strip_to_note_boxes([(0, 0, 128, 112)], view, note)[0]
    bh = round(300 * 0.27)
    y_offset = 300 - bh
    x1, y1, x2, y2 = mapped
    assert abs(x1 - (600 - 128 / 1280 * 600)) < 1e-3
    assert abs(x2 - 600) < 1e-3
    assert abs(y1 - (y_offset + 112 / 224 * bh)) < 1e-3
    assert abs(y2 - 300) < 1e-3
