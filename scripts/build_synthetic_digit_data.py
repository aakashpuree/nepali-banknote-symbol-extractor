"""Generate synthetic Nepali serial-number strips with Devanagari digit labels.

Nepali banknotes print their serial numbers at the bottom-left and bottom-right
corners, rotated 180 degrees relative to the note.  When the bottom band of an
upright note is rotated 180 degrees, the serials read upright near the top of
the band with a small two-digit prefix to the right of each six-digit serial.

This script renders realistic *serial strips* (1280 x 224 px) that imitate that
view: real guilloche textures taken from the training notes, realistic ink,
prefix digits, denomination numerals / date / text distractors, blur, noise,
horizontal condensation, low-resolution capture simulation, compression and
small rotations.  It writes a YOLO detection dataset whose classes 0..9
correspond to the digits ०..९ and, optionally, a dataset of per-glyph crops
for training a digit classifier.

Usage:
    python scripts/build_synthetic_digit_data.py --num-train 2800 --num-val 300 \
        --workers 8 --out data/generated/digit_strips_synth \
        --glyph-out data/generated/digit_glyphs_synth.npz
"""

from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
DEV_DIGITS = [chr(0x0966 + i) for i in range(10)]  # ० .. ९
STRIP_W = 1280
STRIP_H = 224
GLYPH_SIZE = 64

FONT_SPECS: list[tuple[str, float]] = [
    ("models/fonts/NotoSerifDevanagari-Regular.ttf", 3.0),
    ("models/fonts/NotoSansDevanagari-Regular.ttf", 3.0),
    ("models/fonts/NotoSansDevanagari-Bold.ttf", 1.2),
    ("models/fonts/Mukta-Regular.ttf", 2.0),
    ("models/fonts/Mukta-Bold.ttf", 2.0),
    ("models/fonts/Hind-Regular.ttf", 1.5),
    ("models/fonts/MartelSans-Regular.ttf", 1.0),
    ("models/fonts/Palanquin-Regular.ttf", 1.0),
    ("models/fonts/Khula-Regular.ttf", 1.0),
    ("models/fonts/Baloo2-Regular.ttf", 0.7),
    ("models/fonts/YatraOne-Regular.ttf", 0.4),
    ("models/fonts/RozhaOne-Regular.ttf", 0.4),
    ("models/fonts/Kalam-Regular.ttf", 0.3),
    ("C:/Windows/Fonts/Nirmala.ttc", 2.5),
    ("C:/Windows/Fonts/mangal.ttf", 1.0),
    ("C:/Windows/Fonts/aparajita.ttf", 0.7),
]
LATIN_FONT = "C:/Windows/Fonts/arial.ttf"
LATIN_BOLD = "C:/Windows/Fonts/arialbd.ttf"

DEV_WORDS = [
    "नेपाल राष्ट्र बैंक", "रुपैयाँ", "गभर्नर", "नेपाल सरकार", "लुम्बिनी",
    "रुपैयाँ एक सय", "रुपैयाँ एक हजार", "रुपैयाँ पाँच सय", "रुपैयाँ पचास",
    "रुपैयाँ बीस", "रुपैयाँ दश", "रुपैयाँ पाँच", "वि.सं. २०८०", "वि.सं. २०८२",
    "क.वि. २०७९", "मुद्रा व्यवस्थापन", "सचिव", "अर्थ मन्त्रालय",
]
LATIN_WORDS = [
    "NEPAL RASTRA BANK", "RESERVE BANK OF NEPAL", "GOVERNOR", "RUPEES",
    "ONE THOUSAND", "ONE HUNDRED", "FIVE HUNDRED", "FIFTY", "TWENTY", "TEN",
    "LUMBINI", "THE BIRTH PLACE OF LORD BUDDHA", "NEPAL", "NRB",
]
DENOMS = ["5", "10", "20", "50", "100", "500", "1000"]


@dataclass
class FontEntry:
    path: str
    weight: float
    index: int = 0


def load_fonts() -> list[FontEntry]:
    entries: list[FontEntry] = []
    for rel, weight in FONT_SPECS:
        path = ROOT / rel if not Path(rel).is_absolute() else Path(rel)
        if path.is_file():
            entries.append(FontEntry(str(path), weight))
    if not entries:
        raise RuntimeError("No Devanagari fonts found")
    return entries


def weighted_choice(rng: random.Random, items, weights=None):
    if weights is None:
        weights = [getattr(item, "weight", 1.0) for item in items]
    total = sum(weights)
    point = rng.random() * total
    acc = 0.0
    for item, w in zip(items, weights):
        acc += w
        if point <= acc:
            return item
    return items[-1]


def font_at(entry: FontEntry, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(entry.path, size=size, index=entry.index)


def digit_height(entry: FontEntry, size: int) -> float:
    f = font_at(entry, size)
    hs = []
    for ch in DEV_DIGITS:
        l, t, r, b = f.getbbox(ch, anchor="ls")
        hs.append(b - t)
    return float(np.median(hs))


# ---------------------------------------------------------------------------
# Background assets
# ---------------------------------------------------------------------------

def load_train_notes() -> tuple[list[Path], list[Path]]:
    split_file = ROOT / "data" / "splits" / "real_split.json"
    all_crops = sorted((ROOT / "data" / "cropped_raw").glob("*.jpg"))
    if split_file.is_file():
        split = json.loads(split_file.read_text(encoding="utf-8"))
        test_names = set(split.get("test", []))
        train = [p for p in all_crops if p.name not in test_names]
        test = [p for p in all_crops if p.name in test_names]
        return train, test
    return all_crops, []


class Assets:
    def __init__(self, train_notes: list[Path]):
        self.fonts = load_fonts()
        self.notes = []
        for path in train_notes:
            img = cv2.imread(str(path))
            if img is None:
                continue
            self.notes.append({"name": path.name, "img": img, "h": img.shape[0], "w": img.shape[1]})
        if not self.notes:
            raise RuntimeError("No training notes found")

    def sample_note(self, rng: random.Random) -> dict:
        return self.notes[rng.randrange(len(self.notes))]

    def background(self, rng: random.Random) -> np.ndarray:
        """Builds a 1280x224 BGR strip background from real note textures."""
        style = rng.random()
        canvas = np.zeros((STRIP_H, STRIP_W, 3), dtype=np.float32)
        if style < 0.82:
            note = self.sample_note(rng)
            img, h, w = note["img"], note["h"], note["w"]
            # pick a texture band from the note that does not contain the serials
            choice = rng.random()
            if choice < 0.45:
                y0, y1 = 0.44, 0.74  # middle band: guilloche + some text
            elif choice < 0.72:
                y0, y1 = 0.02, 0.32  # top header band (upside down relative to strip)
            elif choice < 0.88:
                y0, y1 = 0.30, 0.62
            else:
                y0, y1 = 0.60, 0.80
            x0 = rng.uniform(0.0, 0.10)
            x1 = rng.uniform(0.90, 1.0)
            crop = img[int(y0 * h) : int(y1 * h), int(x0 * w) : int(x1 * w)]
            crop = cv2.resize(crop, (STRIP_W, STRIP_H), interpolation=cv2.INTER_LINEAR)
            if rng.random() < 0.30:
                crop = cv2.rotate(crop, cv2.ROTATE_180)
            canvas = crop.astype(np.float32)
            # optionally paste a real center fragment (signature / date window / watermark)
            if rng.random() < 0.65:
                note = self.sample_note(rng)
                img, h, w = note["img"], note["h"], note["w"]
                fy0 = rng.uniform(0.78, 0.84)
                fy1 = 0.985
                fx0 = rng.uniform(0.30, 0.38)
                fx1 = fx0 + rng.uniform(0.26, 0.38)
                frag = img[int(fy0 * h) : int(fy1 * h), int(fx0 * w) : int(fx1 * w)]
                frag = cv2.rotate(frag, cv2.ROTATE_180)
                cw = int(max(16, min(STRIP_W, rng.uniform(0.28, 0.5) * STRIP_W)))
                ch = int(max(16, min(STRIP_H, rng.uniform(0.72, 1.0) * STRIP_H)))
                frag = cv2.resize(frag, (cw, ch), interpolation=cv2.INTER_LINEAR)
                cx = int(rng.uniform(0.30, 0.70) * STRIP_W)
                x0 = max(0, min(STRIP_W - cw, cx - cw // 2))
                y0 = max(0, min(STRIP_H - ch, int(rng.uniform(0.0, 0.25) * STRIP_H)))
                feath = cv2.GaussianBlur(
                    np.ones((ch, cw), np.float32), (0, 0), sigmaX=rng.uniform(4, 14), sigmaY=rng.uniform(3, 8)
                )
                feath = np.clip(feath * 1.4, 0, 1)[..., None]
                canvas[y0 : y0 + ch, x0 : x0 + cw] = (
                    canvas[y0 : y0 + ch, x0 : x0 + cw] * (1 - feath) + frag.astype(np.float32) * feath
                )
        else:
            # procedural paper / guilloche texture
            base1 = np.array([rng.uniform(120, 235) for _ in range(3)], dtype=np.float32)
            base2 = np.array([rng.uniform(90, 220) for _ in range(3)], dtype=np.float32)
            yy, xx = np.mgrid[0:STRIP_H, 0:STRIP_W].astype(np.float32)
            t = (xx / STRIP_W) * rng.uniform(-1, 1) + (yy / STRIP_H) * rng.uniform(-1, 1)
            t = (t - t.min()) / (t.max() - t.min() + 1e-6)
            canvas = base1[None, None, :] * (1 - t[..., None]) + base2[None, None, :] * t[..., None]
            r = np.random.default_rng(rng.randint(0, 2**31))
            for _ in range(r.integers(3, 9)):
                freq = r.uniform(0.01, 0.08)
                phase = r.uniform(0, 6.28)
                amp = r.uniform(2, 14)
                wave = amp * np.sin(xx * freq + phase + 1.5 * np.sin(yy * 0.03 + phase))
                color = r.uniform(-1, 1, 3).astype(np.float32)
                mask = (np.abs(wave) < 0.9).astype(np.float32)[..., None]
                canvas += mask * color * r.uniform(8, 30)
            canvas += r.normal(0, r.uniform(1.5, 5), (STRIP_H, STRIP_W, 3)).astype(np.float32)
        # global texture degradation
        if rng.random() < 0.6:
            canvas = canvas * rng.uniform(0.88, 1.10) + rng.uniform(-12, 12)
        if rng.random() < 0.35:
            canvas = cv2.GaussianBlur(canvas, (0, 0), rng.uniform(0.4, 1.3))
        return np.clip(canvas, 0, 255)


# ---------------------------------------------------------------------------
# Text / glyph rendering
# ---------------------------------------------------------------------------

def glyph_alpha(ch: str, font, pad: int = 4) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Returns alpha mask (float 0..1) of a single character and its tight bbox
    relative to the baseline-left origin."""
    left, top, right, bottom = font.getbbox(ch, anchor="ls")
    w = max(1, int(right - left) + 1)
    h = max(1, int(bottom - top) + 1)
    img = Image.new("L", (w + 2 * pad, h + 2 * pad), 0)
    ImageDraw.Draw(img).text((pad - left, pad - top), ch, font=font, fill=255, anchor="ls")
    alpha = np.asarray(img, dtype=np.float32) / 255.0
    box = (left, top, right, bottom)
    return alpha, box


class Layer:
    """Sparse ink layer accumulated in a strip canvas."""

    def __init__(self, h: int, w: int):
        self.h, self.w = h, w
        self.alpha = np.zeros((h, w), dtype=np.float32)
        self.color = np.zeros((h, w, 3), dtype=np.float32)

    def stamp(self, alpha: np.ndarray, box: tuple[int, int, int, int], rgb_bgr, opacity: float) -> None:
        x0, y0, x1, y1 = box
        px0, py0 = max(0, x0), max(0, y0)
        px1, py1 = min(self.w, x1), min(self.h, y1)
        if px1 <= px0 or py1 <= py0:
            return
        sub = alpha[py0 - y0 : py1 - y0, px0 - x0 : px1 - x0] * opacity
        cur = self.alpha[py0:py1, px0:px1]
        # keep larger alpha where overlapping
        new = np.maximum(cur, sub)
        self.alpha[py0:py1, px0:px1] = new
        self.color[py0:py1, px0:px1] = np.asarray(rgb_bgr, dtype=np.float32)


def draw_char(
    layer: Layer,
    ch: str,
    font,
    x_left: float,
    baseline_y: float,
    rgb_bgr,
    opacity: float,
    squeeze: float = 1.0,
) -> tuple[float, float, float, float] | None:
    """Draws a character with baseline-left at (x_left, baseline_y).

    ``squeeze`` (< 1) horizontally condenses the glyph, imitating low-resolution
    note scans where the thin band is stretched more vertically than
    horizontally.  Returns the tight glyph box in canvas pixels, or None when
    fully clipped.
    """
    alpha, (left, top, right, bottom) = glyph_alpha(ch, font)
    pad = 4
    if abs(squeeze - 1.0) > 1e-3:
        new_w = max(2, int(round(alpha.shape[1] * squeeze)))
        alpha = cv2.resize(alpha, (new_w, alpha.shape[0]), interpolation=cv2.INTER_AREA)
    x0 = int(round(x_left + left * squeeze - pad * squeeze))
    y0 = int(round(baseline_y + top - pad))
    box = (x0, y0, x0 + alpha.shape[1], y0 + alpha.shape[0])
    layer.stamp(alpha, box, rgb_bgr, opacity)
    gx1, gy1, gx2, gy2 = x_left + left * squeeze, baseline_y + top, x_left + right * squeeze, baseline_y + bottom
    if gx2 - gx1 < 2 or gy2 - gy1 < 2 or gx2 <= 0 or gy2 <= 0 or gx1 >= layer.w or gy1 >= layer.h:
        return None
    return (max(0.0, gx1), max(0.0, gy1), min(float(layer.w), gx2), min(float(layer.h), gy2))


def draw_text(
    layer: Layer,
    text: str,
    font,
    x_left: float,
    baseline_y: float,
    rgb_bgr,
    opacity: float,
    char_gap: float = 0.0,
) -> list[tuple[float, float, float, float]]:
    boxes = []
    cursor = x_left
    for ch in text:
        if ch != " ":
            box = draw_char(layer, ch, font, cursor, baseline_y, rgb_bgr, opacity)
            if box is not None:
                boxes.append(box)
        cursor += font.getlength(ch) + char_gap
    return boxes


# ---------------------------------------------------------------------------
# Strip synthesis
# ---------------------------------------------------------------------------

def sample_ink(rng: random.Random, ink_palette: list[tuple[int, int, int]]) -> tuple[int, int, int]:
    base = rng.choice(
        ink_palette
        + [
            (38, 32, 108),   # maroon (BGR)
            (28, 28, 92),
            (48, 40, 72),
            (30, 42, 48),    # near-black
            (60, 46, 34),    # dark blue
            (36, 78, 46),    # dark green
        ]
    )
    return tuple(int(np.clip(c + rng.randint(-14, 16), 8, 130)) for c in base)


def sample_ink_palette(notes: list[dict]) -> list[tuple[int, int, int]]:
    palette = []
    for note in notes[:20]:
        img = note["img"]
        h = img.shape[0]
        band = img[int(0.76 * h) :, :]
        gray = cv2.cvtColor(band, cv2.COLOR_BGR2GRAY)
        dark = band[gray < np.percentile(gray, 2.0)]
        if len(dark) > 10:
            palette.append(tuple(int(v) for v in np.median(dark, axis=0)))
    if not palette:
        palette = [(38, 32, 108)]
    return palette


def draw_serial_group(
    layer: Layer,
    rng: random.Random,
    fonts: list[FontEntry],
    serial: str,
    x_left: float,
    baseline_y: float,
    digit_h: float,
    ink: tuple[int, int, int],
    opacity: float,
    draw_prefix: bool = True,
    prefix_side: str = "right",
    squeeze: float = 1.0,
) -> list[tuple[int, float, float, float, float]]:
    entry = weighted_choice(rng, fonts)
    base_h = max(digit_height(entry, 100), 1.0)
    size = max(9, int(round(100 * digit_h / base_h)))
    font = font_at(entry, size)
    gap = font.getlength("०") * squeeze * rng.uniform(0.0, 0.07)
    prefix_size = max(6, int(round(size * rng.uniform(0.52, 0.68))))
    prefix_font = font_at(entry, prefix_size)
    prefix_ink = sample_ink(rng, [ink])

    boxes: list[tuple[int, float, float, float, float]] = []
    cursor = x_left
    for ch in serial:
        box = draw_char(layer, ch, font, cursor, baseline_y, ink, opacity, squeeze=squeeze)
        adv = font.getlength(ch) * squeeze + gap
        if box is not None:
            boxes.append((DEV_DIGITS.index(ch), box[0], box[1], box[2], box[3]))
        cursor += adv
    if draw_prefix:
        prefix = "".join(rng.choice(DEV_DIGITS) for _ in range(rng.choice([2, 2, 2, 3])))
        prefix_gap = digit_h * rng.uniform(0.08, 0.22)
        prefix_offset = digit_h * rng.uniform(0.05, 0.24)
        if prefix_side == "right":
            px = cursor + prefix_gap
        else:
            px = x_left - prefix_gap - sum(prefix_font.getlength(c) for c in prefix) * squeeze
        for ch in prefix:
            draw_char(
                layer,
                ch,
                prefix_font,
                px,
                baseline_y - prefix_offset,
                prefix_ink,
                opacity * rng.uniform(0.65, 0.92),
                squeeze=squeeze,
            )
            px += prefix_font.getlength(ch) * squeeze + prefix_size * rng.uniform(0.0, 0.06)
    return boxes


def add_distractors(
    layer: Layer,
    rng: random.Random,
    assets: Assets,
    digit_h: float,
    serial_boxes: list[tuple[int, float, float, float, float]],
    serial_baseline: float,
) -> None:
    def overlaps_serial(x0, y0, x1, y1) -> bool:
        for _, bx1, by1, bx2, by2 in serial_boxes:
            if x0 < bx2 + 6 and x1 > bx1 - 6 and y0 < by2 + 4 and y1 > by1 - 4:
                return True
        return False

    fonts = assets.fonts
    n = rng.randint(1, 4)
    for _ in range(n):
        kind = rng.random()
        try:
            if kind < 0.22:
                # denomination numeral (ASCII or Devanagari), larger or slightly smaller
                text = rng.choice(DENOMS)
                if rng.random() < 0.45:
                    text = "".join(DEV_DIGITS[int(c)] for c in text)
                ratio = rng.choice([rng.uniform(0.95, 1.25), rng.uniform(0.55, 0.8), rng.uniform(1.4, 2.0)])
                size = max(8, int(digit_h * ratio))
                use_dev = any(0x900 <= ord(c) <= 0x97F for c in text)
                font = font_at(
                    weighted_choice(rng, fonts) if use_dev else FontEntry(LATIN_BOLD, 1.0),
                    size,
                )
                color = sample_ink(rng, [(70, 70, 60)])
                op = rng.uniform(0.22, 0.55)
            elif kind < 0.40:
                # date / short Devanagari digit groups
                y = rng.randint(2005, 2085)
                m = rng.randint(1, 12)
                d = rng.randint(1, 32)
                style = rng.random()
                if style < 0.4:
                    text = f"{''.join(DEV_DIGITS[int(c)] for c in str(y))}/{''.join(DEV_DIGITS[int(c)] for c in f'{m:02d}')}/{''.join(DEV_DIGITS[int(c)] for c in f'{d:02d}')}"
                elif style < 0.7:
                    text = "".join(DEV_DIGITS[int(c)] for c in str(rng.randint(10, 9999)))
                else:
                    text = f"{''.join(DEV_DIGITS[int(c)] for c in str(y))}"
                ratio = rng.uniform(0.30, 0.55)
                size = max(7, int(digit_h * ratio))
                font = font_at(weighted_choice(rng, fonts), size)
                color = sample_ink(rng, [(60, 55, 40)])
                op = rng.uniform(0.55, 0.9)
            elif kind < 0.78:
                text = rng.choice(DEV_WORDS)
                ratio = rng.uniform(0.34, 0.62)
                size = max(8, int(digit_h * ratio))
                font = font_at(weighted_choice(rng, fonts), size)
                color = sample_ink(rng, [(70, 65, 40)])
                op = rng.uniform(0.5, 0.9)
            else:
                text = rng.choice(LATIN_WORDS)
                ratio = rng.uniform(0.32, 0.66)
                size = max(8, int(digit_h * ratio))
                font = ImageFont.truetype(rng.choice([LATIN_FONT, LATIN_BOLD]), size=size)
                color = sample_ink(rng, [(70, 70, 70)])
                op = rng.uniform(0.45, 0.88)
        except Exception:
            continue
        try:
            tw = float(font.getlength(text))
            bbox = font.getbbox(text, anchor="ls")
            th = float(bbox[3] - bbox[1])
        except Exception:
            continue
        if tw < 6 or th < 5 or tw > STRIP_W * 0.92:
            continue
        # place away from serial lines; digit-like distractors must not sit on the same baseline / size
        placed = False
        for _attempt in range(6):
            x = rng.uniform(0.01, 0.99) * STRIP_W - tw / 2
            yb = rng.uniform(0.30, 0.95) * STRIP_H
            if abs(yb - serial_baseline) < digit_h * 0.75 and rng.random() < 0.85:
                continue
            if overlaps_serial(x - 4, yb + bbox[1] - 4, x + tw + 4, yb + bbox[3] + 4):
                continue
            draw_text(layer, text, font, x, yb, color, op)
            placed = True
            break
        if placed:
            continue


def add_fibrils_and_stains(img: np.ndarray, rng: random.Random) -> np.ndarray:
    """Subtle security-thread / stain effects and print misregistration."""
    out = img
    if rng.random() < 0.25:
        # faint wavy security line
        overlay = np.zeros_like(out, dtype=np.float32)
        xs = np.arange(STRIP_W)
        for _ in range(rng.randint(1, 3)):
            y0 = rng.uniform(0.05, 0.95) * STRIP_H
            amp = rng.uniform(1, 7)
            freq = rng.uniform(0.009, 0.035)
            phase = rng.uniform(0, 6.28)
            ys = (y0 + amp * np.sin(xs * freq + phase)).astype(np.int32)
            ok = (ys >= 1) & (ys < STRIP_H - 1)
            color = np.array([rng.uniform(0, 255) for _ in range(3)], dtype=np.float32)
            overlay[ys[ok], xs[ok]] = color
            overlay[ys[ok] + 1, xs[ok]] = color
        overlay = cv2.GaussianBlur(overlay, (0, 0), 0.7)
        alpha = (overlay.sum(axis=2, keepdims=True) > 0).astype(np.float32) * rng.uniform(0.12, 0.35)
        out = out * (1 - alpha) + overlay * alpha
    return out


def build_strip(
    assets: Assets,
    rng: random.Random,
    ink_palette: list[tuple[int, int, int]],
) -> tuple[np.ndarray, list[tuple[int, float, float, float, float]], list[tuple[int, int, int, int, int]]]:
    bg = assets.background(rng)
    layer = Layer(STRIP_H, STRIP_W)
    all_boxes: list[tuple[int, float, float, float, float]] = []
    glyph_samples: list[tuple[int, int, int, int, int]] = []

    # Real serials measured on the bundled notes are 30-62 px tall in the
    # 1280x224 strip (~0.14-0.28 of strip height); most synthetic samples use
    # that range, with a tail of larger ones for high-resolution captures.
    u = rng.random()
    if u < 0.52:
        digit_h = STRIP_H * rng.uniform(0.15, 0.25)
    elif u < 0.86:
        digit_h = STRIP_H * rng.uniform(0.24, 0.34)
    else:
        digit_h = STRIP_H * rng.uniform(0.33, 0.43)
    ink = sample_ink(rng, ink_palette)
    # letterpress ink is often thin/low-contrast on worn notes
    opacity = rng.uniform(0.55, 0.97) if rng.random() > 0.12 else rng.uniform(0.40, 0.62)
    baseline_y = STRIP_H * rng.uniform(0.40, 0.70)
    serial = "".join(rng.choice(DEV_DIGITS) for _ in range(6))
    # horizontal condensation (real strips are stretched more vertically)
    squeeze = rng.uniform(0.68, 1.0)

    # typical width of a 6-digit group + prefix; used to clamp placement
    font_guess = weighted_choice(rng, assets.fonts)
    h100 = max(digit_height(font_guess, 100), 1.0)
    size_guess = 100 * digit_h / h100
    group_w = (6 * size_guess * 0.68 + size_guess * 0.5) * squeeze
    n_groups = rng.choices([2, 1, 0], weights=[0.86, 0.07, 0.07])[0]
    sides = ["left", "right"][:]
    rng.shuffle(sides)
    placements: list[float] = []
    if n_groups >= 1:
        if "left" in sides[:n_groups]:
            placements.append(rng.uniform(0.015, 0.13) * STRIP_W)
        if "right" in sides[:n_groups]:
            placements.append(min(STRIP_W - group_w - rng.uniform(0.015, 0.09) * STRIP_W, STRIP_W * rng.uniform(0.62, 0.86)))
    for x_left in placements:
        x_left = max(4.0, min(STRIP_W - group_w - 4, x_left))
        boxes = draw_serial_group(
            layer,
            rng,
            assets.fonts,
            serial,
            x_left,
            baseline_y + rng.uniform(-0.025, 0.025) * STRIP_H,
            digit_h,
            ink,
            opacity,
            draw_prefix=rng.random() < 0.88,
            prefix_side="right",
            squeeze=squeeze,
        )
        all_boxes.extend(boxes)
        for cls, x1, y1, x2, y2 in boxes:
            glyph_samples.append((cls, int(x1), int(y1), int(x2), int(y2), 0))

    add_distractors(layer, rng, assets, digit_h, all_boxes, baseline_y)

    # composite ink onto background (softened edges, optional thinning of
    # strokes to imitate letterpress ink spread on the real notes)
    alpha_src = layer.alpha
    if rng.random() < 0.6:
        thin = rng.uniform(0.08, 0.30)
        alpha_src = np.clip((alpha_src - thin) / (1.0 - thin), 0, 1)
    blur_a = rng.uniform(0.25, 0.85)
    alpha_map = cv2.GaussianBlur(alpha_src, (0, 0), blur_a)
    alpha_map = np.clip(alpha_map * rng.uniform(0.85, 1.05), 0, 1)[..., None]
    color_map = cv2.GaussianBlur(layer.color, (0, 0), blur_a + 0.35)
    out = bg * (1.0 - alpha_map) + color_map * alpha_map
    out = add_fibrils_and_stains(out, rng)

    # mild rotation jitter + occasional scale/crop jitter
    angle = rng.gauss(0.0, 0.9)
    if abs(angle) > 0.1:
        M = cv2.getRotationMatrix2D((STRIP_W / 2, STRIP_H / 2), angle, 1.0)
        out = cv2.warpAffine(out, M, (STRIP_W, STRIP_H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        new_boxes = []
        for cls, x1, y1, x2, y2 in all_boxes:
            pts = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)
            pts = pts @ M[:, :2].T + M[:, 2]
            nx1, ny1 = np.clip(pts[:, 0].min(), 0, STRIP_W - 1), np.clip(pts[:, 1].min(), 0, STRIP_H - 1)
            nx2, ny2 = np.clip(pts[:, 0].max(), 0, STRIP_W - 1), np.clip(pts[:, 1].max(), 0, STRIP_H - 1)
            if nx2 - nx1 > 4 and ny2 - ny1 > 6:
                new_boxes.append((cls, float(nx1), float(ny1), float(nx2), float(ny2)))
        all_boxes = new_boxes
        # glyph samples are extracted before rotation from the unrotated layer; recompute after degradation below
        glyph_samples = []

    # photometric degradation
    if rng.random() < 0.6:
        out = out * rng.uniform(0.82, 1.14) + rng.uniform(-14, 14)
    if rng.random() < 0.4:
        hsv = cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[..., 1] = np.clip(hsv[..., 1] * rng.uniform(0.75, 1.2), 0, 255)
        out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)
    out = np.clip(out, 0, 255).astype(np.uint8)
    # low-resolution capture simulation: downscale then upscale again so
    # strokes get soft/haloed like gallery photos of older notes
    if rng.random() < 0.6:
        f = rng.uniform(0.42, 0.78)
        small = cv2.resize(
            out,
            (max(32, int(round(STRIP_W * f))), max(16, int(round(STRIP_H * f)))),
            interpolation=cv2.INTER_AREA,
        )
        interp = cv2.INTER_LINEAR if rng.random() < 0.6 else cv2.INTER_CUBIC
        out = cv2.resize(small, (STRIP_W, STRIP_H), interpolation=interp)
    if rng.random() < 0.55:
        out = cv2.GaussianBlur(out, (0, 0), rng.uniform(0.3, 1.2))
    if rng.random() < 0.55:
        noise = np.random.default_rng(rng.randint(0, 2**31)).normal(0, rng.uniform(1.5, 6.0), out.shape)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if rng.random() < 0.8:
        ok, enc = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), rng.randint(55, 93)])
        if ok:
            out = cv2.imdecode(enc, cv2.IMREAD_COLOR)

    # glyph crops from the final image
    for cls, x1, y1, x2, y2 in all_boxes:
        if x2 - x1 < 6 or y2 - y1 < 8:
            continue
        glyph_samples.append((cls, int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2)), 0))
    return out, all_boxes, glyph_samples


def crop_glyph(img: np.ndarray, box: tuple[int, float, float, float, float], rng: random.Random | None = None) -> np.ndarray | None:
    """Crops a square glyph patch with context margin and resizes to GLYPH_SIZE."""
    cls, x1, y1, x2, y2 = box
    h, w = img.shape[:2]
    bw, bh = x2 - x1, y2 - y1
    if bw < 4 or bh < 5:
        return None
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    side = max(bw, bh) * (1.0 + (rng.uniform(0.22, 0.42) if rng is not None else 0.30))
    side = max(side, 16)
    sx1 = int(round(cx - side / 2))
    sy1 = int(round(cy - side / 2))
    sx2 = sx1 + int(round(side))
    sy2 = sy1 + int(round(side))
    patch = np.zeros((sy2 - sy1, sx2 - sx1, 3), dtype=np.uint8)
    ix1, iy1 = max(0, sx1), max(0, sy1)
    ix2, iy2 = min(w, sx2), min(h, sy2)
    if ix2 <= ix1 or iy2 <= iy1:
        return None
    patch[iy1 - sy1 : iy2 - sy1, ix1 - sx1 : ix2 - sx1] = img[iy1:iy2, ix1:ix2]
    return cv2.resize(patch, (GLYPH_SIZE, GLYPH_SIZE), interpolation=cv2.INTER_AREA)


def write_yolo_label(path: Path, boxes, w: int, h: int) -> None:
    lines = []
    for cls, x1, y1, x2, y2 in boxes:
        cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
        bw, bh = (x2 - x1) / w, (y2 - y1) / h
        lines.append(f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def preview(img: np.ndarray, boxes, out_path: Path) -> None:
    vis = img.copy()
    for cls, x1, y1, x2, y2 in boxes:
        cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 1)
        cv2.putText(vis, str(cls), (int(x1), max(12, int(y1) - 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)
    cv2.imwrite(str(out_path), vis)


_WORKER: dict = {}


def _init_worker() -> None:
    train_notes, _ = load_train_notes()
    assets = Assets(train_notes)
    _WORKER["assets"] = assets
    _WORKER["ink"] = sample_ink_palette(assets.notes)


def _generate_one(task: tuple) -> tuple[str, int, list[np.ndarray], list[int]]:
    split, i, seed, out_dir, want_glyphs, preview_count = task
    out = Path(out_dir)
    rng = random.Random(seed)
    img, boxes, samples = build_strip(_WORKER["assets"], rng, _WORKER["ink"])
    name = f"{split}_{i:05d}"
    cv2.imwrite(str(out / "images" / split / f"{name}.jpg"), img, [int(cv2.IMWRITE_JPEG_QUALITY), 94])
    write_yolo_label(out / "labels" / split / f"{name}.txt", boxes, img.shape[1], img.shape[0])
    patches: list[np.ndarray] = []
    labels: list[int] = []
    if want_glyphs:
        rng.shuffle(samples)
        for cls, x1, y1, x2, y2, _ in samples:
            if len(patches) >= 3:
                break
            patch = crop_glyph(img, (cls, x1, y1, x2, y2), rng)
            if patch is None:
                continue
            patches.append(patch)
            labels.append(cls)
    if preview_count > 0 and i < preview_count:
        pdir = out / "preview"
        pdir.mkdir(parents=True, exist_ok=True)
        preview(img, boxes, pdir / f"{name}.jpg")
    return split, i, patches, labels


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-train", type=int, default=1600)
    parser.add_argument("--num-val", type=int, default=200)
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "generated" / "digit_strips_synth")
    parser.add_argument("--glyph-out", type=Path, default=ROOT / "data" / "generated" / "digit_glyphs_synth.npz")
    parser.add_argument("--seed", type=int, default=20261230)
    parser.add_argument("--preview", type=int, default=6)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    from concurrent.futures import ProcessPoolExecutor

    rng = random.Random(args.seed)
    train_notes, test_notes = load_train_notes()
    assets = Assets(train_notes)
    ink_palette = sample_ink_palette(assets.notes)
    print(f"fonts={len(assets.fonts)} train_notes={len(train_notes)} test_notes={len(test_notes)} inks={ink_palette[:3]}", flush=True)

    tasks: list[tuple] = []
    for split, count in (("train", args.num_train), ("val", args.num_val)):
        (args.out / "images" / split).mkdir(parents=True, exist_ok=True)
        (args.out / "labels" / split).mkdir(parents=True, exist_ok=True)
        for i in range(count):
            want_glyphs = split == "train"
            preview_count = args.preview if split == "train" else 0
            tasks.append((split, i, rng.randint(0, 2**31), str(args.out), want_glyphs, preview_count))

    glyph_imgs: list[np.ndarray] = []
    glyph_labels: list[int] = []
    total = len(tasks)
    done = 0
    workers = max(1, min(args.workers, total))
    if workers == 1:
        _init_worker()
        results = map(_generate_one, tasks)
        pool = None
    else:
        pool = ProcessPoolExecutor(max_workers=workers, initializer=_init_worker)
        results = pool.map(_generate_one, tasks, chunksize=8)
    try:
        for split, i, patches, labels in results:
            glyph_imgs.extend(patches)
            glyph_labels.extend(labels)
            done += 1
            if done % 200 == 0 or done == total:
                print(f"generated {done}/{total} strips", flush=True)
    finally:
        if pool is not None:
            pool.shutdown(wait=True)

    (args.out / "data.yaml").write_text(
        "\n".join(
            [
                f"path: {args.out.resolve().as_posix()}",
                "train: images/train",
                "val: images/val",
                "names:",
            ]
            + [f"  {i}: '{DEV_DIGITS[i]}'" for i in range(10)]
        )
        + "\n",
        encoding="utf-8",
    )
    if glyph_imgs:
        args.glyph_out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            args.glyph_out,
            images=np.stack(glyph_imgs).astype(np.uint8),
            labels=np.array(glyph_labels, dtype=np.uint8),
        )
        print(f"Wrote {len(glyph_imgs)} glyph crops -> {args.glyph_out}", flush=True)
    print(f"Wrote dataset to {args.out}", flush=True)


if __name__ == "__main__":
    main()
