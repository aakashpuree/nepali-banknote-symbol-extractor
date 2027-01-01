"""Extract 64x64 glyph crops from a YOLO-format digit strip dataset.

Useful for rebuilding ``digit_glyphs_synth.npz`` from an existing synthetic
strip dataset without regenerating all strip images.  Each strip contributes up
to ``--per-strip`` randomly selected labelled glyphs.

Usage:
    python scripts/extract_digit_glyphs.py --dataset data/generated/digit_strips_synth \
        --splits train --per-strip 3 --out data/generated/digit_glyphs_synth.npz
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GLYPH_SIZE = 64


def crop_glyph(img: np.ndarray, x1: float, y1: float, x2: float, y2: float, rng: random.Random) -> np.ndarray | None:
    h, w = img.shape[:2]
    bw, bh = x2 - x1, y2 - y1
    if bw < 4 or bh < 5:
        return None
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    side = max(bw, bh) * (1.0 + rng.uniform(0.22, 0.42))
    side = max(side, 16.0)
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


def parse_label(path: Path, w: int, h: int) -> list[tuple[int, float, float, float, float]]:
    boxes = []
    if not path.is_file():
        return boxes
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        cls = int(parts[0])
        cx, cy, bw, bh = (float(v) for v in parts[1:])
        x1 = (cx - bw / 2) * w
        y1 = (cy - bh / 2) * h
        x2 = (cx + bw / 2) * w
        y2 = (cy + bh / 2) * h
        boxes.append((cls, x1, y1, x2, y2))
    return boxes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "data/generated/digit_strips_synth")
    parser.add_argument("--splits", nargs="+", default=["train"])
    parser.add_argument("--per-strip", type=int, default=3)
    parser.add_argument("--seed", type=int, default=99)
    parser.add_argument("--out", type=Path, default=ROOT / "data/generated/digit_glyphs_synth.npz")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    images: list[np.ndarray] = []
    labels: list[int] = []
    n_strips = 0
    for split in args.splits:
        img_dir = args.dataset / "images" / split
        lbl_dir = args.dataset / "labels" / split
        for img_path in sorted(img_dir.glob("*.jpg")):
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            boxes = parse_label(lbl_dir / (img_path.stem + ".txt"), img.shape[1], img.shape[0])
            if not boxes:
                continue
            n_strips += 1
            rng.shuffle(boxes)
            kept = 0
            for cls, x1, y1, x2, y2 in boxes:
                if kept >= args.per_strip:
                    break
                patch = crop_glyph(img, x1, y1, x2, y2, rng)
                if patch is None:
                    continue
                images.append(patch)
                labels.append(cls)
                kept += 1
    if not images:
        raise SystemExit("No glyphs extracted - check dataset paths.")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, images=np.stack(images).astype(np.uint8), labels=np.array(labels, dtype=np.uint8))
    counts = np.bincount(np.array(labels), minlength=10).tolist()
    print(f"strips={n_strips} glyphs={len(images)} per_class={counts} -> {args.out}")


if __name__ == "__main__":
    main()
