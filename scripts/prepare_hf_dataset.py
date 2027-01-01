"""Rectify HuggingFace Nepali-currency images and compute SIFT-based pseudo-labels.

For each of the 8000 images in ``data/external/hf_nepali_currency`` this script:
1. locates and rectifies the banknote with the classical quad detector,
2. caches a rectified crop (longest side 640 px) under ``data/generated/hf_rect``,
3. matches SIFT descriptors of the crop against known front/back references
   (real crops from ``data/cropped_raw`` and official specimen images from NRB).

Output: ``data/generated/hf_prep.jsonl`` with one record per image.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HF_IMAGES = ROOT / "data" / "external" / "hf_nepali_currency" / "images"
HF_MANIFEST = ROOT / "data" / "external" / "hf_nepali_currency" / "manifest.json"
OUT_DIR = ROOT / "data" / "generated" / "hf_rect"
OUT_JSONL = ROOT / "data" / "generated" / "hf_prep.jsonl"

_spec = importlib.util.spec_from_file_location("cbn", ROOT / "scripts" / "crop_banknotes.py")
cbn = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cbn)

_sift = cv2.SIFT_create(nfeatures=600)
_bf = cv2.BFMatcher(cv2.NORM_L2)

# Filled in worker initializer.
_REFS: list[tuple[str, list, np.ndarray | None]] = []

NRB_FILES = {
    "front_1000_official": "2020_11_1000_note_front_img-1.png",
    "back_1000_official": "2020_11_1000_note_back_img-1.png",
    "front_500_official": "2026_07_500_note_front_img.png",
    "back_500_official": "2026_07_500_note_back_img.png",
    "front_100_official": "2026_04_100_front_462026.png",
    "back_100_official": "2026_04_100_back_462026.png",
    "front_1000_new_official": "2026_09_OBVERSE.png",
    "back_1000_new_official": "2026_09_REVERSE.png",
}


def feature_image(img: np.ndarray, max_side: int = 640) -> tuple[list, np.ndarray | None]:
    h, w = img.shape[:2]
    scale = max_side / max(h, w)
    if scale < 1.0:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    kp, des = _sift.detectAndCompute(gray, None)
    return kp, des


def build_reference_specs() -> list[tuple[str, str]]:
    specs: list[tuple[str, str]] = []
    by_denom: dict[str, list[Path]] = {}
    for path in sorted((ROOT / "data" / "cropped_raw").glob("*.jpg")):
        by_denom.setdefault(path.stem.split("_")[0], []).append(path)
    for denom in ("10", "100", "1000"):
        paths = by_denom.get(denom, [])
        # two references per denomination to cover series / lighting variation
        for i, path in enumerate(paths[:2]):
            specs.append((f"front_{denom}_real{i}", str(path)))
    for name, fname in NRB_FILES.items():
        path = ROOT / "data" / "external" / "nrb_official" / fname
        if path.is_file():
            specs.append((name, str(path)))
    return specs


def init_worker(ref_specs: list[tuple[str, str]]) -> None:
    global _REFS
    _REFS = []
    for name, path in ref_specs:
        img = cv2.imread(path)
        if img is None:
            continue
        _REFS.append((name, *feature_image(img, max_side=720)))


def match_score(f1: tuple[list, np.ndarray | None], f2: tuple[list, np.ndarray | None]) -> int:
    kp1, d1 = f1
    kp2, d2 = f2
    if d1 is None or d2 is None or len(kp1) < 8 or len(kp2) < 8:
        return 0
    matches = _bf.knnMatch(d1, d2, k=2)
    good = [m for m, n in matches if m.distance < 0.75 * n.distance]
    if len(good) < 4:
        return len(good)
    src = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    _, mask = cv2.findHomography(src, dst, cv2.RANSAC, 6.0)
    return int(mask.sum()) if mask is not None else 0


def rectify_note(img: np.ndarray) -> tuple[np.ndarray, str]:
    quad, info = cbn.find_note_quad(img)
    if quad is not None:
        q = cbn.expand_quad(quad, img.shape[1], img.shape[0], 0.01)
        crop = cbn.warp_quad(img, q)
        top_len = float(np.linalg.norm(q[1] - q[0]))
        left_len = float(np.linalg.norm(q[3] - q[0]))
        if left_len > top_len * 1.15:
            crop = cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE)
        return crop, info
    return img, info + "|nocrop"


def process(item: dict) -> dict:
    filename = item["filename"]
    src = HF_IMAGES / filename
    rec: dict = {
        "filename": filename,
        "denom_hint": item["denom"],
        "md5": item["md5"],
        "width": item["width"],
        "height": item["height"],
    }
    img = cv2.imread(str(src))
    if img is None:
        rec["error"] = "unreadable"
        return rec
    crop, info = rectify_note(img)
    rec["quad"] = info
    rec["crop_w"], rec["crop_h"] = int(crop.shape[1]), int(crop.shape[0])
    # cache resized rectified crop for training
    h, w = crop.shape[:2]
    scale = 640 / max(h, w)
    if scale < 1.0:
        saved = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    else:
        saved = crop
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUT_DIR / (Path(filename).stem + ".jpg")), saved, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

    feat = feature_image(crop, max_side=640)
    scores: dict[str, int] = {}
    for name, kp, des in _REFS:
        scores[name] = match_score(feat, (kp, des))
    best_front = max(((v, k) for k, v in scores.items() if k.startswith("front_")), default=(0, ""))
    best_back = max(((v, k) for k, v in scores.items() if k.startswith("back_")), default=(0, ""))
    rec["best_front"] = {"name": best_front[1], "inliers": best_front[0]}
    rec["best_back"] = {"name": best_back[1], "inliers": best_back[0]}
    rec["n_kp"] = len(feat[0])
    return rec


def main() -> None:
    manifest = json.loads(HF_MANIFEST.read_text(encoding="utf-8"))
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else len(manifest)
    items = manifest[:limit]
    ref_specs = build_reference_specs()
    print(f"items={len(items)} refs={len(ref_specs)}", flush=True)
    OUT_JSONL.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=8, initializer=init_worker, initargs=(ref_specs,)) as pool, OUT_JSONL.open(
        "w", encoding="utf-8"
    ) as fh:
        for i, rec in enumerate(pool.map(process, items, chunksize=8), start=1):
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if i % 500 == 0:
                fh.flush()
                print(f"{i}/{len(items)} elapsed={time.time() - t0:.0f}s", flush=True)
    print(f"done in {time.time() - t0:.1f}s -> {OUT_JSONL}", flush=True)


if __name__ == "__main__":
    main()
