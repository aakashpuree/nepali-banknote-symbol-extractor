"""Evaluate the offline Nepali banknote pipeline on held-out / external sets.

Modes (combine several with ``--modes``):
  notes     data/cropped_raw held-out test notes (serial ground truth from filename)
  notes-all all 55 cropped_raw notes (diagnostic; 42 were used for training)
  nrb       official NRB specimen images (front/back ground truth)
  foreign   Wikimedia foreign-banknote / misc hard negatives (must be rejected)
  hf        held-out HuggingFace rectified fronts/backs (noisy SIFT labels)
  imagenette Imagenette validation photos (must be rejected)
  raw       data/raw/images full camera/gallery photos (no serial ground truth)

Usage:
    python scripts/evaluate_pipeline.py --modes notes nrb foreign imagenette --device cuda
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nepali_banknote_scanner.geometry import segment_and_rectify  # noqa: E402
from nepali_banknote_scanner.models import resolve_device  # noqa: E402
from nepali_banknote_scanner.pipeline import BanknoteScanner  # noqa: E402

DEV_DIGITS = [chr(0x0966 + i) for i in range(10)]
NRB_SPECIMEN_FILES = [
    ("2020_11_1000_note_front_img-1.png", "front"),
    ("2020_11_1000_note_back_img-1.png", "back"),
    ("2026_07_500_note_front_img.png", "front"),
    ("2026_07_500_note_back_img.png", "back"),
    ("2026_04_100_front_462026.png", "front"),
    ("2026_04_100_back_462026.png", "back"),
    ("2026_09_OBVERSE.png", "front"),
    ("2026_09_REVERSE.png", "back"),
]


def parse_serial(stem: str) -> str | None:
    parts = stem.split("_")
    if len(parts) >= 2 and len(parts[-1]) == 6 and parts[-1].isdigit():
        return parts[-1]
    return None


def hf_split_key(md5: str) -> float:
    h = hashlib.md5(("note-split-v1:" + md5).encode()).hexdigest()
    return int(h[:8], 16) / 0xFFFFFFFF


def hf_label(rec: dict, min_inliers: int = 18, margin: int = 10) -> int | None:
    f = rec["best_front"]["inliers"]
    b = rec["best_back"]["inliers"]
    if f >= min_inliers and f > b + margin:
        return 0
    if b >= min_inliers and b > f + margin:
        return 1
    return None


def classify_image(scanner: BanknoteScanner, image: np.ndarray) -> dict[str, Any]:
    rect = segment_and_rectify(image)
    work = rect.image
    if work.shape[0] > work.shape[1] * 1.08:
        work = cv2.rotate(work, cv2.ROTATE_90_CLOCKWISE)
    pred = scanner.note_classifier.predict(work)
    probs = pred["probabilities"]
    nepali_prob = float(probs.get("nepali_front", 0.0) + probs.get("nepali_back", 0.0))
    accepted = pred["label"] in ("nepali_front", "nepali_back") and float(pred["confidence"]) >= scanner.accept_threshold
    return {
        "label": pred["label"],
        "confidence": float(pred["confidence"]),
        "probabilities": probs,
        "nepali_prob": nepali_prob,
        "accepted": bool(accepted),
        "method": rect.method,
    }


def eval_notes(scanner: BanknoteScanner, files: list[str], raw_dir: Path, save_annotated_dir: Path | None = None, limit: int | None = None) -> dict[str, Any]:
    results = []
    for fname in files[: limit or len(files)]:
        path = raw_dir / fname
        gt = parse_serial(Path(fname).stem)
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            continue
        t0 = time.perf_counter()
        res = scanner.scan(image, filename=fname, include_annotated=save_annotated_dir is not None)
        elapsed = time.perf_counter() - t0
        serial = res["serial"]
        row = {
            "file": fname,
            "gt_serial": gt,
            "accepted": res["is_nepali_banknote"],
            "label": res["classification"]["label"],
            "label_conf": res["classification"]["confidence"],
            "side": res["side"],
            "action": res["action"],
            "serial": serial.get("english"),
            "serial_dev": serial.get("devanagari"),
            "serial_conf": serial.get("confidence"),
            "corners": serial.get("corners"),
            "view": serial.get("view"),
            "status": serial.get("status"),
            "correct": bool(serial.get("valid") and gt is not None and serial.get("english") == gt),
            "elapsed_s": round(elapsed, 3),
            "method": res["detection"]["method"],
            "candidates": serial.get("candidates", []),
        }
        if res.get("annotated_image"):
            import base64

            save_annotated_dir.mkdir(parents=True, exist_ok=True)
            raw = base64.b64decode(res["annotated_image"].split(",", 1)[1])
            (save_annotated_dir / f"{Path(fname).stem}_annotated.jpg").write_bytes(raw)
        results.append(row)
        print(f"  {fname:20s} acc={row['accepted']} label={row['label']} serial={row['serial']} gt={gt} correct={row['correct']} conf={row['serial_conf']} corners={row['corners']} view={row['view']}", flush=True)
    n = len(results)
    correct = sum(1 for r in results if r["correct"])
    valid = sum(1 for r in results if r["serial"] is not None)
    wrong_guess = sum(1 for r in results if r["serial"] is not None and not r["correct"])
    accepted = sum(1 for r in results if r["accepted"])
    both = sum(1 for r in results if r["correct"] and r["corners"] == "both")
    return {
        "n": n,
        "accepted": accepted,
        "serial_correct": correct,
        "serial_accuracy": round(correct / max(n, 1), 4),
        "serial_precision": round(correct / max(valid, 1), 4),
        "wrong_serials": wrong_guess,
        "both_corners_correct": both,
        "mean_elapsed_s": round(float(np.mean([r["elapsed_s"] for r in results])) if results else 0.0, 3),
        "results": results,
    }


def eval_reject(scanner: BanknoteScanner, paths: list[Path], label: str, limit: int | None = None) -> dict[str, Any]:
    rows = []
    false_accepts = []
    for path in paths[: limit or len(paths)]:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            continue
        c = classify_image(scanner, image)
        rows.append({"file": path.name, **c})
        if c["accepted"]:
            false_accepts.append({"file": path.name, **c})
    n = len(rows)
    return {
        "n": n,
        "false_accepts": len(false_accepts),
        "false_accept_rate": round(len(false_accepts) / max(n, 1), 4),
        "label_counts": {k: sum(1 for r in rows if r["label"] == k) for k in ("nepali_front", "nepali_back", "other_banknote", "not_note")},
        "false_accept_details": false_accepts[:25],
    }


def eval_nrb(scanner: BanknoteScanner, nrb_dir: Path) -> dict[str, Any]:
    rows = []
    for fname, expected_side in NRB_SPECIMEN_FILES:
        path = nrb_dir / fname
        if not path.is_file():
            continue
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        c = classify_image(scanner, image)
        expected_label = "nepali_front" if expected_side == "front" else "nepali_back"
        correct = c["label"] == expected_label and c["accepted"]
        raw_pred = scanner.note_classifier.predict(image)
        rows.append({"file": fname, "expected": expected_label, **c, "correct": bool(correct), "raw_label": raw_pred["label"], "raw_conf": raw_pred["confidence"]})
        print(f"  {fname:38s} rect={c['label']}:{c['confidence']:.2f} raw={raw_pred['label']}:{raw_pred['confidence']:.2f} expected={expected_label} ok={correct}", flush=True)
    return {
        "n": len(rows),
        "correct": sum(1 for r in rows if r["correct"]),
        "accuracy": round(sum(1 for r in rows if r["correct"]) / max(len(rows), 1), 4),
        "results": rows,
    }


def eval_hf(scanner: BanknoteScanner, limit_per_class: int = 60) -> dict[str, Any]:
    prep = [json.loads(line) for line in (ROOT / "data/generated/hf_prep.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    seen: set[str] = set()
    val_by_class: dict[int, list[Path]] = {0: [], 1: []}
    for rec in prep:
        if "error" in rec:
            continue
        label = hf_label(rec)
        if label is None or rec["md5"] in seen:
            continue
        seen.add(rec["md5"])
        if hf_split_key(rec["md5"]) >= 0.12:
            continue
        path = ROOT / "data/generated/hf_rect" / (Path(rec["filename"]).stem + ".jpg")
        if path.is_file():
            val_by_class[label].append(path)
    rng = random.Random(123)
    rows = []
    for label, side in ((0, "nepali_front"), (1, "nepali_back")):
        paths = sorted(val_by_class[label])
        rng.shuffle(paths)
        for path in paths[:limit_per_class]:
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                continue
            c = classify_image(scanner, image)
            rows.append({"file": path.name, "expected": side, "label": c["label"], "confidence": c["confidence"], "probabilities": c["probabilities"], "accepted": c["accepted"], "correct": c["label"] == side and c["accepted"], "method": c["method"]})
    per_class = {}
    for side in ("nepali_front", "nepali_back"):
        sub = [r for r in rows if r["expected"] == side]
        per_class[side] = {"n": len(sub), "recall": round(sum(1 for r in sub if r["correct"]) / max(len(sub), 1), 4)}
    return {"n": len(rows), "accuracy": round(sum(1 for r in rows if r["correct"]) / max(len(rows), 1), 4), "per_class": per_class, "errors": [r for r in rows if not r["correct"]][:25]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modes", nargs="+", default=["notes"], choices=["notes", "notes-all", "nrb", "foreign", "hf", "imagenette", "raw"])
    parser.add_argument("--device", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--hf-limit", type=int, default=60)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--annotated-dir", type=Path, default=None)
    args = parser.parse_args()

    scanner = BanknoteScanner(device=args.device)
    out: dict[str, Any] = {"device": resolve_device(args.device), "modes": {}}
    for mode in args.modes:
        print(f"== {mode} ==", flush=True)
        if mode in ("notes", "notes-all"):
            split = json.loads((ROOT / "data/splits/real_split.json").read_text(encoding="utf-8"))
            if mode == "notes":
                files = list(split["test"])
            else:
                files = sorted(p.name for p in (ROOT / "data/cropped_raw").glob("*.jpg"))
            res = eval_notes(scanner, files, ROOT / "data/cropped_raw", save_annotated_dir=args.annotated_dir, limit=args.limit)
            out["modes"][mode] = res
            print(f"  -> serial_accuracy={res['serial_accuracy']:.3f} precision={res['serial_precision']:.3f} wrong={res['wrong_serials']} accepted={res['accepted']}/{res['n']} mean={res['mean_elapsed_s']}s", flush=True)
        elif mode == "nrb":
            res = eval_nrb(scanner, ROOT / "data/external/nrb_official")
            out["modes"][mode] = res
            print(f"  -> accuracy={res['accuracy']:.3f} ({res['correct']}/{res['n']})", flush=True)
        elif mode == "foreign":
            manifest = json.loads((ROOT / "data/external/web/manifest.json").read_text(encoding="utf-8"))
            paths = [ROOT / "data/external/web" / e["file"] for e in manifest.get("foreign", [])]
            res = eval_reject(scanner, paths, "foreign", limit=args.limit)
            out["modes"][mode] = res
            print(f"  -> rejected={res['n'] - res['false_accepts']}/{res['n']} false_accept_rate={res['false_accept_rate']:.3f} labels={res['label_counts']}", flush=True)
        elif mode == "imagenette":
            val_root = ROOT / "data/external/imagenette/imagenette2-320/val"
            paths = sorted(p for p in val_root.rglob("*.JPEG"))
            rng = random.Random(5)
            rng.shuffle(paths)
            res = eval_reject(scanner, paths, "imagenette", limit=args.limit or 150)
            out["modes"][mode] = res
            print(f"  -> rejected={res['n'] - res['false_accepts']}/{res['n']} false_accept_rate={res['false_accept_rate']:.3f} labels={res['label_counts']}", flush=True)
        elif mode == "hf":
            res = eval_hf(scanner, limit_per_class=args.hf_limit)
            out["modes"][mode] = res
            print(f"  -> accuracy={res['accuracy']:.3f} per_class={res['per_class']}", flush=True)
        elif mode == "raw":
            files = sorted((ROOT / "data/raw/images").glob("*.jpg"))
            rows = []
            for path in files[: args.limit or len(files)]:
                image = cv2.imread(str(path), cv2.IMREAD_COLOR)
                if image is None:
                    continue
                res = scanner.scan(image, filename=path.name)
                rows.append({"file": path.name, "accepted": res["is_nepali_banknote"], "label": res["classification"]["label"], "side": res["side"], "action": res["action"], "serial": res["serial"].get("english"), "message": res["message"]})
                print(f"  {path.name[:50]:50s} label={res['classification']['label']:14s} conf={res['classification']['confidence']:.2f} action={res['action']:11s} serial={res['serial'].get('english')}", flush=True)
            out["modes"][mode] = {"n": len(rows), "rows": rows}
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"saved {args.out}")


if __name__ == "__main__":
    main()
