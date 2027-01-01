"""Mine verified real serial strips from ``data/cropped_raw`` with a trained detector.

Each ``cropped_raw`` filename encodes its ground-truth serial number, e.g.
``1000_070802.jpg`` -> ``070802``.  For every note we build the four serial
strip views (bottom/top x upright/rotated), run the current YOLO digit
detector, and keep only six-digit groups whose geometry is serial-like *and*
whose detected classes agree with the known ground truth (allowing a small
number of detector mistakes, since the saved labels always use the verified
ground truth).

Split policy (no leakage into the held-out test notes):
  * ``data/splits/real_split.json`` ``train`` notes (42) are split again into
    fine-tuning ``train`` (36) and ``val`` (6) strips.
  * The 13 ``test`` notes are written to a separate hold-out directory that is
    never used for detector training or checkpoint selection.

Outputs:
  * fine-tuning YOLO dataset at ``--out`` (images/train, images/val);
  * hold-out YOLO dataset at ``--holdout-out`` (images/test);
  * verified real glyph crops for the CNN (``--glyph-out`` from train notes,
    optional ``--glyph-val-out`` from val notes);
  * a JSONL manifest and sample annotated previews for inspection.

Usage:
    python scripts/build_real_digit_data.py --detector models/checkpoints/digit_detector.pt
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from extract_digit_glyphs import crop_glyph

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

DEV_DIGITS = [chr(0x0966 + i) for i in range(10)]
ASCII_DIGITS = "0123456789"
STRIP_W = 1280
STRIP_H = 224


def parse_serial(stem: str) -> str | None:
    parts = stem.split("_")
    if len(parts) < 2:
        return None
    candidate = parts[-1]
    if len(candidate) == 6 and candidate.isdigit():
        return candidate
    return None


def hamming(a: str, b: str) -> int:
    return sum(1 for x, y in zip(a, b) if x != y)


def window_geometry_ok(boxes: list[tuple[float, float, float, float]]) -> bool:
    xs1 = [b[0] for b in boxes]
    ys1 = [b[1] for b in boxes]
    xs2 = [b[2] for b in boxes]
    ys2 = [b[3] for b in boxes]
    hs = [y2 - y1 for y1, y2 in zip(ys1, ys2)]
    ws = [x2 - x1 for x1, x2 in zip(xs1, xs2)]
    mean_h = float(np.mean(hs))
    if mean_h < STRIP_H * 0.06 or mean_h > STRIP_H * 0.75:
        return False
    if min(hs) / max(hs) < 0.62:
        return False
    if float(np.std(hs) / mean_h) > 0.16:
        return False
    cys = [(y1 + y2) / 2 for y1, y2 in zip(ys1, ys2)]
    if max(cys) - min(cys) > 0.38 * mean_h:
        return False
    for i in range(5):
        gap = xs1[i + 1] - xs2[i]
        if gap < -0.40 * mean_h or gap > 0.70 * mean_h:
            return False
    if any(w <= 1 for w in ws):
        return False
    total_w = max(xs2) - min(xs1)
    ratio = total_w / mean_h
    return 2.0 <= ratio <= 8.0


def decode_classes(dets: list[dict[str, Any]]) -> str:
    return "".join(ASCII_DIGITS[d["cls"]] for d in dets)


def best_windows(dets: list[dict[str, Any]], gt_serial: str, max_hamming: int, min_conf: float) -> list[dict[str, Any]]:
    """Find non-overlapping six-box windows whose decoded digits agree with the GT serial."""
    ordered = sorted(dets, key=lambda d: d["box"][0])
    n = len(ordered)
    found: list[tuple[float, int, int]] = []
    for i in range(n - 5):
        window = ordered[i : i + 6]
        if min(d["conf"] for d in window) < min_conf:
            continue
        if any(window[k]["box"][0] >= window[k + 1]["box"][0] for k in range(5)):
            continue
        if any(
            window[k]["box"][2] > window[k + 1]["box"][0] + 0.35 * (window[k]["box"][3] - window[k]["box"][1])
            for k in range(5)
        ):
            continue
        if not window_geometry_ok([tuple(d["box"]) for d in window]):
            continue
        decoded = decode_classes(window)
        ham = hamming(decoded, gt_serial)
        if ham > max_hamming:
            continue
        mean_conf = float(np.mean([d["conf"] for d in window]))
        score = mean_conf - 0.15 * ham
        found.append((score, i, i + 6))
    found.sort(reverse=True)
    used: set[int] = set()
    chosen: list[dict[str, Any]] = []
    for score, i, j in found:
        if any(k in used for k in range(i, j)):
            continue
        used.update(range(i, j))
        window = ordered[i:j]
        center_x = float(np.mean([(d["box"][0] + d["box"][2]) / 2 for d in window]))
        chosen.append(
            {
                "score": score,
                "decoded": decode_classes(window),
                "hamming": hamming(decode_classes(window), gt_serial),
                "dets": window,
                "gt": gt_serial,
                "side": "left" if center_x < 0.5 * STRIP_W else "right",
            }
        )
    return chosen


def annotate_strip(strip: np.ndarray, windows: list[dict[str, Any]], title: str) -> np.ndarray:
    vis = strip.copy()
    for w in windows:
        color = (0, 200, 0) if w["side"] == "left" else (0, 140, 255)
        for k, d in enumerate(w["dets"]):
            x1, y1, x2, y2 = [int(round(v)) for v in d["box"]]
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
            cv2.putText(vis, str(k + 1), (x1, max(14, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
        d = w["dets"][0]
        label = f"{w['side']} GT={w['gt']} H={w['hamming']}"
        cv2.putText(vis, label, (int(d["box"][0]), int(d["box"][3]) + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
    cv2.putText(vis, title, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2, cv2.LINE_AA)
    return vis


def write_yaml(root: Path, train_subdir: str, val_subdir: str) -> None:
    lines = [
        f"path: {root.resolve().as_posix()}",
        f"train: {train_subdir}",
        f"val: {val_subdir}",
        "names:",
    ] + [f"  {i}: '{DEV_DIGITS[i]}'" for i in range(10)]
    (root / "data.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=Path, default=ROOT / "data/splits/real_split.json")
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data/cropped_raw")
    parser.add_argument("--detector", type=Path, default=ROOT / "models/checkpoints/digit_detector.pt")
    parser.add_argument("--out", type=Path, default=ROOT / "data/generated/digit_strips_real")
    parser.add_argument("--holdout-out", type=Path, default=ROOT / "data/generated/digit_strips_real_holdout")
    parser.add_argument("--glyph-out", type=Path, default=ROOT / "data/generated/digit_glyphs_real.npz")
    parser.add_argument("--glyph-val-out", type=Path, default=ROOT / "data/generated/digit_glyphs_real_val.npz")
    parser.add_argument("--val-frac", type=float, default=0.15)
    parser.add_argument("--conf", type=float, default=0.05)
    parser.add_argument("--max-hamming", type=int, default=2)
    parser.add_argument("--min-conf", type=float, default=0.10)
    parser.add_argument("--device", default="0")
    parser.add_argument("--preview-dir", type=Path, default=ROOT / "artifacts/real_labeled_strips")
    parser.add_argument("--preview-count", type=int, default=16)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    from ultralytics import YOLO

    from nepali_banknote_scanner.geometry import note_band_views

    model = YOLO(str(args.detector))
    split = json.loads(args.split.read_text(encoding="utf-8"))
    train_pool = list(split.get("train", []))
    test_files = list(split.get("test", split.get("val", [])))
    rng = random.Random(args.seed)
    shuffled = train_pool[:]
    rng.shuffle(shuffled)
    n_val = max(4, int(round(len(shuffled) * args.val_frac)))
    val_files = sorted(shuffled[:n_val])
    train_files = sorted(shuffled[n_val:])

    split_specs = [
        ("train", train_files, args.out, "train"),
        ("val", val_files, args.out, "val"),
    ]
    if args.holdout_out is not None and test_files:
        split_specs.append(("holdout", sorted(test_files), args.holdout_out, "test"))

    for _, _, root, subdir in split_specs:
        (root / "images" / subdir).mkdir(parents=True, exist_ok=True)
        (root / "labels" / subdir).mkdir(parents=True, exist_ok=True)
    args.preview_dir.mkdir(parents=True, exist_ok=True)

    glyph_images: dict[str, list[np.ndarray]] = {"train": [], "val": []}
    glyph_labels: dict[str, list[int]] = {"train": [], "val": []}
    manifest: list[dict[str, Any]] = []
    previews_left = args.preview_count
    stats: dict[str, Any] = {"notes": {"train": 0, "val": 0, "holdout": 0}, "notes_with_strips": {"train": 0, "val": 0, "holdout": 0}, "strips": {"train": 0, "val": 0, "holdout": 0}, "windows": {"left": 0, "right": 0}}
    split_label = {"train": "train", "val": "val", "holdout": "test"}

    for split_name, files, root, subdir in split_specs:
        for fname in files:
            path = args.raw_dir / fname
            stem = Path(fname).stem
            gt = parse_serial(stem)
            if gt is None:
                print(f"skip {fname}: no serial in filename")
                continue
            note = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if note is None:
                print(f"skip {fname}: unreadable")
                continue
            stats["notes"][split_name] += 1
            any_for_note = False
            for view in note_band_views(note):
                results = model.predict(view.strip, imgsz=1280, conf=args.conf, iou=0.5, device=args.device, verbose=False, max_det=80, save=False)
                if not results or results[0].boxes is None or len(results[0].boxes) == 0:
                    continue
                boxes = results[0].boxes
                xyxy = boxes.xyxy.detach().cpu().numpy()
                confs = boxes.conf.detach().cpu().numpy()
                clss = boxes.cls.detach().cpu().numpy().astype(int)
                dets = [
                    {"cls": int(k), "conf": float(c), "box": [float(x1), float(y1), float(x2), float(y2)]}
                    for (x1, y1, x2, y2), c, k in zip(xyxy, confs, clss)
                ]
                windows = best_windows(dets, gt, max_hamming=args.max_hamming, min_conf=args.min_conf)
                if not windows:
                    continue
                any_for_note = True
                stats["strips"][split_name] += 1
                lines: list[str] = []
                for w in windows:
                    stats["windows"][w["side"]] += 1
                    for ch, d in zip(gt, w["dets"]):
                        x1, y1, x2, y2 = d["box"]
                        cls = int(ch)
                        lines.append(
                            f"{cls} {((x1 + x2) / 2) / STRIP_W:.6f} {((y1 + y2) / 2) / STRIP_H:.6f} {(x2 - x1) / STRIP_W:.6f} {(y2 - y1) / STRIP_H:.6f}"
                        )
                        if split_name in glyph_images:
                            for _ in range(2):
                                patch = crop_glyph(view.strip, x1, y1, x2, y2, rng)
                                if patch is not None:
                                    glyph_images[split_name].append(patch)
                                    glyph_labels[split_name].append(cls)
                out_stem = f"{subdir}_{stem}_{view.name}"
                cv2.imwrite(str(root / "images" / subdir / f"{out_stem}.jpg"), view.strip, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                (root / "labels" / subdir / f"{out_stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
                manifest.append(
                    {
                        "split": split_label[split_name],
                        "note_split": split_name,
                        "note": fname,
                        "gt_serial": gt,
                        "view": view.name,
                        "strip": f"{subdir}/{out_stem}.jpg",
                        "windows": [
                            {"side": w["side"], "hamming": w["hamming"], "score": round(w["score"], 4), "decoded": w["decoded"]}
                            for w in windows
                        ],
                    }
                )
                if previews_left > 0:
                    vis = annotate_strip(view.strip, windows, f"{fname} :: {view.name}")
                    cv2.imwrite(str(args.preview_dir / f"{out_stem}.jpg"), vis, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
                    previews_left -= 1
            if any_for_note:
                stats["notes_with_strips"][split_name] += 1
            print(f"{split_name:7s} {fname}: {'OK' if any_for_note else 'no qualified window'}", flush=True)

    write_yaml(args.out, "images/train", "images/val")
    (args.out / "manifest.jsonl").write_text("\n".join(json.dumps(m, ensure_ascii=False) for m in manifest if m["note_split"] != "holdout") + ("\n" if any(m["note_split"] != "holdout" for m in manifest) else ""), encoding="utf-8")
    if args.holdout_out is not None and test_files:
        write_yaml(args.holdout_out, "images/test", "images/test")
        (args.holdout_out / "manifest.jsonl").write_text("\n".join(json.dumps(m, ensure_ascii=False) for m in manifest if m["note_split"] == "holdout") + ("\n" if any(m["note_split"] == "holdout" for m in manifest) else ""), encoding="utf-8")

    for split_name, out_path in (("train", args.glyph_out), ("val", args.glyph_val_out)):
        if glyph_images[split_name]:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                out_path,
                images=np.stack(glyph_images[split_name]).astype(np.uint8),
                labels=np.array(glyph_labels[split_name], dtype=np.uint8),
            )
            counts = np.bincount(np.array(glyph_labels[split_name]), minlength=10).tolist()
            print(f"glyphs[{split_name}]: {len(glyph_images[split_name])} per_class={counts} -> {out_path}")
    print(f"stats: {json.dumps(stats)}")
    print(f"fine-tune dataset -> {args.out}; holdout -> {args.holdout_out}")


if __name__ == "__main__":
    main()
