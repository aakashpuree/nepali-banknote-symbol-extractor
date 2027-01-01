"""Train / fine-tune the YOLO Devanagari digit detector on serial strips.

Dataset layout (produced by ``scripts/build_synthetic_digit_data.py``,
``scripts/build_real_digit_data.py`` and merged by
``scripts/merge_digit_datasets.py``)::

    data/generated/digit_strips_synth/
        images/train, images/val
        labels/train, labels/val
        data.yaml

Classes 0..9 map to Devanagari digits ०..९.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".tools" / "ultralytics"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/generated/digit_strips_synth/data.yaml")
    parser.add_argument("--model", default="yolo11s.pt")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--name", default="digit_detector")
    parser.add_argument("--project", type=Path, default=ROOT / "models" / "runs")
    parser.add_argument("--lr0", type=float, default=0.0015)
    parser.add_argument("--cache", default="disk", choices=["disk", "ram", "none"])
    parser.add_argument("--out", type=Path, default=ROOT / "models" / "checkpoints" / "digit_detector.pt")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    from ultralytics import YOLO

    t0 = time.time()
    if args.resume:
        last = args.project / args.name / "weights" / "last.pt"
        if not last.is_file():
            raise FileNotFoundError(f"Cannot resume: {last} does not exist")
        model = YOLO(str(last))
        results = model.train(resume=True)
    else:
        model = YOLO(args.model)
        train_kwargs = dict(
            data=str(args.data),
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            workers=args.workers,
            project=str(args.project),
            name=args.name,
            exist_ok=True,
            seed=2026,
            deterministic=True,
            optimizer="AdamW",
            lr0=args.lr0,
            lrf=0.05,
            weight_decay=0.0005,
            warmup_epochs=2.0,
            cos_lr=True,
            # geometry augmentations: keep text orientation intact
            fliplr=0.0,
            flipud=0.0,
            degrees=2.0,
            translate=0.05,
            scale=0.30,
            shear=0.5,
            perspective=0.0,
            mosaic=0.25,
            close_mosaic=6,
            mixup=0.0,
            cutmix=0.0,
            hsv_h=0.015,
            hsv_s=0.35,
            hsv_v=0.35,
            # a digit strip is long and thin: evaluate on the real strip shape
            rect=True,
            cache=False if args.cache == "none" else args.cache,
            plots=True,
            verbose=True,
        )
        results = model.train(**train_kwargs)
    save_dir = Path(getattr(results, "save_dir", args.project / args.name))
    best = save_dir / "weights" / "best.pt"
    out = args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    if best.is_file():
        shutil.copy2(best, out)
        print(f"copied {best} -> {out}", flush=True)
    # validation metrics
    val = model.val(data=str(args.data), imgsz=args.imgsz, batch=args.batch, device=args.device, workers=0, project=str(args.project), name=args.name + "_val", exist_ok=True, plots=False, verbose=False)
    metrics = {
        "map50": float(val.box.map50),
        "map": float(val.box.map),
        "mp": float(val.box.mp),
        "mr": float(val.box.mr),
        "per_class_map50": [float(x) for x in getattr(val.box, "maps", [])] if hasattr(val.box, "maps") else None,
        "elapsed_s": round(time.time() - t0, 1),
        "save_dir": str(save_dir),
    }
    (ROOT / "artifacts" / f"{args.name}_metrics.json").write_text(json.dumps(metrics, indent=1), encoding="utf-8")
    print("metrics:", json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
