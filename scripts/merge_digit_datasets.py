"""Merge synthetic and real digit-strip datasets into one YOLO dataset.

Uses hardlinks where supported and falls back to copying.  The output layout::

    out/
        images/train, images/val
        labels/train, labels/val
        data.yaml

Usage:
    python scripts/merge_digit_datasets.py \
        --datasets data/generated/digit_strips_synth data/generated/digit_strips_real \
        --out data/generated/digit_strips_combined
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEV_DIGITS = [chr(0x0966 + i) for i in range(10)]


def link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--oversample",
        nargs="*",
        default=[],
        metavar="NAME=COUNT",
        help="Repeat a dataset's train/val images COUNT times (e.g. digit_strips_real=6) to up-weight a small real set",
    )
    args = parser.parse_args()

    oversample: dict[str, int] = {}
    for spec in args.oversample:
        name, _, count = spec.partition("=")
        if not count.isdigit() or int(count) < 1:
            parser.error(f"invalid --oversample value: {spec!r}")
        oversample[name] = int(count)

    counts = {"train": 0, "val": 0}
    for split in ("train", "val"):
        (args.out / "images" / split).mkdir(parents=True, exist_ok=True)
        (args.out / "labels" / split).mkdir(parents=True, exist_ok=True)

    for ds in args.datasets:
        prefix = ds.name.replace("digit_strips_", "")
        times = oversample.get(ds.name, 1)
        for split in ("train", "val"):
            img_dir = ds / "images" / split
            lbl_dir = ds / "labels" / split
            if not img_dir.is_dir():
                continue
            for img in sorted(img_dir.glob("*.jpg")):
                lbl = lbl_dir / (img.stem + ".txt")
                if not lbl.is_file() or lbl.stat().st_size == 0:
                    continue
                for rep in range(times):
                    dst_stem = f"{prefix}_{img.stem}" + (f"_r{rep}" if rep else "")
                    link_or_copy(img, args.out / "images" / split / f"{dst_stem}.jpg")
                    link_or_copy(lbl, args.out / "labels" / split / f"{dst_stem}.txt")
                    counts[split] += 1

    yaml_lines = [
        f"path: {args.out.resolve().as_posix()}",
        "train: images/train",
        "val: images/val",
        "names:",
    ] + [f"  {i}: '{DEV_DIGITS[i]}'" for i in range(10)]
    (args.out / "data.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")
    print(f"merged {counts} strips -> {args.out}")


if __name__ == "__main__":
    main()
