"""Extract HuggingFace ``nepali-currency-dataset`` parquet rows to image files.

The dataset ships a single ``data.parquet`` with two columns: ``image`` (raw
encoded image bytes) and ``filename``.  This script writes each image to
``images/`` and builds ``manifest.json`` with filename, dimensions, byte size,
MD5 and a denomination hint parsed from the filename.

Usage:
    # download data.parquet from
    # https://huggingface.co/datasets/34data/nepali-currency-dataset/tree/main
    python scripts/extract_hf_dataset.py \
        --parquet data/external/hf_nepali_currency/data.parquet \
        --out data/external/hf_nepali_currency
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def denom_hint(filename: str) -> str:
    stem = Path(filename).stem
    return stem.split("_", 1)[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", type=Path, default=ROOT / "data/external/hf_nepali_currency/data.parquet")
    parser.add_argument("--out", type=Path, default=ROOT / "data/external/hf_nepali_currency")
    parser.add_argument("--overwrite", action="store_true", help="Rewrite existing image files")
    args = parser.parse_args()

    import pyarrow.parquet as pq
    from PIL import Image

    table = pq.read_table(args.parquet, columns=["image", "filename"])
    out_images = args.out / "images"
    out_images.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, object]] = []
    written = 0
    for row in table.to_pylist():
        filename = str(row["filename"])
        data = bytes(row["image"])
        target = out_images / filename
        if args.overwrite or not target.is_file():
            target.write_bytes(data)
            written += 1
        with Image.open(io.BytesIO(data)) as img:
            width, height = img.size
        manifest.append(
            {
                "filename": filename,
                "width": int(width),
                "height": int(height),
                "bytes": len(data),
                "md5": hashlib.md5(data).hexdigest(),
                "denom": denom_hint(filename),
            }
        )
    (args.out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"images={len(manifest)} written={written} manifest={args.out / 'manifest.json'}")


if __name__ == "__main__":
    main()
