"""Command-line interface for the Nepali banknote reader."""

from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path

from .pipeline import scan_path


def _print_human(result: dict) -> None:
    print(result["message"])
    serial = result.get("serial", {})
    if serial.get("valid"):
        print(f"Serial (Devanagari): {serial['devanagari']}")
        print(f"Serial (English):    {serial['english']}")
        print(f"Confidence:          {serial['confidence']:.2%} ({serial['corners']} corner evidence)")
    cls = result["classification"]
    print(f"Classification:      {cls['label']} ({cls['confidence']:.2%})")


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass
    parser = argparse.ArgumentParser(prog="nepali-banknote-scanner", description="Offline Nepali banknote verifier and Devanagari serial reader.")
    sub = parser.add_subparsers(dest="command")

    scan_parser = sub.add_parser("scan", help="Scan one or more images")
    scan_parser.add_argument("images", nargs="+", type=Path)
    scan_parser.add_argument("--json", action="store_true", help="Print full JSON output")
    scan_parser.add_argument("--annotated-dir", type=Path, default=None, help="Save annotated preview images to this folder")
    scan_parser.add_argument("--device", default=None, help="auto, cpu, cuda")
    scan_parser.add_argument("--accept-threshold", type=float, default=None)

    serve_parser = sub.add_parser("serve", help="Run the local web app")
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8000)

    args = parser.parse_args(argv)
    if args.command in (None, "serve"):
        import uvicorn

        host = getattr(args, "host", "127.0.0.1")
        port = getattr(args, "port", 8000)
        print(f"Serving Nepali Banknote Reader at http://{host}:{port} (offline, local models)")
        uvicorn.run("nepali_banknote_scanner.api:app", host=host, port=port, log_level="info")
        return 0

    if args.command == "scan":
        if args.device or args.accept_threshold is not None:
            from .pipeline import BanknoteScanner, reset_scanner

            scanner = BanknoteScanner(
                device=args.device,
                accept_threshold=args.accept_threshold if args.accept_threshold is not None else 0.5,
            )
        else:
            scanner = None
        exit_code = 0
        for image_path in args.images:
            try:
                result = scan_path(image_path, include_annotated=args.annotated_dir is not None, scanner=scanner)
            except (ValueError, FileNotFoundError) as error:
                print(f"{image_path}: ERROR {error}", file=sys.stderr)
                exit_code = 1
                continue
            if args.annotated_dir is not None and result.get("annotated_image"):
                args.annotated_dir.mkdir(parents=True, exist_ok=True)
                raw = base64.b64decode(result["annotated_image"].split(",", 1)[1])
                out = args.annotated_dir / f"{image_path.stem}_annotated.jpg"
                out.write_bytes(raw)
                result.pop("annotated_image", None)
            if args.json:
                print(json.dumps(result, ensure_ascii=False, indent=2))
            else:
                print(f"== {image_path.name} ==")
                _print_human(result)
        return exit_code
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
