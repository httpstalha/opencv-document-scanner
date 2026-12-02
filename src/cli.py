"""Command-line interface for the document scanner.

Usage:
    python -m src.cli scan photo.jpg --output scan.png --mode bw
    python -m src.cli batch photos/ --output-dir scans/ --mode gray
    python -m src.cli demo   # generate a synthetic photo and scan it
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2

from docscan.enhance import MODES
from docscan.pipeline import encode_png, scan_image
from docscan.synth import make_document_page, make_photo


def _summary(result, source: str) -> dict:
    return {
        "source": source,
        "detected": result.detected,
        "confidence": result.confidence,
        "mode": result.mode,
        "corners": result.corners.tolist() if result.corners is not None else None,
        "quality": result.quality,
        "warnings": result.warnings,
    }


def cmd_scan(args: argparse.Namespace) -> int:
    image = cv2.imread(str(args.input))
    if image is None:
        print(f"Could not read image: {args.input}", file=sys.stderr)
        return 1
    result = scan_image(image, mode=args.mode)
    output = Path(args.output)
    output.write_bytes(encode_png(result.image))
    print(json.dumps(_summary(result, str(args.input)), indent=2))
    print(f"Saved scan to {output}")
    return 0


def cmd_batch(args: argparse.Namespace) -> int:
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(
        p for p in input_dir.iterdir()
        if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
    )
    if not files:
        print(f"No images found in {input_dir}", file=sys.stderr)
        return 1
    results = []
    for path in files:
        image = cv2.imread(str(path))
        if image is None:
            print(f"Skipping unreadable file: {path}", file=sys.stderr)
            continue
        result = scan_image(image, mode=args.mode)
        out = output_dir / f"{path.stem}_scan.png"
        out.write_bytes(encode_png(result.image))
        entry = _summary(result, str(path))
        entry["output"] = str(out)
        results.append(entry)
        print(f"{path.name}: detected={result.detected} confidence={result.confidence}")
    print(json.dumps({"scanned": len(results), "results": results}, indent=2))
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    page = make_document_page(seed=7)
    photo, corners = make_photo(page, seed=7)
    result = scan_image(photo, mode=args.mode)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_dir / "demo_photo.png"), photo)
    (out_dir / "demo_scan.png").write_bytes(encode_png(result.image))
    print(json.dumps(_summary(result, "demo_photo.png"), indent=2))
    print(f"Saved demo photo and scan to {out_dir}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="OpenCV document scanner")
    sub = parser.add_subparsers(dest="command", required=True)

    p_scan = sub.add_parser("scan", help="Scan one photo")
    p_scan.add_argument("input", help="Photo of a document")
    p_scan.add_argument("--output", default="scan.png", help="Output PNG path")
    p_scan.add_argument("--mode", choices=sorted(MODES), default="bw")
    p_scan.set_defaults(func=cmd_scan)

    p_batch = sub.add_parser("batch", help="Scan every image in a folder")
    p_batch.add_argument("input_dir", help="Folder of photos")
    p_batch.add_argument("--output-dir", default="scans", help="Output folder")
    p_batch.add_argument("--mode", choices=sorted(MODES), default="bw")
    p_batch.set_defaults(func=cmd_batch)

    p_demo = sub.add_parser("demo", help="Generate a synthetic photo and scan it")
    p_demo.add_argument("--output-dir", default="data", help="Output folder")
    p_demo.add_argument("--mode", choices=sorted(MODES), default="bw")
    p_demo.set_defaults(func=cmd_demo)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
