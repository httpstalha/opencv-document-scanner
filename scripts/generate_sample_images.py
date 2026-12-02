"""Generate sample document photos for the demo and the README.

Creates a few synthetic "photos" (page on a desk, photographed at an
angle, with shadow and noise) plus their scans, in the data/ folder.
Run:  python scripts/generate_sample_images.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from docscan.pipeline import encode_png, scan_image  # noqa: E402
from docscan.synth import make_document_page, make_photo  # noqa: E402


def main() -> int:
    out_dir = Path(__file__).resolve().parents[1] / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    for seed in (1, 2, 3):
        page = make_document_page(seed=seed)
        photo, _ = make_photo(page, seed=seed)
        result = scan_image(photo, mode="bw")
        cv2.imwrite(str(out_dir / f"sample_photo_{seed}.png"), photo)
        (out_dir / f"sample_scan_{seed}.png").write_bytes(encode_png(result.image))
        print(
            f"seed {seed}: detected={result.detected} "
            f"confidence={result.confidence} -> sample_scan_{seed}.png"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
