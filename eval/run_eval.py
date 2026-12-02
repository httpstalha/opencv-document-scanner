"""Offline evaluation: how accurately does the scanner find documents?

Generates 30 synthetic document photos with known ground-truth corners,
runs the full pipeline on each, and reports the detection rate, the mean
corner error (pixels and as a share of the image diagonal) and the
sharpness gain. No network, no real photos needed.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from docscan.detect import order_points  # noqa: E402
from docscan.pipeline import scan_image  # noqa: E402
from docscan.synth import make_document_page, make_photo  # noqa: E402

N_PHOTOS = 30


def corner_error(detected: np.ndarray, truth: np.ndarray, diagonal: float) -> float:
    """Mean corner distance, normalised by the image diagonal."""
    detected = order_points(np.asarray(detected, dtype=np.float32))
    truth = order_points(np.asarray(truth, dtype=np.float32))
    dists = np.linalg.norm(detected - truth, axis=1)
    return float(np.mean(dists) / diagonal)


def run_eval(n_photos: int = N_PHOTOS) -> dict:
    errors: list[float] = []
    detected_count = 0
    sharpness_before: list[float] = []
    sharpness_after: list[float] = []
    for seed in range(n_photos):
        page = make_document_page(seed=seed)
        photo, truth = make_photo(page, seed=seed)
        result = scan_image(photo, mode="bw")
        diagonal = float(np.hypot(*photo.shape[:2][::-1]))
        sharpness_before.append(result.quality["input_sharpness"])
        sharpness_after.append(result.quality["output_sharpness"])
        if result.detected and result.corners is not None:
            detected_count += 1
            errors.append(corner_error(result.corners, truth, diagonal))
    return {
        "n_photos": n_photos,
        "detection_rate": round(detected_count / n_photos, 3),
        "detected": detected_count,
        "mean_corner_error_fraction_of_diagonal": (
            round(float(np.mean(errors)), 4) if errors else None
        ),
        "max_corner_error_fraction_of_diagonal": (
            round(float(np.max(errors)), 4) if errors else None
        ),
        "mean_input_sharpness": round(float(np.mean(sharpness_before)), 2),
        "mean_output_sharpness": round(float(np.mean(sharpness_after)), 2),
    }


def main() -> int:
    results = run_eval()
    out_path = Path(__file__).resolve().parent / "results.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))
    print(f"Wrote {out_path}")
    return 0 if results["detection_rate"] >= 0.9 else 1


if __name__ == "__main__":
    raise SystemExit(main())
