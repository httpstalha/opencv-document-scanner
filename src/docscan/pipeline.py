"""End-to-end scan pipeline: decode -> detect corners -> warp -> enhance.

If no document is found the whole photo is enhanced as-is and the result
says so (``detected=False``) instead of failing — a photo with no clear
edges still deserves a readable scan.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .detect import Detection, find_document_corners
from .enhance import MODES, enhance, estimate_brightness, estimate_sharpness
from .transform import four_point_transform


@dataclass
class ScanResult:
    """One scanned document."""

    image: np.ndarray  # scanned image (BGR for color, gray for gray/bw)
    detected: bool
    corners: np.ndarray | None = None  # (4, 2) TL/TR/BR/BL in photo coordinates
    confidence: float = 0.0
    mode: str = "bw"
    quality: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)


def decode_image(data: bytes) -> np.ndarray:
    """Decode PNG/JPEG/WebP bytes to a BGR array; raises ValueError if invalid."""
    arr = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Could not decode image bytes (not a valid PNG/JPEG/WebP)")
    return image


def encode_png(image: np.ndarray) -> bytes:
    """Encode an image array as PNG bytes."""
    ok, buf = cv2.imencode(".png", image)
    if not ok:
        raise ValueError("Could not encode image as PNG")
    return buf.tobytes()


def scan_image(image: np.ndarray, mode: str = "bw") -> ScanResult:
    """Scan a decoded BGR image and return the enhanced top-down view."""
    if mode not in MODES:
        raise ValueError(f"Unknown mode {mode!r}; expected one of {sorted(MODES)}")
    if image is None or image.size == 0:
        raise ValueError("Empty image")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    quality = {
        "input_sharpness": round(estimate_sharpness(gray), 2),
        "input_brightness": round(estimate_brightness(gray), 2),
    }

    detection: Detection = find_document_corners(image)
    warnings: list[str] = []
    if detection.found and detection.corners is not None:
        warped = four_point_transform(image, detection.corners)
        if detection.confidence < 0.25:
            warnings.append("Document fills only a small part of the photo; move closer.")
    else:
        warped = image
        warnings.append(
            "No document edges found; the whole photo was enhanced as-is. "
            "Try a plain background and more light."
        )

    scanned = enhance(warped, mode)
    scanned_gray = scanned if scanned.ndim == 2 else cv2.cvtColor(scanned, cv2.COLOR_BGR2GRAY)
    quality["output_sharpness"] = round(estimate_sharpness(scanned_gray), 2)
    quality["output_brightness"] = round(estimate_brightness(scanned_gray), 2)
    quality["output_width"] = int(scanned.shape[1])
    quality["output_height"] = int(scanned.shape[0])

    return ScanResult(
        image=scanned,
        detected=detection.found,
        corners=detection.corners,
        confidence=round(detection.confidence, 3),
        mode=mode,
        quality=quality,
        warnings=warnings,
    )


def scan_bytes(data: bytes, mode: str = "bw") -> ScanResult:
    """Scan raw image bytes (PNG/JPEG/WebP)."""
    return scan_image(decode_image(data), mode=mode)
