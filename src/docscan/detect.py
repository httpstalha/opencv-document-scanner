"""Detect the four corners of a document in a photo.

Two strategies, tried in order:

1. **Edges** — downscale, blur, Canny edge detection, contours sorted by
   area; the largest contour whose convex hull approximates to a
   quadrilateral is the document.
2. **Brightness** — Otsu threshold separates a bright page from a darker
   desk; the largest bright blob's hull is approximated the same way.
   This rescues photos where the page edge is broken by shadow or glare.

Returns the corners in the original image's coordinate space, ordered
top-left, top-right, bottom-right, bottom-left.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

WORKING_HEIGHT = 500
MIN_AREA_FRACTION = 0.05
EPSILONS = (0.02, 0.03, 0.01)


@dataclass
class Detection:
    """Result of one corner-detection attempt."""

    found: bool
    corners: np.ndarray | None = None  # shape (4, 2), float32, TL/TR/BR/BL
    confidence: float = 0.0  # contour area / image area, 0..1
    contour_area: float = 0.0
    method: str = ""  # "edges" or "brightness"


def order_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 points as top-left, top-right, bottom-right, bottom-left.

    The top-left point has the smallest x + y, the bottom-right the
    largest; the top-right has the smallest y - x and the bottom-left
    the largest.
    """
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    ordered = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    ordered[0] = pts[np.argmin(s)]  # top-left
    ordered[2] = pts[np.argmax(s)]  # bottom-right
    diff = np.diff(pts, axis=1).ravel()
    ordered[1] = pts[np.argmin(diff)]  # top-right
    ordered[3] = pts[np.argmax(diff)]  # bottom-left
    return ordered


def _auto_canny(gray: np.ndarray, sigma: float = 0.33) -> np.ndarray:
    """Canny edge detection with thresholds derived from the median."""
    median = float(np.median(gray))
    lower = int(max(0, (1.0 - sigma) * median))
    upper = int(min(255, (1.0 + sigma) * median))
    return cv2.Canny(gray, lower, upper)


def _quad_from_contours(
    contours: list[np.ndarray], image_area: float, scale: float,
    min_area_fraction: float,
) -> Detection:
    """First contour (largest first) whose hull approximates to a quad."""
    for contour in contours[:10]:
        area = cv2.contourArea(contour)
        if area < min_area_fraction * image_area:
            break  # remaining contours are only smaller
        hull = cv2.convexHull(contour)
        peri = cv2.arcLength(hull, True)
        for eps in EPSILONS:
            approx = cv2.approxPolyDP(hull, eps * peri, True)
            if len(approx) == 4:
                corners_small = order_points(approx.reshape(4, 2))
                return Detection(
                    found=True,
                    corners=(corners_small / scale).astype(np.float32),
                    confidence=area / image_area,
                    contour_area=area / (scale * scale),
                )
    return Detection(found=False)


def _detect_by_edges(small: np.ndarray, scale: float,
                     min_area_fraction: float) -> Detection:
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = _auto_canny(gray)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    image_area = float(small.shape[0] * small.shape[1])
    result = _quad_from_contours(contours, image_area, scale, min_area_fraction)
    result.method = "edges"
    return result


def _detect_by_brightness(small: np.ndarray, scale: float,
                          min_area_fraction: float) -> Detection:
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    image_area = float(small.shape[0] * small.shape[1])
    result = _quad_from_contours(contours, image_area, scale, min_area_fraction)
    result.method = "brightness"
    if result.found and result.corners is not None:
        # A real page sits inside the frame; a brightness blob that touches
        # the photo's edge is a lighting gradient, not a document.
        height, width = small.shape[:2]
        margin_x, margin_y = 0.02 * width, 0.02 * height
        corners = result.corners * scale
        if (
            corners[:, 0].min() < margin_x
            or corners[:, 0].max() > width - margin_x
            or corners[:, 1].min() < margin_y
            or corners[:, 1].max() > height - margin_y
        ):
            return Detection(found=False, method="brightness")
    return result


def find_document_corners(
    image: np.ndarray,
    working_height: int = WORKING_HEIGHT,
    min_area_fraction: float = MIN_AREA_FRACTION,
) -> Detection:
    """Find the document's four corners, or ``found=False`` if none qualify.

    ``image`` is a BGR array as returned by ``cv2.imread`` / ``cv2.imdecode``.
    """
    if image is None or image.size == 0:
        return Detection(found=False)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected a BGR image with shape (H, W, 3)")

    height, width = image.shape[:2]
    scale = working_height / float(height)
    small = cv2.resize(image, (int(width * scale), working_height))

    detection = _detect_by_edges(small, scale, min_area_fraction)
    if not detection.found:
        detection = _detect_by_brightness(small, scale, min_area_fraction)
    return detection
