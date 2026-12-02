"""Perspective correction: warp a quadrilateral region to a flat top-down view."""

from __future__ import annotations

import cv2
import numpy as np


def warp_dimensions(corners: np.ndarray) -> tuple[int, int]:
    """Output (width, height) for a warp, preserving the quad's aspect ratio."""
    tl, tr, br, bl = np.asarray(corners, dtype=np.float32).reshape(4, 2)
    width_top = float(np.linalg.norm(tr - tl))
    width_bottom = float(np.linalg.norm(br - bl))
    height_left = float(np.linalg.norm(bl - tl))
    height_right = float(np.linalg.norm(br - tr))
    width = int(round(max(width_top, width_bottom))) + 1
    height = int(round(max(height_left, height_right))) + 1
    return max(width, 1), max(height, 1)


def four_point_transform(
    image: np.ndarray,
    corners: np.ndarray,
    output_width: int | None = None,
    output_height: int | None = None,
) -> np.ndarray:
    """Warp the quadrilateral ``corners`` (TL/TR/BR/BL) to a rectangle.

    Output size follows the quad's own proportions unless overridden.
    """
    corners = np.asarray(corners, dtype=np.float32).reshape(4, 2)
    width, height = warp_dimensions(corners)
    if output_width is not None:
        width = output_width
    if output_height is not None:
        height = output_height

    dst = np.array(
        [
            [0, 0],
            [width - 1, 0],
            [width - 1, height - 1],
            [0, height - 1],
        ],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(corners, dst)
    return cv2.warpPerspective(image, matrix, (width, height))
