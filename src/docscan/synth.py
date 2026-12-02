"""Synthetic data: generate realistic "photos" of documents from scratch.

No external dataset is needed — a fake A4-style page (title bar, text
lines, a small table) is drawn with NumPy/OpenCV, placed on a textured
background, warped with a random perspective, shaded and noised. The
ground-truth corners are known, so detection accuracy can be measured
exactly. Used by the tests, the offline evaluation and the demo script.
"""

from __future__ import annotations

import cv2
import numpy as np

from .detect import order_points
from .transform import four_point_transform  # noqa: F401  (re-exported for users)


def make_document_page(
    width: int = 600, height: int = 850, seed: int = 0
) -> np.ndarray:
    """Draw a fake printed page: white, with title bar, text lines, a table."""
    rng = np.random.default_rng(seed)
    page = np.full((height, width, 3), 255, dtype=np.uint8)

    # Title bar
    cv2.rectangle(page, (40, 35), (width - 40, 85), (30, 30, 30), -1)
    cv2.putText(
        page, "APPLICATION FORM", (55, 70),
        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA,
    )
    # Text lines
    y = 140
    while y < height - 120:
        line_width = int(rng.integers(int(width * 0.45), width - 80))
        cv2.rectangle(page, (40, y), (40 + line_width, y + 10), (60, 60, 60), -1)
        y += 34
    # Small table
    top = height - 100
    for i in range(4):
        x = 40 + i * (width - 80) // 3
        cv2.rectangle(page, (x, top), (x + (width - 80) // 3, top + 60), (60, 60, 60), 2)
    cv2.line(page, (40, top + 30), (width - 40, top + 30), (60, 60, 60), 2)
    # Page border
    cv2.rectangle(page, (0, 0), (width - 1, height - 1), (40, 40, 40), 3)
    return page


def _textured_background(width: int, height: int, rng: np.random.Generator) -> np.ndarray:
    """A dark, slightly noisy desk surface."""
    base = np.zeros((height, width, 3), dtype=np.float32)
    for c, value in enumerate((52, 44, 38)):  # dark brown-ish
        base[:, :, c] = value
    gradient = np.linspace(0.85, 1.15, width, dtype=np.float32)[None, :, None]
    base *= gradient
    noise = rng.normal(0, 6, (height, width, 3)).astype(np.float32)
    return np.clip(base + noise, 0, 255).astype(np.uint8)


def make_photo(
    page: np.ndarray | None = None,
    photo_size: tuple[int, int] = (900, 1200),
    seed: int = 0,
    max_jitter: int = 90,
    shadow_strength: float = 0.35,
) -> tuple[np.ndarray, np.ndarray]:
    """Warp a page onto a background as if photographed at an angle.

    Returns ``(photo, corners)`` where ``corners`` are the page's four
    corners in the photo, ordered TL/TR/BR/BL.
    """
    rng = np.random.default_rng(seed)
    if page is None:
        page = make_document_page(seed=seed)
    photo_w, photo_h = photo_size
    background = _textured_background(photo_w, photo_h, rng)

    ph, pw = page.shape[:2]
    margin_x, margin_y = 110, 130
    dst = np.array(
        [
            [margin_x + rng.integers(-max_jitter, max_jitter), margin_y + rng.integers(-max_jitter, max_jitter)],
            [photo_w - margin_x + rng.integers(-max_jitter, max_jitter), margin_y + rng.integers(-max_jitter, max_jitter)],
            [photo_w - margin_x + rng.integers(-max_jitter, max_jitter), photo_h - margin_y + rng.integers(-max_jitter, max_jitter)],
            [margin_x + rng.integers(-max_jitter, max_jitter), photo_h - margin_y + rng.integers(-max_jitter, max_jitter)],
        ],
        dtype=np.float32,
    )
    src = np.array(
        [[0, 0], [pw - 1, 0], [pw - 1, ph - 1], [0, ph - 1]], dtype=np.float32
    )
    matrix = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(page, matrix, (photo_w, photo_h))
    mask = cv2.warpPerspective(
        np.full((ph, pw), 255, dtype=np.uint8), matrix, (photo_w, photo_h)
    )
    photo = np.where(mask[:, :, None] > 0, warped, background)

    # A soft diagonal shadow, like a hand or a lamp edge.
    shadow = np.ones((photo_h, photo_w), dtype=np.float32)
    yy, xx = np.mgrid[0:photo_h, 0:photo_w]
    shadow -= shadow_strength * np.clip((xx + yy) / float(photo_w + photo_h), 0, 1) ** 2
    photo = np.clip(photo.astype(np.float32) * shadow[:, :, None], 0, 255).astype(np.uint8)

    # Sensor noise + a touch of blur, like a phone camera.
    noise = rng.normal(0, 4, photo.shape).astype(np.float32)
    photo = np.clip(photo.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    photo = cv2.GaussianBlur(photo, (3, 3), 0)

    return photo, order_points(dst)


def make_blank_photo(
    photo_size: tuple[int, int] = (900, 1200), seed: int = 0
) -> np.ndarray:
    """A background with no document in it — for fallback tests."""
    rng = np.random.default_rng(seed)
    return _textured_background(photo_size[0], photo_size[1], rng)
