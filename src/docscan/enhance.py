"""Enhancement: turn a warped document photo into a clean, readable scan.

Three output modes:

* ``color`` — keep colour, only fix lighting and sharpen.
* ``gray`` — grayscale with shadow removal and contrast stretch.
* ``bw`` (default) — black-and-white adaptive threshold, the classic
  flatbed-scanner look, best for printed text.
"""

from __future__ import annotations

import cv2
import numpy as np

MODES = ("color", "gray", "bw")


def estimate_sharpness(gray: np.ndarray) -> float:
    """Focus measure: variance of the Laplacian (higher = sharper)."""
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def estimate_brightness(gray: np.ndarray) -> float:
    """Mean pixel value, 0 (black) to 255 (white)."""
    return float(np.mean(gray))


def remove_shadows(image: np.ndarray) -> np.ndarray:
    """Divide out slow lighting gradients (shadows, vignetting).

    The background illumination is estimated with a large median blur of
    the luminance and the image is divided by it, which flattens uneven
    light while keeping the text dark. Colour images stay colour.
    """
    if image.ndim == 2:
        background = cv2.medianBlur(image, 21)
        background = np.where(background == 0, 1, background).astype(np.float32)
        flat = np.clip((image.astype(np.float32) / background) * 255.0, 0, 255)
        return flat.astype(np.uint8)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    background = cv2.medianBlur(gray, 21)
    background = np.where(background == 0, 1, background).astype(np.float32)
    factor = (255.0 / background)[:, :, None]
    flat = np.clip(image.astype(np.float32) * factor, 0, 255)
    return flat.astype(np.uint8)


def sharpen(image: np.ndarray, amount: float = 1.0) -> np.ndarray:
    """Unsharp mask: add back the high-frequency detail."""
    blurred = cv2.GaussianBlur(image, (0, 0), 3)
    return cv2.addWeighted(image, 1.0 + amount, blurred, -amount, 0)


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """BGR -> grayscale, with shadow removal and contrast stretch."""
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    flat = remove_shadows(gray)
    return cv2.normalize(flat, None, 0, 255, cv2.NORM_MINMAX)


def to_black_and_white(image: np.ndarray) -> np.ndarray:
    """Adaptive-threshold black-and-white scan, robust to uneven light."""
    gray = to_grayscale(image)
    bw = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 21, 10
    )
    return bw


def enhance(image: np.ndarray, mode: str = "bw") -> np.ndarray:
    """Enhance a warped document image in the requested mode."""
    if mode not in MODES:
        raise ValueError(f"Unknown mode {mode!r}; expected one of {sorted(MODES)}")
    if mode == "color":
        flat = cv2.normalize(remove_shadows(image), None, 0, 255, cv2.NORM_MINMAX)
        return sharpen(flat)
    if mode == "gray":
        return sharpen(to_grayscale(image), amount=0.5)
    return to_black_and_white(image)
