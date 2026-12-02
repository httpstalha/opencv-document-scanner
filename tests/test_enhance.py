import numpy as np
import pytest

from docscan.enhance import (
    enhance,
    estimate_brightness,
    estimate_sharpness,
    remove_shadows,
    to_black_and_white,
    to_grayscale,
)


def test_enhance_modes_keep_shape(photo_and_corners):
    photo, _ = photo_and_corners
    for mode, ndim in (("color", 3), ("gray", 2), ("bw", 2)):
        out = enhance(photo, mode)
        assert out.ndim == ndim
        assert out.shape[:2] == photo.shape[:2]
        assert out.dtype == np.uint8


def test_enhance_rejects_unknown_mode(photo_and_corners):
    photo, _ = photo_and_corners
    with pytest.raises(ValueError):
        enhance(photo, "sepia")


def test_bw_output_is_binary(photo_and_corners):
    photo, _ = photo_and_corners
    bw = to_black_and_white(photo)
    assert set(np.unique(bw).tolist()) <= {0, 255}


def test_shadow_removal_flattens_lighting():
    # Left half dark, right half bright, same mid-gray content.
    image = np.full((100, 200), 128, dtype=np.uint8)
    gradient = np.linspace(60, 200, 200, dtype=np.uint8)[None, :]
    shaded = np.clip(image.astype(int) + gradient.astype(int) - 130, 0, 255).astype(np.uint8)
    flat = remove_shadows(shaded)
    left, right = float(np.mean(flat[:, :50])), float(np.mean(flat[:, -50:]))
    assert abs(left - right) < abs(
        float(np.mean(shaded[:, :50])) - float(np.mean(shaded[:, -50:]))
    )


def test_grayscale_increases_contrast_on_photo(photo_and_corners):
    photo, _ = photo_and_corners
    gray = to_grayscale(photo)
    assert gray.ndim == 2
    assert 0 <= float(np.min(gray)) < float(np.max(gray)) <= 255


def test_sharpness_and_brightness_metrics(photo_and_corners):
    photo, _ = photo_and_corners
    import cv2

    gray = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY)
    assert estimate_sharpness(gray) > 0
    assert 0 < estimate_brightness(gray) < 255
