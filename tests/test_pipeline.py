import numpy as np
import pytest

from docscan.pipeline import decode_image, encode_png, scan_bytes, scan_image


def test_scan_detects_and_warps(photo_and_corners):
    photo, truth = photo_and_corners
    result = scan_image(photo, mode="bw")
    assert result.detected
    assert result.corners is not None
    assert result.confidence > 0.2
    assert result.image.ndim == 2
    assert result.image.shape[0] > 400  # warped page, not the raw photo
    assert result.quality["output_width"] == result.image.shape[1]
    assert not result.warnings


def test_scan_modes(photo_and_corners):
    photo, _ = photo_and_corners
    for mode in ("color", "gray", "bw"):
        result = scan_image(photo, mode=mode)
        assert result.mode == mode
        assert result.detected


def test_scan_fallback_without_document(blank_photo):
    result = scan_image(blank_photo, mode="gray")
    assert not result.detected
    assert result.corners is None
    assert result.image.shape[:2] == blank_photo.shape[:2]
    assert result.warnings  # explains the fallback


def test_scan_rejects_unknown_mode(photo_and_corners):
    photo, _ = photo_and_corners
    with pytest.raises(ValueError):
        scan_image(photo, mode="sepia")


def test_scan_rejects_empty_image():
    with pytest.raises(ValueError):
        scan_image(np.zeros((0, 0, 3), dtype=np.uint8))


def test_scan_bytes_roundtrip(photo_bytes):
    result = scan_bytes(photo_bytes, mode="bw")
    assert result.detected
    assert result.image.ndim == 2


def test_decode_rejects_garbage():
    with pytest.raises(ValueError):
        decode_image(b"this is not an image")


def test_encode_png_roundtrip(photo_and_corners):
    photo, _ = photo_and_corners
    data = encode_png(photo)
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    decoded = decode_image(data)
    assert decoded.shape == photo.shape
