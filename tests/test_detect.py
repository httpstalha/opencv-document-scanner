import numpy as np
import pytest

from docscan.detect import find_document_corners, order_points
from docscan.synth import make_blank_photo, make_document_page, make_photo


def test_order_points_returns_tl_tr_br_bl():
    pts = np.array([[400, 300], [100, 100], [400, 100], [100, 300]], dtype=np.float32)
    ordered = order_points(pts)
    assert ordered[0].tolist() == [100, 100]  # top-left
    assert ordered[1].tolist() == [400, 100]  # top-right
    assert ordered[2].tolist() == [400, 300]  # bottom-right
    assert ordered[3].tolist() == [100, 300]  # bottom-left


def test_detection_finds_synthetic_document(photo_and_corners):
    photo, truth = photo_and_corners
    detection = find_document_corners(photo)
    assert detection.found
    assert detection.corners is not None
    assert detection.corners.shape == (4, 2)
    # Corners must be close to the known ground truth (within 3% of diagonal).
    diagonal = float(np.hypot(*photo.shape[:2][::-1]))
    ordered_truth = order_points(truth)
    errors = np.linalg.norm(detection.corners - ordered_truth, axis=1)
    assert np.mean(errors) < 0.03 * diagonal
    assert detection.confidence > 0.2


def test_detection_accurate_across_seeds():
    diagonal_errors = []
    for seed in range(5):
        page = make_document_page(seed=seed)
        photo, truth = make_photo(page, seed=seed)
        detection = find_document_corners(photo)
        assert detection.found, f"seed {seed}: document not found"
        diagonal = float(np.hypot(*photo.shape[:2][::-1]))
        errors = np.linalg.norm(
            order_points(detection.corners) - order_points(truth), axis=1
        )
        diagonal_errors.append(float(np.mean(errors) / diagonal))
    assert max(diagonal_errors) < 0.03


def test_detection_fails_gracefully_without_document(blank_photo):
    detection = find_document_corners(blank_photo)
    assert not detection.found
    assert detection.corners is None


def test_detection_rejects_bad_input():
    with pytest.raises(ValueError):
        find_document_corners(np.zeros((10, 10), dtype=np.uint8))
