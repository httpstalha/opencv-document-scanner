import numpy as np

from docscan.synth import make_blank_photo, make_document_page, make_photo


def test_page_is_white_with_content():
    page = make_document_page(seed=1)
    assert page.shape == (850, 600, 3)
    assert float(np.mean(page)) > 200  # mostly white
    assert float(np.min(page)) < 100  # but has dark text/bars


def test_photo_has_known_corners():
    page = make_document_page(seed=1)
    photo, corners = make_photo(page, seed=1)
    assert photo.shape == (1200, 900, 3)
    assert corners.shape == (4, 2)
    # Corners sit inside the photo with a margin around them.
    assert np.all(corners[:, 0] > 0) and np.all(corners[:, 0] < 900)
    assert np.all(corners[:, 1] > 0) and np.all(corners[:, 1] < 1200)


def test_photo_differs_by_seed():
    photo_a, _ = make_photo(seed=1)
    photo_b, _ = make_photo(seed=2)
    assert not np.array_equal(photo_a, photo_b)


def test_blank_photo_has_no_document_shape():
    blank = make_blank_photo(seed=1)
    assert blank.shape == (1200, 900, 3)
    assert float(np.mean(blank)) < 100  # dark desk, no white page
