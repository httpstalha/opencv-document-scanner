import numpy as np
import pytest

from docscan.synth import make_blank_photo, make_document_page, make_photo


@pytest.fixture()
def page():
    return make_document_page(seed=3)


@pytest.fixture()
def photo_and_corners(page):
    photo, corners = make_photo(page, seed=3)
    return photo, corners


@pytest.fixture()
def blank_photo():
    return make_blank_photo(seed=3)


@pytest.fixture()
def photo_bytes(photo_and_corners):
    import cv2

    photo, _ = photo_and_corners
    ok, buf = cv2.imencode(".png", photo)
    assert ok
    return buf.tobytes()
