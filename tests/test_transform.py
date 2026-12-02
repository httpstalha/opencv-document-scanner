import numpy as np

from docscan.transform import four_point_transform, warp_dimensions


def test_warp_dimensions_follow_quad():
    corners = np.array([[0, 0], [400, 0], [400, 300], [0, 300]], dtype=np.float32)
    # Corner coordinates are pixel indices, so 0..400 spans 401 pixels.
    assert warp_dimensions(corners) == (401, 301)


def test_warp_returns_flat_rectangle(photo_and_corners):
    photo, truth = photo_and_corners
    warped = four_point_transform(photo, truth)
    # Output size follows the quad; content is mostly the white page.
    assert warped.shape[0] > 500 and warped.shape[1] > 400
    assert warped.shape[2] == 3
    assert float(np.mean(warped)) > 180  # mostly white page


def test_warp_identity_for_axis_aligned_quad():
    image = np.arange(300, dtype=np.uint8).reshape(10, 30)
    image = np.stack([image] * 3, axis=2)
    corners = np.array([[0, 0], [29, 0], [29, 9], [0, 9]], dtype=np.float32)
    warped = four_point_transform(image, corners)
    assert warped.shape == image.shape
    assert np.array_equal(warped, image)


def test_warp_output_size_override(photo_and_corners):
    photo, truth = photo_and_corners
    warped = four_point_transform(photo, truth, output_width=200, output_height=280)
    assert warped.shape[1] == 200
    assert warped.shape[0] == 280
