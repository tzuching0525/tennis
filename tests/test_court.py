import json

import numpy as np
import pytest

from tennis_ai.court import COURT_KEYPOINTS, Homography, is_in_court, is_in_service_box


def _camera_homography() -> np.ndarray:
    """A plausible court -> image mapping for a camera behind the near baseline."""
    return np.array([[60.0, 0.0, 640.0], [0.0, -12.0, 380.0], [0.0, 0.045, 1.0]])


def _project(h: np.ndarray, pts: np.ndarray) -> np.ndarray:
    homog = np.column_stack([pts, np.ones(len(pts))]) @ h.T
    return homog[:, :2] / homog[:, 2:3]


def test_recovers_homography_from_four_corners():
    true_h = _camera_homography()
    names = ["near_left_singles", "near_right_singles", "far_left_singles", "far_right_singles"]
    court = np.array([COURT_KEYPOINTS[n] for n in names])
    image = _project(true_h, court)
    h = Homography.from_points(image, court)
    test_court = np.array([[0.0, 0.0], [2.0, -5.0], [-3.5, 8.0]])
    test_image = _project(true_h, test_court)
    np.testing.assert_allclose(h.image_to_court(test_image), test_court, atol=1e-6)
    np.testing.assert_allclose(h.court_to_image(test_court), test_image, atol=1e-6)


def test_calibration_file(tmp_path):
    true_h = _camera_homography()
    names = [
        "near_left_doubles",
        "near_right_doubles",
        "far_left_doubles",
        "far_right_doubles",
        "near_service_t",
    ]
    image = _project(true_h, np.array([COURT_KEYPOINTS[n] for n in names]))
    path = tmp_path / "校正.json"
    path.write_text(
        json.dumps({"points": {n: p.tolist() for n, p in zip(names, image, strict=True)}}),
        encoding="utf-8",
    )
    h = Homography.from_calibration_file(path)
    np.testing.assert_allclose(
        h.image_to_court(_project(true_h, np.array([[1.0, 1.0]]))), [[1.0, 1.0]], atol=1e-6
    )


def test_needs_four_points():
    with pytest.raises(ValueError):
        Homography.from_points(np.zeros((3, 2)), np.zeros((3, 2)))
    with pytest.raises(ValueError):
        Homography.from_named_points({"made_up_corner": (0, 0)})


def test_in_and_out():
    assert is_in_court((4.115, 11.885))  # on the line is in
    assert not is_in_court((4.2, 5.0))
    assert is_in_court((4.2, 5.0), singles=False)
    assert is_in_service_box((-1.0, 3.0), target_side=1, box="left")
    assert not is_in_service_box((-1.0, 3.0), target_side=1, box="right")
    assert not is_in_service_box((1.0, 7.0), target_side=1)
    assert not is_in_service_box((1.0, -3.0), target_side=1)
