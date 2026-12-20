import json
import math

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


# --- Finding the court in a picture, and where the ball bounced -------------------

from tennis_ai import ball, court  # noqa: E402


def court_camera(
    w: int,
    h: int,
    back: float = 8.0,
    height: float = 6.0,
    aim: float = 3.0,
    focal: float = 0.9,
    side: float = 0.0,
) -> tuple[np.ndarray, list[float]]:
    """A camera behind the near baseline (metres back, up, aimed at a point
    this far beyond the net, focal length a share of the long side): its 3 x 4
    projection, and its homography from the court to the picture (9 numbers)."""
    c = np.array([side, -court.HALF_LENGTH - back, height])
    target = np.array([0.0, aim, 0.0])
    forward = (target - c) / np.linalg.norm(target - c)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    r = np.vstack([right, down, forward])
    f = focal * max(w, h)
    k = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]])
    p = k @ np.c_[r, -r @ c]
    hom = p[:, [0, 1, 3]]
    return p, (hom / hom[2, 2]).ravel().tolist()


def _to_picture(p: np.ndarray, xyz) -> np.ndarray:
    v = p @ np.r_[xyz, 1.0]
    return v[:2] / v[2]


def _segments(img: np.ndarray, segments, colour, half: float = 1.0) -> None:
    """Thin lines (picture points), painted."""
    h, w = img.shape[:2]
    ys, xs = np.mgrid[0:h, 0:w].astype(float)
    for a, b in segments:
        d = b - a
        u = np.clip(((xs - a[0]) * d[0] + (ys - a[1]) * d[1]) / max(1e-9, d @ d), 0, 1)
        near = np.hypot(xs - a[0] - u * d[0], ys - a[1] - u * d[1]) <= half
        img[near] = colour


def court_picture(seed: int, w: int, h: int, **camera) -> np.ndarray:
    """A court filmed from behind a baseline (RGB): blue inside, green around,
    a fence above the horizon, white lines, the net's top, a player and noise."""
    rng = np.random.default_rng(seed)
    p, hom = court_camera(w, h, **camera)
    g = np.linalg.inv(np.array(hom).reshape(3, 3))
    ys, xs = np.mgrid[0:h, 0:w].astype(float)
    q = np.einsum("ij,jyx->iyx", g, np.stack([xs, ys, np.ones_like(xs)]))
    ground = q[2] * (g[2] @ np.array(hom).reshape(3, 3) @ [0, 0, 1.0]) > 0
    cx, cy = q[0] / q[2], q[1] / q[2]
    img = np.empty((h, w, 3))
    img[:] = (55, 75, 60)
    img[ground] = (70, 125, 85)
    inside = (
        ground
        & (np.abs(cx) < court.DOUBLES_HALF_WIDTH + 3.5)
        & (np.abs(cy) < court.HALF_LENGTH + 6)
    )
    img[inside] = (60, 100, 150)
    lines = [(_to_picture(p, (*a, 0)), _to_picture(p, (*b, 0))) for a, b in court.LINES]
    _segments(img, lines, (235, 235, 235))
    net = [(_to_picture(p, a), _to_picture(p, b)) for a, b in court.NET]
    _segments(img, net, (240, 240, 240))
    foot = _to_picture(p, (1.5, -court.HALF_LENGTH - 1.0, 0))
    img[
        int(foot[1] - 0.12 * h) : int(foot[1]), int(foot[0] - 0.015 * w) : int(foot[0] + 0.015 * w)
    ] = (200, 60, 50)
    img += rng.normal(0, 3, img.shape)
    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


def not_a_court(seed: int, w: int, h: int) -> np.ndarray:
    """A room: a wooden floor, walls, a few bright stripes."""
    rng = np.random.default_rng(seed)
    img = np.empty((h, w, 3))
    img[:] = (150, 150, 140)
    img[h // 2 :] = (170, 120, 70)
    for k in range(4):
        y = int(h * (0.55 + 0.1 * k))
        img[y : y + 2, int(0.1 * w * k) : int(w * (0.5 + 0.1 * k))] = 235
    img += rng.normal(0, 3, img.shape)
    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


def _corners(hom) -> np.ndarray:
    return np.array([court.project(hom, x, y) for x, y in court._CORNERS])


@pytest.mark.parametrize(
    ("w", "h", "camera"),
    [
        (480, 270, {}),
        (270, 480, {"back": 4.0, "height": 4.0, "aim": 0.0, "focal": 0.8}),
        (640, 360, {"side": 2.0, "focal": 1.3, "height": 8.0}),
    ],
)
def test_the_court_is_found(w, h, camera):
    _, hom = court_camera(w, h, **camera)
    found = court.find_court(court_picture(1, w, h, **camera))
    assert found["found"] and found["score"] > 1.5
    assert np.abs(_corners(found["H"]) - _corners(hom)).max() < 0.01 * max(w, h)


def test_a_room_is_no_court():
    assert not court.find_court(not_a_court(2, 480, 270))["found"]


def test_a_court_too_big_is_looked_at_scaled_down():
    _, hom = court_camera(1920, 1080)
    found = court.find_court(court_picture(3, 1920, 1080))
    assert found["size"] == [960, 540]
    assert found["found"]
    assert np.abs(_corners(found["H"]) - _corners(hom)).max() < 0.01 * 1920


def flight(
    p: np.ndarray,
    hit,
    bounce,
    t_bounce: float,
    after_s: float = 0.5,
    fps: float = 30.0,
    start: float = 0.0,
):
    """The ball's points in the picture ([t, x, y, score, area]), hit from
    `hit` (x, y, z metres) at time start, bouncing at `bounce` (x, y) after
    t_bounce s and flying on (slower, rising)."""
    hit = np.array(hit, float)
    b = np.array([*bounce, 0.0])
    v = (b[:2] - hit[:2]) / t_bounce
    vz = (0.5 * 9.81 * t_bounce**2 - hit[2]) / t_bounce
    out = []
    for k in range(int((t_bounce + after_s) * fps) + 1):
        t = k / fps
        if t <= t_bounce:
            pos = np.array([*(hit[:2] + v * t), hit[2] + vz * t - 4.905 * t * t])
        else:
            s = t - t_bounce
            up = 0.6 * (9.81 * t_bounce - vz)
            pos = np.array([*(b[:2] + 0.8 * v * s), up * s - 4.905 * s * s])
        x, y = _to_picture(p, pos)
        out.append([start + t, float(x), float(y), 1.0, 6.0])
    return out


def test_bounces_are_found_where_the_ball_met_the_ground():
    p, hom = court_camera(1280, 720)
    path = flight(p, (1.0, -11.0, 1.0), (2.0, 8.0), 0.9)
    k = 27  # the bounce's frame: seen as one track, and as two with a gap
    whole = ball.bounces([path], hom, [])
    split = ball.bounces([path[: k - 1], path[k + 2 :]], hom, [])
    for found in (whole, split):
        assert len(found) == 1
        b = found[0]
        assert abs(b.t - 0.9) < 0.04
        assert math.dist(b.court, (2.0, 8.0)) < 0.5
        assert b.turn > 5
    # Not near a hit, nor off the court (someone hitting it there).
    assert ball.bounces([path], hom, [0.95]) == []
    far = flight(p, (1.0, -11.0, 1.0), (2.0, court.HALF_LENGTH + 3), 0.9)
    assert ball.bounces([far], hom, []) == []
    # A ball flying on without bouncing has none.
    assert ball.bounces([path[: k - 2]], hom, []) == []
