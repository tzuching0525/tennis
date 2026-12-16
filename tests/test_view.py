"""Camera-angle correction (view.py), swing-based speed (swing_speed.py), 3D poses."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from tennis_ai import video
from tennis_ai.config import AnalysisConfig
from tennis_ai.pipeline import analyze
from tennis_ai.pose import LANDMARKS, NUM_LANDMARKS, PoseSequence, clean_pose
from tennis_ai.swing import Orientation
from tennis_ai.swing_speed import MAX_WRIST_MS, ball_speed_kmh, wrist_speed_ms
from tennis_ai.synthetic import DEMO_RALLY, make_rally, rules_config
from tennis_ai.view import View, estimate_view, level, standard_view, turn


def made_up_world(seq: PoseSequence, seed: int = 0) -> np.ndarray:
    """3D landmarks as a camera square to the player would see them: the image
    pose in metres plus a little depth."""
    kp = seq.keypoints
    hips = (kp[:, LANDMARKS["left_hip"]] + kp[:, LANDMARKS["right_hip"]]) / 2
    rng = np.random.default_rng(seed)
    depth = 0.1 * np.sin(np.arange(len(kp))[:, None] / 6 + rng.uniform(0, 6, NUM_LANDMARKS))
    return np.concatenate([(kp - hips[:, None, :]) / 180, depth[..., None]], axis=-1)


def filmed_from(world: np.ndarray, yaw: float, elev: float) -> np.ndarray:
    """The same 3D pose as a camera turned by yaw and looking down by elev sees it."""
    return level(turn(world, -yaw), -elev)


def project(world: np.ndarray, like: PoseSequence) -> np.ndarray:
    """Image keypoints for those 3D landmarks, at the player's size and position."""
    kp = like.keypoints
    hips = (kp[:, LANDMARKS["left_hip"]] + kp[:, LANDMARKS["right_hip"]]) / 2
    return 180 * world[..., :2] + hips[:, None, :]


def test_turn_and_level_are_rotations_that_undo_each_other():
    rng = np.random.default_rng(0)
    w = rng.normal(size=(20, NUM_LANDMARKS, 3))
    for yaw, elev in ((30, 0), (-75, 20), (90, 40)):
        moved = filmed_from(w, yaw, elev)
        assert np.allclose(np.linalg.norm(moved, axis=-1), np.linalg.norm(w, axis=-1))
        assert np.allclose(turn(level(moved, elev), yaw), w)


@pytest.mark.parametrize(("yaw", "elev"), [(0, 0), (40, 0), (-65, 10), (90, 25), (25, 40)])
def test_estimate_view_finds_the_camera_angle(yaw, elev):
    seq, _ = make_rally(DEMO_RALLY, seed=1)
    view = estimate_view(filmed_from(made_up_world(seq), yaw, elev))
    assert view is not None
    assert view.yaw_deg == pytest.approx(yaw, abs=4)
    assert view.elev_deg == pytest.approx(elev, abs=4)


@pytest.mark.parametrize(("yaw", "elev"), [(45, 0), (-70, 0), (90, 30), (30, 40)])
def test_strokes_seen_from_the_side_or_above_match_the_square_view(yaw, elev):
    # The correction is off by default (config.py says why); this is the option.
    seq, _ = make_rally(DEMO_RALLY, seed=2)
    # Seen square on, with the same 3D landmarks (the serve rules use 3D speeds).
    square_on = PoseSequence(
        seq.keypoints, seq.fps, seq.width, seq.height, world=made_up_world(seq)
    )
    square = analyze(square_on, rules_config(handedness="auto", view_correction="auto"))
    assert not square.view_corrected
    world = filmed_from(made_up_world(seq), yaw, elev)
    off = PoseSequence(project(world, seq), seq.fps, seq.width, seq.height, world=world)

    corrected = analyze(off, rules_config(handedness="auto", view_correction="auto"))
    assert corrected.view_corrected
    labels = [(s.stroke, s.side, s.spin) for s in square.shots]
    assert [(s.stroke, s.side, s.spin) for s in corrected.shots] == labels
    # The pose for drawing stays as filmed.
    assert np.allclose(corrected.pose.keypoints, clean_pose(off).keypoints, equal_nan=True)

    # Without the correction, this view gets some of them wrong.
    if yaw in (90, -70):
        plain = analyze(off, rules_config(handedness="auto", view_correction="off"))
        assert [(s.stroke, s.side, s.spin) for s in plain.shots] != labels


def test_no_correction_square_on_or_without_3d():
    seq, _ = make_rally(DEMO_RALLY, seed=4)
    assert not analyze(seq).view_corrected
    assert analyze(seq).view is None
    square = PoseSequence(seq.keypoints, seq.fps, seq.width, seq.height, world=made_up_world(seq))
    result = analyze(square, rules_config(handedness="auto", view_correction="auto"))
    assert result.view is not None and not result.view_corrected
    assert analyze(square, rules_config(handedness="auto")).view is None  # off by default
    # standard_view without 3D leaves the pose alone.
    assert standard_view(seq, View(60, 10)) is seq


def test_wrist_speed_in_metres_per_second():
    fps, n = 30.0, 90
    t = np.arange(n) / fps
    kp = np.full((n, NUM_LANDMARKS, 2), 100.0)
    world = np.zeros((n, NUM_LANDMARKS, 3))
    # The right wrist circles at 2 rad/s on a 3 m radius: 6 m/s, partly in depth.
    j = LANDMARKS["right_wrist"]
    world[:, j, 0] = 3 * np.cos(2 * t)
    world[:, j, 2] = 3 * np.sin(2 * t)
    seq = clean_pose(PoseSequence(kp, fps, 640, 480, world=world))
    features = SimpleNamespace(hitting_wrist="dominant", contact_frame=45, peak_speed=1.0)
    speed = wrist_speed_ms(seq, Orientation("right", 1), features, AnalysisConfig())
    assert speed == pytest.approx(6.0, rel=0.01)
    # Without 3D: torso lengths per second times a typical torso.
    flat = PoseSequence(kp, fps, 640, 480)
    features.peak_speed = 10.0
    assert wrist_speed_ms(
        flat, Orientation("right", 1), features, AnalysisConfig()
    ) == pytest.approx(4.9)


def test_ball_speed_estimate():
    assert ball_speed_kmh("groundstroke", 8.0) == pytest.approx(8.0 * 3.3 * 3.6)
    assert ball_speed_kmh("serve", 8.0, scale=1.1) == pytest.approx(8.0 * 4.9 * 3.6 * 1.1)
    assert ball_speed_kmh("serve", MAX_WRIST_MS + 1) is None  # a pose glitch
    assert ball_speed_kmh("unknown", 5.0) is None
    assert ball_speed_kmh("volley", float("nan")) is None


def test_shots_carry_speed_estimates():
    seq, _ = make_rally(DEMO_RALLY, seed=5)
    shots = analyze(
        PoseSequence(seq.keypoints, seq.fps, seq.width, seq.height, world=made_up_world(seq))
    ).shots
    assert shots and all(s.swing_speed_ms and s.swing_speed_ms > 0 for s in shots)
    assert all(s.ball_speed_kmh is None or 10 < s.ball_speed_kmh < 300 for s in shots)
    d = shots[0].to_dict()
    assert "ball_speed_kmh" in d and "swing_speed_ms" in d


def test_pose_with_world_saves_and_loads(tmp_path):
    seq, _ = make_rally(DEMO_RALLY[:2], seed=6)
    with_3d = PoseSequence(seq.keypoints, seq.fps, seq.width, seq.height, world=made_up_world(seq))
    with_3d.save(tmp_path / "p.npz")
    back = PoseSequence.load(tmp_path / "p.npz")
    assert np.array_equal(back.world, with_3d.world, equal_nan=True)
    seq.save(tmp_path / "q.npz")
    assert PoseSequence.load(tmp_path / "q.npz").world is None
    with pytest.raises(ValueError):
        PoseSequence(seq.keypoints, seq.fps, 1, 1, world=np.zeros((2, 33, 3)))


def test_people_keeps_3d_landmarks():
    lm = [SimpleNamespace(x=0.5, y=0.25, z=0.0, visibility=0.9) for _ in range(NUM_LANDMARKS)]
    wl = [SimpleNamespace(x=0.1, y=-0.2, z=0.3) for _ in range(NUM_LANDMARKS)]
    result = SimpleNamespace(pose_landmarks=[lm], pose_world_landmarks=[wl])
    ((points, vis, world),) = video._people(result, 10, 20, 100, 200)
    assert points[0].tolist() == [60.0, 70.0]
    assert world.shape == (NUM_LANDMARKS, 3) and world[0].tolist() == [0.1, -0.2, 0.3]
    no_world = SimpleNamespace(pose_landmarks=[lm], pose_world_landmarks=[])
    assert np.isnan(video._people(no_world, 0, 0, 1, 1)[0][2]).all()
