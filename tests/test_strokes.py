import numpy as np
import pytest

from tennis_ai.classify import shot_label
from tennis_ai.evaluation import TruthShot, evaluate
from tennis_ai.pipeline import analyze_pose
from tennis_ai.pose import PoseSequence
from tennis_ai.swing import detect_orientation
from tennis_ai.synthetic import DEMO_RALLY, SwingSpec, make_rally, rules_config


def _truth(times, specs):
    return [TruthShot(t, *s.truth) for t, s in zip(times, specs, strict=True)]


@pytest.mark.parametrize("hand", ["right", "left"])
@pytest.mark.parametrize("view", ["behind", "front"])
@pytest.mark.parametrize("fps", [30.0, 60.0])
def test_demo_rally_fully_classified(hand, view, fps):
    seq, times = make_rally(DEMO_RALLY, hand, view, fps=fps, seed=3)
    shots = analyze_pose(seq, rules_config(handedness=hand, camera_view="auto"))
    report = evaluate(shots, _truth(times, DEMO_RALLY))
    assert report.recall == 1.0, report.summary()
    assert report.precision == 1.0, report.summary()
    assert report.accuracy == 1.0, report.summary()


@pytest.mark.parametrize("hand", ["right", "left"])
@pytest.mark.parametrize("view", ["behind", "front"])
@pytest.mark.parametrize("mirrored", [False, True])
def test_fully_automatic_orientation(hand, view, mirrored):
    """Neither hand nor camera position given, even for mirrored video."""
    seq, times = make_rally(DEMO_RALLY, hand, view, mirrored=mirrored, seed=4)
    shots = analyze_pose(seq, rules_config(handedness="auto", camera_view="auto"))
    report = evaluate(shots, _truth(times, DEMO_RALLY))
    assert report.accuracy == 1.0 and report.recall == 1.0, report.summary()


def test_explicit_view_matches_auto():
    seq, _ = make_rally(DEMO_RALLY[:3], "left", "front")
    auto = detect_orientation(seq, rules_config(handedness="left", camera_view="auto"))
    explicit = detect_orientation(seq, rules_config(handedness="left", camera_view="front"))
    assert auto == explicit and auto.forehand_sign == 1  # a lefty seen from the front


@pytest.mark.parametrize(
    "spec",
    [
        SwingSpec("groundstroke", "forehand", "topspin"),
        SwingSpec("groundstroke", "forehand", "flat"),
        SwingSpec("groundstroke", "forehand", "slice"),
        SwingSpec("groundstroke", "forehand", "lob"),
        SwingSpec("groundstroke", "backhand", "topspin"),
        SwingSpec("groundstroke", "backhand", "slice"),
        SwingSpec("volley", "forehand"),
        SwingSpec("volley", "backhand"),
    ],
    ids=lambda s: shot_label(*s.truth, lang="en"),
)
def test_single_swing(spec):
    seq, _ = make_rally([spec])
    shots = analyze_pose(seq, rules_config())
    assert [(s.stroke, s.side, s.spin) for s in shots] == [spec.truth]
    assert 0.5 <= shots[0].confidence <= 1.0


def test_overhead_after_pause_is_serve_and_in_rally_is_overhead():
    specs = [
        SwingSpec("serve"),
        SwingSpec("groundstroke", "forehand", "topspin"),
        SwingSpec("overhead"),
    ]
    seq, _ = make_rally(specs)
    strokes = [s.stroke for s in analyze_pose(seq, rules_config())]
    assert strokes == ["serve", "groundstroke", "overhead"]


def test_overheads_in_serve_practice_are_serves():
    # Serves every 3 s: each one comes soon after another serve, so it is not a smash.
    seq, _ = make_rally([SwingSpec("overhead")] * 3, interval_s=3.0)
    strokes = [s.stroke for s in analyze_pose(seq, rules_config())]
    assert strokes == ["serve"] * 3
    # Without that rule only the pauses of 4 s or more make serves.
    alone = rules_config().with_overrides(serve_after_serve_s=99.0)
    assert [s.stroke for s in analyze_pose(seq, alone)] == ["serve", "overhead", "overhead"]


def test_serve_practice_mode_keeps_only_overheads_as_serves():
    """With serves_only, other swings (bouncing the ball, walking) are not shots and
    every overhead is a serve, even right after another swing."""
    specs = [
        SwingSpec("groundstroke", "forehand", "slice"),
        SwingSpec("overhead"),
        SwingSpec("groundstroke", "backhand", "slice"),
        SwingSpec("overhead"),
    ]
    seq, times = make_rally(specs, interval_s=3.0)
    cfg = rules_config()
    assert [s.stroke for s in analyze_pose(seq, cfg)] == ["groundstroke", "overhead"] * 2
    shots = analyze_pose(seq, cfg.with_overrides(serves_only=True))
    assert [s.stroke for s in shots] == ["serve", "serve"]
    assert [s.time_s for s in shots] == pytest.approx([times[1], times[3]], abs=0.1)


def test_wrong_handedness_swaps_forehand_and_backhand():
    seq, _ = make_rally([SwingSpec("groundstroke", "forehand", "topspin")], "left", "behind")
    # Told the player is right-handed (and where the camera is), a lefty's
    # forehand looks like a backhand.
    shots = analyze_pose(seq, rules_config(handedness="right", camera_view="behind"))
    assert [s.side for s in shots] == ["backhand"]


def test_missing_frames_are_tolerated():
    seq, times = make_rally(DEMO_RALLY[:4], seed=5)
    kp = seq.keypoints.copy()
    rng = np.random.default_rng(0)
    dropped = rng.choice(seq.num_frames, size=seq.num_frames // 20, replace=False)
    kp[dropped] = np.nan  # 5% of frames lose the whole skeleton
    shots = analyze_pose(PoseSequence(kp, seq.fps, seq.width, seq.height), rules_config())
    report = evaluate(shots, _truth(times, DEMO_RALLY[:4]))
    assert report.recall == 1.0 and report.accuracy == 1.0, report.summary()


def test_idle_player_has_no_swings():
    seq, _ = make_rally([], lead_in_s=10.0, noise_px=2.0)
    assert analyze_pose(seq, rules_config()) == []


def test_labels():
    assert shot_label("groundstroke", "forehand", "topspin") == "正拍上旋"
    assert shot_label("groundstroke", "backhand", "slice") == "反拍切削"
    assert shot_label("groundstroke", "forehand", "lob") == "正拍高吊球"
    assert shot_label("volley", "backhand", None) == "反拍截擊"
    assert shot_label("serve", None, None) == "發球"
    assert shot_label("groundstroke", "backhand", "flat", "en") == "Backhand flat"


def test_evaluation_counts_missed_and_spurious():
    specs = DEMO_RALLY[1:3]
    seq, times = make_rally(specs)
    shots = analyze_pose(seq, rules_config())
    truth = _truth(times, specs)
    truth.append(TruthShot(99.0, "serve"))  # never happened in the video
    report = evaluate(shots[:1], truth)
    assert report.matched == 1 and len(report.missed) == 2
    assert report.recall == pytest.approx(1 / 3)
