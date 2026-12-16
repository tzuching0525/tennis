from types import SimpleNamespace

import numpy as np
import pytest

from tennis_ai.classify import shot_label
from tennis_ai.config import AnalysisConfig
from tennis_ai.evaluation import TruthShot, evaluate
from tennis_ai.pipeline import IN_PLAY_S, analyze, analyze_pose, in_picture, is_serve, serve_routine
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


def test_an_overhead_soon_after_someone_else_hit_is_no_serve():
    """Counted from the ball: the overhead after a pause is a serve, unless
    someone else sent the ball shortly before (a smash of their lob)."""
    specs = [SwingSpec("serve"), SwingSpec("groundstroke", "forehand", "topspin")]
    seq, _ = make_rally(specs)
    hits = [s.time_s for s in analyze_pose(seq, rules_config())]
    alone = analyze(seq, rules_config(), hits=hits).shots
    assert [s.stroke for s in alone] == ["serve", "groundstroke"]
    lob = hits[0] - IN_PLAY_S / 2
    in_play = analyze(seq, rules_config(), hits=hits, others=[lob]).shots
    assert [s.stroke for s in in_play] == ["overhead", "groundstroke"]
    long_before = analyze(seq, rules_config(), hits=hits, others=[hits[0] - 2 * IN_PLAY_S]).shots
    assert [s.stroke for s in long_before] == ["serve", "groundstroke"]


def test_overheads_in_serve_practice_are_serves():
    # Serves every 3 s: each one comes soon after another serve, so it is not a smash.
    seq, _ = make_rally([SwingSpec("overhead")] * 3, interval_s=3.0)
    strokes = [s.stroke for s in analyze_pose(seq, rules_config())]
    assert strokes == ["serve"] * 3
    # Without that rule only the pauses of 4 s or more make serves.
    alone = rules_config().with_overrides(serve_after_serve_s=99.0)
    assert [s.stroke for s in analyze_pose(seq, alone)] == ["serve", "overhead", "overhead"]


def _swing(t: float, stroke: str, speed: float = 8.0) -> SimpleNamespace:
    """What serve_routine and is_serve look at, of a candidate or a shot."""
    return SimpleNamespace(
        features=SimpleNamespace(contact_time_s=t),
        cls=SimpleNamespace(stroke=stroke),
        time_s=t,
        stroke=stroke,
        swing_speed_ms=speed,
    )


def test_the_routine_before_a_serve_is_not_strokes():
    """Bouncing the ball and getting ready: slower swings leading up to an overhead."""
    cfg = AnalysisConfig()
    swings = [
        _swing(0.0, "groundstroke", 9.0),  # a stroke: faster than half the serve
        _swing(2.0, "groundstroke", 3.0),
        _swing(5.0, "volley", 4.0),
        _swing(7.0, "overhead", 10.0),
        _swing(16.0, "groundstroke", 2.0),  # more than 8 s before the next serve
        _swing(25.0, "overhead", 10.0),
    ]
    speed = [c.swing_speed_ms for c in swings]
    assert serve_routine(swings, speed, cfg) == {1, 2}
    # Going back stops at a faster swing or another overhead.
    assert serve_routine(swings[:4], [3.0, 9.0, 4.0, 10.0], cfg) == {2}
    assert (
        serve_routine(swings[2:4], [4.0, 10.0], cfg.with_overrides(serve_routine_ratio=0.3))
        == set()
    )


def test_slower_swings_do_not_break_the_pause_before_a_serve():
    cfg = AnalysisConfig()
    serve = _swing(0.0, "serve", 10.0)
    landing = _swing(2.0, "groundstroke", 5.0)  # the landing after the serve
    assert is_serve(3.0, 10.0, [serve, landing], cfg)
    assert not is_serve(3.0, 10.0, [serve, _swing(2.0, "groundstroke", 8.0)], cfg)  # a rally
    assert not is_serve(3.0, 10.0, [serve, landing], cfg.with_overrides(serve_pause_ratio=0.0))
    assert is_serve(1.0, float("nan"), [], cfg)


def test_a_player_outside_the_picture_is_not_swinging():
    keypoints = np.full((3, 33, 2), np.nan)
    for frame, x in enumerate((500.0, -100.0, -300.0)):  # hips at x / 1000 of the width
        keypoints[frame, [23, 24]] = [x, 400.0]
    seq = PoseSequence(keypoints, 30.0, 1000, 800)
    cfg = AnalysisConfig()
    assert [in_picture(seq, f, cfg) for f in range(3)] == [True, True, False]
    assert in_picture(PoseSequence(np.full((1, 33, 2), np.nan), 30.0, 1000, 800), 0, cfg)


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


def test_only_one_person_hits_the_ball_at_a_time():
    from tennis_ai.pipeline import one_hit_at_a_time

    def shot(t, ball):
        return SimpleNamespace(time_s=t, ball_seen=ball)

    a = [shot(1.0, True), shot(3.0, None), shot(5.0, False)]
    b = [shot(1.1, False), shot(3.1, None), shot(5.2, True), shot(7.0, None)]
    kept = one_hit_at_a_time([a, b], AnalysisConfig())
    # The ball decides; without it, both stay (speeds of people of different
    # sizes do not tell who hit it).
    assert [s.time_s for s in kept[0]] == [1.0, 3.0]
    assert [s.time_s for s in kept[1]] == [3.1, 5.2, 7.0]
    assert one_hit_at_a_time([a], AnalysisConfig()) == [a]
