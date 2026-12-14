import numpy as np
import pytest

from tennis_ai.classify import shot_label
from tennis_ai.config import AnalysisConfig
from tennis_ai.evaluation import TruthShot, evaluate
from tennis_ai.pipeline import analyze_pose
from tennis_ai.pose import PoseSequence
from tennis_ai.synthetic import DEMO_RALLY, SwingSpec, make_rally


def _truth(times, specs):
    return [TruthShot(t, *s.truth) for t, s in zip(times, specs, strict=True)]


@pytest.mark.parametrize("hand", ["right", "left"])
@pytest.mark.parametrize("view", ["behind", "front"])
@pytest.mark.parametrize("fps", [30.0, 60.0])
def test_demo_rally_fully_classified(hand, view, fps):
    cfg = AnalysisConfig(handedness=hand, camera_view=view)
    seq, times = make_rally(DEMO_RALLY, cfg, fps=fps, seed=3)
    shots = analyze_pose(seq, cfg)
    report = evaluate(shots, _truth(times, DEMO_RALLY))
    assert report.recall == 1.0, report.summary()
    assert report.precision == 1.0, report.summary()
    assert report.accuracy == 1.0, report.summary()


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
    cfg = AnalysisConfig()
    seq, _ = make_rally([spec], cfg)
    shots = analyze_pose(seq, cfg)
    assert [(s.stroke, s.side, s.spin) for s in shots] == [spec.truth]
    assert 0.5 <= shots[0].confidence <= 1.0


def test_overhead_after_pause_is_serve_and_in_rally_is_overhead():
    cfg = AnalysisConfig()
    specs = [
        SwingSpec("serve"),
        SwingSpec("groundstroke", "forehand", "topspin"),
        SwingSpec("overhead"),
    ]
    seq, _ = make_rally(specs, cfg)
    assert [s.stroke for s in analyze_pose(seq, cfg)] == ["serve", "groundstroke", "overhead"]


def test_wrong_handedness_swaps_forehand_and_backhand():
    lefty = AnalysisConfig(handedness="left")
    seq, _ = make_rally([SwingSpec("groundstroke", "forehand", "topspin")], lefty)
    # Analysed as a right-hander, the lefty's forehand looks like a backhand.
    shots = analyze_pose(seq, AnalysisConfig(handedness="right"))
    assert [s.side for s in shots] == ["backhand"]


def test_missing_frames_are_tolerated():
    cfg = AnalysisConfig()
    seq, times = make_rally(DEMO_RALLY[:4], cfg, seed=5)
    kp = seq.keypoints.copy()
    rng = np.random.default_rng(0)
    dropped = rng.choice(seq.num_frames, size=seq.num_frames // 20, replace=False)
    kp[dropped] = np.nan  # 5% of frames lose the whole skeleton
    shots = analyze_pose(PoseSequence(kp, seq.fps, seq.width, seq.height), cfg)
    report = evaluate(shots, _truth(times, DEMO_RALLY[:4]))
    assert report.recall == 1.0 and report.accuracy == 1.0, report.summary()


def test_idle_player_has_no_swings():
    cfg = AnalysisConfig()
    seq, _ = make_rally([], cfg, lead_in_s=10.0, noise_px=2.0)
    assert analyze_pose(seq, cfg) == []


def test_labels():
    assert shot_label("groundstroke", "forehand", "topspin") == "正拍上旋"
    assert shot_label("groundstroke", "backhand", "slice") == "反拍切削"
    assert shot_label("groundstroke", "forehand", "lob") == "正拍高吊球"
    assert shot_label("volley", "backhand", None) == "反拍截擊"
    assert shot_label("serve", None, None) == "發球"
    assert shot_label("groundstroke", "backhand", "flat", "en") == "Backhand flat"


def test_evaluation_counts_missed_and_spurious():
    cfg = AnalysisConfig()
    specs = DEMO_RALLY[1:3]
    seq, times = make_rally(specs, cfg)
    shots = analyze_pose(seq, cfg)
    truth = _truth(times, specs)
    truth.append(TruthShot(99.0, "serve"))  # never happened in the video
    report = evaluate(shots[:1], truth)
    assert report.matched == 1 and len(report.missed) == 2
    assert report.recall == pytest.approx(1 / 3)
