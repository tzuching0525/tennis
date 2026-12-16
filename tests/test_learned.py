import math
from types import SimpleNamespace

import numpy as np
import pytest

from tennis_ai import learned
from tennis_ai.classify import StrokeClass
from tennis_ai.config import AnalysisConfig
from tennis_ai.pipeline import Candidate, analyze, real_strokes
from tennis_ai.pose import LANDMARKS, NUM_LANDMARKS
from tennis_ai.synthetic import DEMO_RALLY, make_rally

UNKNOWN = [math.nan] * len(learned.INPUTS)


def test_model_file_matches_the_inputs():
    m = learned.model()
    assert m["inputs"] == list(learned.INPUTS)
    for name in ("kind", "side", "slice"):
        part = m[name]
        for net in part.get("nets", [part]):
            if "W1" in net:  # a network: inputs -> hidden -> classes
                assert len(net["W1"]) == len(net["b1"]) == len(net["W2"][0])
                assert all(len(row) == len(part["use"]) for row in net["W1"])
                assert len(net["W2"]) == len(net["b2"]) == len(part["classes"])
            else:
                assert len(net["W"]) == len(net["b"]) == len(part["classes"])
                assert all(len(row) == len(part["use"]) for row in net["W"])
    for name in ("kind", "side", "slice", "speed"):
        part = m[name]
        assert len(part["mu"]) == len(part["sd"]) == len(part["use"])
        assert all(0 <= i < len(learned.INPUTS) for i in part["use"])
        assert all(sd > 0 for sd in part["sd"])
    assert m["kind"]["classes"] == ["groundstroke", "volley", "overhead"]
    assert 0 < m["kind"]["volley_threshold"] < 1
    # Only the stroke type sees where the player is and when the opponent hit.
    context = {learned.INPUTS.index(name) for name in learned.CONTEXT_INPUTS}
    assert context <= set(m["kind"]["use"])
    assert not any(context & set(m[name]["use"]) for name in ("side", "slice", "speed"))
    assert m["slice"]["classes"] == ["drive", "slice"] and 0.5 <= m["slice"]["threshold"] < 1


def test_phone_copy_is_up_to_date():
    # Regenerate with: python -m tennis_ai.learned
    assert learned.PHONE_COPY.read_text(encoding="utf-8") == learned.phone_copy()


def test_unknown_inputs_still_give_an_answer():
    for name in ("kind", "side", "slice"):
        p = learned.probabilities(name, UNKNOWN)
        assert sum(p.values()) == pytest.approx(1.0)
    cls = learned.classify(UNKNOWN)
    assert 0 < cls.confidence <= 1
    speed = learned.ball_speed_kmh(UNKNOWN)
    m = learned.model()["speed"]
    assert m["min"] <= speed <= m["max"]


def test_speed_stays_in_range_for_extreme_swings():
    m = learned.model()["speed"]
    for v in (-1e6, 1e6):
        assert m["min"] <= learned.ball_speed_kmh([v] * len(learned.INPUTS)) <= m["max"]


def test_synthetic_rally_through_the_learned_models():
    seq, times = make_rally(DEMO_RALLY)
    result = analyze(seq, AnalysisConfig())
    assert [round(s.time_s) for s in result.shots] == [round(t) for t in times]
    assert result.shots[0].stroke == "serve"
    m = learned.model()["speed"]
    for shot in result.shots:
        assert len(shot.model_inputs) == len(learned.INPUTS)
        assert m["min"] <= shot.ball_speed_kmh <= m["max"]
        assert shot.spin != "flat"  # the motion does not tell flat from topspin
        cls = learned.classify(shot.model_inputs)
        assert (shot.side, shot.spin, shot.confidence) == (cls.side, cls.spin, cls.confidence)
        reasons = learned.explain(shot.model_inputs, AnalysisConfig())
        assert reasons[0].startswith("擊球類型") and reasons[-1].startswith("球速")
        assert ("正反拍" in reasons[1]) == (shot.side is not None)


def _candidates(*swings):
    """(contact time, wrist speed, stroke) -> pipeline candidates."""
    return [
        Candidate(SimpleNamespace(contact_time_s=t), w, StrokeClass(stroke, None, None, 1.0), None)
        for t, w, stroke in swings
    ]


def _kept(swings, min_ms):
    return [c.features.contact_time_s for c in real_strokes(swings, AnalysisConfig(), min_ms)]


def test_real_strokes_drop_slow_motions_and_preparation():
    swings = _candidates(
        (1.0, 1.0, "groundstroke"),  # bouncing the ball: too slow
        (5.0, 2.4, "volley"),  # a soft volley on its own
        (8.0, 3.0, "groundstroke"),  # the take-back, just before
        (8.6, 9.0, "groundstroke"),  # a drive
        (12.0, 40.0, "groundstroke"),  # a pose glitch counts as the speed cap, not as 40 m/s
        (12.8, 10.0, "groundstroke"),  # so the stroke next to it is kept
        (16.0, math.nan, "groundstroke"),  # unknown speed: not a stroke
    )
    assert _kept(swings, 1.5) == [5.0, 8.6, 12.0, 12.8]
    # Without the floor (no 3D) only the comparison with neighbours applies.
    assert _kept(swings, 0.0) == [1.0, 5.0, 8.6, 12.0, 12.8, 16.0]


def test_toss_and_take_back_before_a_serve_are_not_strokes():
    swings = _candidates(
        (2.0, 4.0, "volley"),  # the toss arm going up, 1.6 s before contact
        (2.8, 5.0, "groundstroke"),  # the racket dropping behind the back
        (3.6, 7.0, "overhead"),  # the serve
        (6.0, 6.0, "groundstroke"),  # the next shot, 2.4 s later
        (8.0, 5.0, "groundstroke"),  # a drive, then
        (9.5, 4.0, "overhead"),  # a slower smash 1.5 s later: both are strokes
    )
    assert _kept(swings, 1.5) == [3.6, 6.0, 8.0, 9.5]


def _standing(n=60, hip_y=600.0, torso=100.0):
    """A pose with the hips at hip_y (pixels) and the given torso length."""
    kp = np.full((n, NUM_LANDMARKS, 2), np.nan)
    for side in ("left", "right"):
        kp[:, LANDMARKS[f"{side}_hip"]] = (300.0, hip_y)
        kp[:, LANDMARKS[f"{side}_shoulder"]] = (300.0, hip_y - torso)
    return kp


def test_where_the_player_is_from_where_they_usually_stand():
    kp = _standing(90)
    kp[60:] = _standing(30, hip_y=450.0, torso=80.0)  # up at the net: higher, smaller
    usual = learned.usual_place(kp)
    assert (usual.hip_y, usual.torso) == (600.0, 100.0)
    up, smaller = learned.toward_net(kp, 75, 30.0, usual)
    assert up == pytest.approx(1.5) and smaller == pytest.approx(math.log(100 / 80))
    assert learned.toward_net(kp, 10, 30.0, usual) == (0.0, 0.0)
    assert all(math.isnan(v) for v in learned.toward_net(kp, 10, 30.0, None))
    assert learned.usual_place(_standing(learned.USUAL_MIN_FRAMES - 1)) is None


def test_time_since_the_opponents_shot():
    assert learned.since_opponent(5.0, [], [2.0, 4.2]) == pytest.approx(0.8)
    assert math.isnan(learned.since_opponent(5.0, [], []))
    assert math.isnan(learned.since_opponent(9.0, [], [4.2]))  # too long ago
    assert math.isnan(learned.since_opponent(5.0, [3.0], [2.0]))  # they hit it since
    # Their hit a moment ago is this very shot (seen twice), not one since.
    assert learned.since_opponent(5.0, [4.5], [2.0]) == pytest.approx(3.0)


def test_far_side_players_are_the_much_smaller_ones():
    # Each measured where they usually stand: the partner at the net is
    # smaller there most of the time, but not at the baseline.
    partner = _standing(90, torso=63.0)
    partner[:60] = _standing(60, hip_y=450.0, torso=30.0)
    usual = [learned.usual_place(kp) for kp in (_standing(torso=100.0), partner)]
    far = learned.usual_place(_standing(torso=35.0))
    assert learned.far_side([*usual, far]) == [False, False, True]
    assert learned.far_side([far]) == [False]
    assert learned.far_side([None, far]) == [False, False]


def test_a_quick_reply_up_at_the_net_reads_as_a_volley():
    seq, _ = make_rally(DEMO_RALLY)
    x = analyze(seq, AnalysisConfig()).shots[1].model_inputs
    k = len(learned.CONTEXT_INPUTS)
    back = learned.probabilities("kind", x[:-k] + [0.0, 0.0, 2.0])["volley"]
    net = learned.probabilities("kind", x[:-k] + [2.0, 0.4, 0.8])["volley"]
    assert net > back
