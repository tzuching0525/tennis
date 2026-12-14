from tennis_ai.rating import rate_shot


def test_out_scores_zero():
    r = rate_shot("groundstroke", bounce_xy=(5.0, 8.0), ball_speed_kmh=120)
    assert r.outcome == "out" and r.score == 0.0


def test_ball_landing_on_own_side_is_out():
    assert rate_shot("groundstroke", bounce_xy=(0.0, -8.0), target_side=1).outcome == "out"


def test_deeper_is_better():
    shallow = rate_shot("groundstroke", bounce_xy=(1.0, 5.0), ball_speed_kmh=100)
    deep = rate_shot("groundstroke", bounce_xy=(1.0, 10.5), ball_speed_kmh=100)
    assert deep.score > shallow.score
    assert any("深" in tip for tip in shallow.tips)


def test_faster_is_better():
    slow = rate_shot("groundstroke", ball_speed_kmh=70)
    fast = rate_shot("groundstroke", ball_speed_kmh=120)
    assert fast.score > slow.score


def test_serve_must_land_in_service_box():
    assert rate_shot("serve", bounce_xy=(1.0, 8.0)).outcome == "out"
    assert rate_shot("serve", bounce_xy=(1.0, 5.5), service_box="right").outcome == "in"


def test_swing_speed_only():
    usual = rate_shot("groundstroke", swing_speed_ratio=1.0)
    assert usual.score is not None and 55 <= usual.score <= 65
    assert usual.outcome == "unknown"
    assert rate_shot("groundstroke", swing_speed_ratio=0.7).tips


def test_nothing_measured():
    r = rate_shot("volley")
    assert r.score is None and r.components == {}
