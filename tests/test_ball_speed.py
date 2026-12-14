import math

import pytest

from tennis_ai.ball_speed import (
    SPIN_LIFT,
    estimate_shot_speed,
    estimate_speed,
    fly,
    fly_until_ground,
)


def test_no_drag_matches_projectile_formula():
    from tennis_ai.ball_speed import BallParams

    vacuum = BallParams(drag_coefficient=0.0)
    end = fly(20.0, 3.0, 1.0, 0.5, params=vacuum)
    assert end[0] == pytest.approx(10.0, abs=1e-6)
    assert end[1] == pytest.approx(1.0 + 3.0 * 0.5 - 0.5 * 9.81 * 0.25, abs=1e-6)


def test_drag_slows_the_ball():
    end = fly(30.0, 0.0, 1.0, 0.5)
    assert end[2] < 30.0 * 0.9


def test_topspin_dips_faster_than_slice():
    t_top, d_top = fly_until_ground(30.0, 6.0, 1.0, SPIN_LIFT["topspin"])
    t_slice, d_slice = fly_until_ground(30.0, 6.0, 1.0, SPIN_LIFT["slice"])
    assert d_top < d_slice and t_top < t_slice


@pytest.mark.parametrize(
    ("speed_kmh", "angle", "height", "spin"),
    [
        (110.0, 6.0, 1.0, "topspin"),
        (90.0, 3.0, 0.9, "flat"),
        (70.0, 4.0, 1.0, "slice"),
        (180.0, -5.0, 2.7, "flat"),  # serve
        (60.0, 30.0, 1.0, "lob"),
    ],
)
def test_recovers_launch_speed(speed_kmh, angle, height, spin):
    t, d = fly_until_ground(speed_kmh / 3.6, angle, height, SPIN_LIFT[spin])
    est = estimate_speed(d, t, height, spin)
    assert est.launch_kmh == pytest.approx(speed_kmh, rel=0.005)
    assert est.launch_angle_deg == pytest.approx(angle, abs=0.1)
    assert est.bounce_kmh < est.launch_kmh


def test_frame_uncertainty_brackets_the_estimate():
    t, d = fly_until_ground(30.0, 5.0, 1.0)
    est = estimate_speed(d, t, 1.0, fps=30)
    assert est.low_kmh < est.launch_kmh < est.high_kmh


def test_shot_speed_from_court_points():
    t, d = fly_until_ground(28.0, 7.0, 1.0)
    hit, bounce = (1.0, -11.0), (1.0 + d * math.sin(0.2), -11.0 + d * math.cos(0.2))
    est = estimate_shot_speed(hit, bounce, 3.0, 3.0 + t)
    assert est.launch_kmh == pytest.approx(28.0 * 3.6, rel=0.005)


def test_impossible_input_raises():
    with pytest.raises(ValueError):
        estimate_speed(-5.0, 1.0)
