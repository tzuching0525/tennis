"""Score a single shot from 0 to 100.

Each available measurement becomes a 0-100 component; the overall score is
their weighted mean over whichever components were measured. A shot that lands
out scores 0. Today only swing speed is available from pose alone; ball speed,
depth, placement and net clearance plug in once ball tracking exists.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .court import HALF_LENGTH, SERVICE_LINE, SINGLES_HALF_WIDTH, is_in_court, is_in_service_box

WEIGHTS = {
    "ball_speed": 0.30,
    "depth": 0.30,
    "placement": 0.15,
    "net_clearance": 0.15,
    "swing_speed": 0.10,
}

# Ball speed (km/h) that maps to 0 and to 100 points.
SPEED_RANGE: dict[str, tuple[float, float]] = {
    "groundstroke": (50.0, 130.0),
    "volley": (40.0, 110.0),
    "serve": (90.0, 200.0),
    "overhead": (70.0, 160.0),
}

COMPONENT_NAMES_ZH = {
    "ball_speed": "球速",
    "depth": "深度",
    "placement": "落點",
    "net_clearance": "過網高度",
    "swing_speed": "揮拍速度",
}


@dataclass
class ShotRating:
    score: float | None  # 0..100, None when nothing could be measured
    outcome: str  # "in", "out", "unknown"
    components: dict[str, float] = field(default_factory=dict)
    tips: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "score": None if self.score is None else round(self.score, 1),
            "outcome": self.outcome,
            "components": {k: round(v, 1) for k, v in self.components.items()},
            "tips": self.tips,
        }


def _scale(value: float, lo: float, hi: float) -> float:
    return max(0.0, min(100.0, (value - lo) / (hi - lo) * 100.0))


def _net_clearance_score(clearance_m: float, stroke: str) -> float:
    """Best between 0.3 and 1.2 m above the net for drives; lobs are not penalised elsewhere."""
    if clearance_m <= 0:
        return 0.0
    if stroke == "serve":
        return _scale(-clearance_m, -1.0, -0.1)  # lower is better for serves
    if clearance_m < 0.3:
        return 60.0 + clearance_m / 0.3 * 40.0
    if clearance_m <= 1.2:
        return 100.0
    return max(20.0, 100.0 - (clearance_m - 1.2) * 40.0)


def rate_shot(
    stroke: str,
    *,
    ball_speed_kmh: float | None = None,
    bounce_xy: tuple[float, float] | None = None,
    target_side: int = 1,
    service_box: str | None = None,
    net_clearance_m: float | None = None,
    swing_speed_ratio: float | None = None,
    singles: bool = True,
) -> ShotRating:
    """Rate one shot.

    bounce_xy: court metres of the first bounce. target_side: +1 if the shot goes
    to the far half (y > 0), -1 for the near half.
    swing_speed_ratio: this swing's peak wrist speed / the player's usual speed
    for the same stroke.
    """
    comps: dict[str, float] = {}
    tips: list[str] = []
    outcome = "unknown"

    if bounce_xy is not None:
        if stroke == "serve":
            ok = is_in_service_box(bounce_xy, target_side, service_box)
        else:
            ok = is_in_court(bounce_xy, singles) and bounce_xy[1] * target_side > 0
        outcome = "in" if ok else "out"
        if not ok:
            return ShotRating(0.0, "out", {}, ["出界"])
        depth = abs(bounce_xy[1])
        if stroke == "serve":
            comps["depth"] = _scale(depth, SERVICE_LINE - 3.0, SERVICE_LINE - 0.3)
        else:
            comps["depth"] = _scale(depth, SERVICE_LINE - 2.0, HALF_LENGTH - 1.0)
            if depth < SERVICE_LINE:
                tips.append("落點偏淺，試著打深一點（過發球線）")
        comps["placement"] = _scale(abs(bounce_xy[0]), 0.5, SINGLES_HALF_WIDTH - 0.5)

    if ball_speed_kmh is not None:
        lo, hi = SPEED_RANGE.get(stroke, SPEED_RANGE["groundstroke"])
        comps["ball_speed"] = _scale(ball_speed_kmh, lo, hi)

    if net_clearance_m is not None:
        comps["net_clearance"] = _net_clearance_score(net_clearance_m, stroke)
        if net_clearance_m <= 0:
            tips.append("掛網")
        elif net_clearance_m > 2.0 and stroke != "serve":
            tips.append("過網太高，對手容易進攻")

    if swing_speed_ratio is not None:
        # Your usual swing speed scores 60; 30% faster scores 100.
        comps["swing_speed"] = _scale(swing_speed_ratio, 0.55, 1.3)
        if swing_speed_ratio < 0.8:
            tips.append("這拍揮得比平常慢，注意揮拍完整")

    if not comps:
        return ShotRating(None, outcome, {}, tips)
    total_weight = sum(WEIGHTS[k] for k in comps)
    score = sum(WEIGHTS[k] * v for k, v in comps.items()) / total_weight
    return ShotRating(score, outcome, comps, tips)
