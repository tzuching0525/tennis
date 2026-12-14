"""From a pose sequence to a list of classified, rated shots."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .classify import StrokeClass, classify_swing, shot_label
from .config import AnalysisConfig
from .pose import PoseSequence, clean_pose
from .rating import ShotRating, rate_shot
from .swing import (
    Orientation,
    SwingFeatures,
    compute_body_motion,
    detect_swings,
    extract_features,
)
from .swing_speed import ball_speed_kmh, wrist_speed_ms
from .view import View, estimate_view, needs_correction, standard_view


@dataclass
class Shot:
    index: int
    stroke: str
    side: str | None
    spin: str | None
    confidence: float
    features: SwingFeatures
    rating: ShotRating | None = None
    extras: dict = field(default_factory=dict)
    # Estimated from the swing (swing_speed.py), not measured on the ball.
    swing_speed_ms: float | None = None
    ball_speed_kmh: float | None = None

    @property
    def time_s(self) -> float:
        return self.features.contact_time_s

    @property
    def contact_frame(self) -> int:
        return self.features.contact_frame

    def label(self, lang: str = "zh") -> str:
        return shot_label(self.stroke, self.side, self.spin, lang)

    def to_dict(self) -> dict:
        return {
            "index": self.index,
            "time_s": round(self.time_s, 3),
            "contact_frame": self.contact_frame,
            "stroke": self.stroke,
            "side": self.side,
            "spin": self.spin,
            "label_zh": self.label("zh"),
            "label_en": self.label("en"),
            "confidence": round(self.confidence, 3),
            "rating": self.rating.to_dict() if self.rating else None,
            "swing_speed_ms": _round(self.swing_speed_ms, 2),
            "ball_speed_kmh": _round(self.ball_speed_kmh, 0),
            "features": self.features.to_dict(),
            **self.extras,
        }


def _round(x: float | None, digits: int) -> float | None:
    return None if x is None else round(x, digits)


@dataclass
class Analysis:
    shots: list[Shot]
    orientation: Orientation
    pose: PoseSequence  # as filmed, after gap filling and smoothing: for drawing
    view: View | None = None  # camera angle, when the pose has 3D landmarks
    view_corrected: bool = False  # analysed as seen square to the player's stance


def analyze_pose(seq: PoseSequence, cfg: AnalysisConfig | None = None) -> list[Shot]:
    return analyze(seq, cfg).shots


def analyze(seq: PoseSequence, cfg: AnalysisConfig | None = None) -> Analysis:
    """Shots plus what the display needs: the detected orientation and the cleaned pose."""
    cfg = cfg or AnalysisConfig()
    view = estimate_view(seq.world) if cfg.view_correction != "off" else None
    corrected = view is not None and (
        cfg.view_correction == "on"
        or needs_correction(view, cfg.view_min_side_on_deg, cfg.view_min_elev_deg)
    )
    shown = clean_pose(seq, cfg.max_gap_s, cfg.smoothing_window_s)
    if corrected:
        seq = clean_pose(standard_view(seq, view), cfg.max_gap_s, cfg.smoothing_window_s)
    else:
        seq = shown
    motion = compute_body_motion(seq, cfg)

    shots: list[Shot] = []
    previous_time: float | None = None
    for contact in detect_swings(motion, cfg):
        feats = extract_features(motion, contact, cfg)
        if feats.path_length < cfg.min_swing_path:
            continue
        cls: StrokeClass = classify_swing(feats, cfg)
        stroke = cls.stroke
        # An overhead swing after a pause (or at the start) is a serve.
        if stroke == "overhead" and (
            previous_time is None or feats.contact_time_s - previous_time >= cfg.serve_min_gap_s
        ):
            stroke = "serve"
        shot = Shot(len(shots), stroke, cls.side, cls.spin, cls.confidence, feats)
        shot.swing_speed_ms = wrist_speed_ms(seq, motion.orientation, feats, cfg)
        shot.ball_speed_kmh = ball_speed_kmh(stroke, shot.swing_speed_ms)
        shots.append(shot)
        previous_time = feats.contact_time_s

    _rate_by_motion(shots)
    return Analysis(shots, motion.orientation, shown, view, corrected)


def _group_key(shot: Shot) -> str:
    """Shots compared with each other: a slice is naturally slower than a topspin drive."""
    if shot.stroke in ("serve", "overhead"):
        return "overhead"
    return f"{shot.stroke}:{shot.side}:{shot.spin}"


def _rate_by_motion(shots: list[Shot]) -> None:
    """Without ball data the only rating input is swing speed vs the player's own norm
    for the same kind of shot."""
    groups: dict[str, list[float]] = {}
    for s in shots:
        groups.setdefault(_group_key(s), []).append(s.features.peak_speed)
    for s in shots:
        norm = float(np.median(groups[_group_key(s)]))
        ratio = s.features.peak_speed / norm if norm > 0 else None
        s.rating = rate_shot(s.stroke, swing_speed_ratio=ratio)
