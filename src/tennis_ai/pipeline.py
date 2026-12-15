"""From a pose sequence to a list of classified, rated shots."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import learned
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
from .swing_speed import MAX_WRIST_MS, ball_speed_kmh, wrist_speed_ms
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
    # Estimated from the swing (learned.py, or swing_speed.py with the rules),
    # not measured on the ball.
    swing_speed_ms: float | None = None
    ball_speed_kmh: float | None = None
    model_inputs: list[float] | None = None  # what the learned models saw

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
class Candidate:
    """A detected swing, classified, before deciding whether it is a stroke."""

    features: SwingFeatures
    wrist_ms: float  # hitting-wrist speed (swing_speed.wrist_speed_ms)
    cls: StrokeClass
    inputs: list[float] | None  # learned.inputs, with the learned classifier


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

    candidates: list[Candidate] = []
    for contact in detect_swings(motion, cfg):
        feats = extract_features(motion, contact, cfg)
        if feats.path_length < cfg.min_swing_path:
            continue
        wrist = wrist_speed_ms(seq, motion.orientation, feats, cfg)
        if cfg.classifier == "learned":
            x = learned.inputs(
                feats, learned.wrists_at_contact(seq, motion.orientation, feats, wrist, cfg)
            )
            candidates.append(Candidate(feats, wrist, learned.classify(x), x))
        else:
            candidates.append(Candidate(feats, wrist, classify_swing(feats, cfg), None))

    # The speed floor is for 3D wrist speeds; without 3D landmarks the speed is
    # estimated from the 2D pose and reads low, so only the comparison applies.
    min_ms = cfg.min_wrist_ms if seq.world is not None else 0.0

    shots: list[Shot] = []
    previous_time: float | None = None
    for cand in real_strokes(candidates, cfg, min_ms):
        feats, wrist, cls = cand.features, cand.wrist_ms, cand.cls
        stroke = cls.stroke
        # An overhead swing after a pause (or at the start) is a serve.
        if stroke == "overhead" and (
            previous_time is None or feats.contact_time_s - previous_time >= cfg.serve_min_gap_s
        ):
            stroke = "serve"
        shot = Shot(len(shots), stroke, cls.side, cls.spin, cls.confidence, feats)
        shot.swing_speed_ms = wrist
        if cand.inputs is not None:
            shot.ball_speed_kmh = learned.ball_speed_kmh(cand.inputs)
            shot.model_inputs = cand.inputs
        else:
            shot.ball_speed_kmh = ball_speed_kmh(stroke, wrist)
        shots.append(shot)
        previous_time = feats.contact_time_s

    _rate_by_motion(shots)
    return Analysis(shots, motion.orientation, shown, view, corrected)


def real_strokes(
    candidates: list[Candidate], cfg: AnalysisConfig, min_ms: float
) -> list[Candidate]:
    """The candidates that are strokes (in time order).

    Dropped: swings slower than min_ms (m/s); those next to a much faster one
    (its preparation or recovery); and slower ones shortly before an overhead
    swing (a serve's toss and take-back).
    """
    speed = [
        min(c.wrist_ms, MAX_WRIST_MS) if math.isfinite(c.wrist_ms) else 0.0 for c in candidates
    ]
    times = [c.features.contact_time_s for c in candidates]

    def outdone(i: int, j: int) -> bool:
        """Is swing i part of swing j rather than a stroke of its own?"""
        dt = times[j] - times[i]
        if (
            abs(dt) <= cfg.wrist_dominance_window_s
            and speed[j] >= cfg.wrist_dominance_ratio * speed[i]
        ):
            return True
        return (
            candidates[j].cls.stroke == "overhead"
            and candidates[i].cls.stroke != "overhead"
            and 0 < dt <= cfg.serve_preparation_s
            and speed[j] >= speed[i]
        )

    return [
        c
        for i, c in enumerate(candidates)
        if speed[i] >= min_ms and not any(j != i and outdone(i, j) for j in range(len(candidates)))
    ]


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
