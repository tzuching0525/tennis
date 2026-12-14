"""Synthetic pose sequences of tennis swings, for tests and demos.

Each stroke is a set of wrist keyframes in the body frame (x towards the
forehand side, y up, unit = torso length, t relative to contact). They are a
simplified sketch of real swing paths, so they show that the pipeline works
end to end, not that its thresholds suit real players.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import PchipInterpolator

from .config import AnalysisConfig
from .pose import LANDMARKS, NUM_LANDMARKS, PoseSequence

Keyframes = list[tuple[float, float, float]]  # (t, x, y)

READY = (0.3, -0.2)
OTHER_READY = (-0.15, -0.15)

_GROUNDSTROKES: dict[str, Keyframes] = {
    "topspin": [
        (-0.60, 1.10, 0.10),
        (-0.20, 1.00, -0.80),
        (0.00, 0.50, -0.35),
        (0.12, -0.10, 0.40),
        (0.30, -0.60, 1.00),
        (0.50, -0.65, 1.00),
    ],
    "flat": [
        (-0.60, 1.10, 0.10),
        (-0.20, 1.00, -0.35),
        (0.00, 0.50, -0.30),
        (0.12, -0.20, -0.15),
        (0.30, -0.80, 0.05),
        (0.50, -0.85, 0.05),
    ],
    "slice": [
        (-0.60, 1.00, 0.70),
        (-0.20, 0.90, 0.45),
        (0.00, 0.50, -0.10),
        (0.12, -0.05, -0.45),
        (0.30, -0.40, -0.55),
        (0.50, -0.45, -0.55),
    ],
    "lob": [
        (-0.60, 1.00, 0.00),
        (-0.20, 0.90, -0.90),
        (0.00, 0.60, -0.40),
        (0.12, 0.35, 0.50),
        (0.35, 0.10, 1.50),
        (0.55, 0.05, 1.50),
    ],
}

_VOLLEY: Keyframes = [
    (-0.15, 0.75, 0.25),
    (0.00, 0.40, 0.05),
    (0.10, 0.15, -0.05),
    (0.40, 0.15, -0.05),
]

_OVERHEAD: Keyframes = [
    (-1.30, 0.70, -0.60),
    (-0.70, 0.90, 0.90),
    (-0.12, 0.60, 0.80),
    (0.00, 0.30, 1.90),
    (0.15, -0.20, 0.90),
    (0.35, -0.60, -0.50),
    (0.55, -0.60, -0.50),
]

# Ball toss with the other hand before a serve.
_TOSS: Keyframes = [
    (-1.30, -0.30, -0.20),
    (-0.70, -0.10, 1.80),
    (-0.30, -0.10, 1.70),
    (0.10, -0.20, 0.00),
]


@dataclass(frozen=True)
class SwingSpec:
    stroke: str  # "serve", "overhead", "groundstroke", "volley"
    side: str | None = None  # "forehand", "backhand"
    spin: str | None = None  # "topspin", "flat", "slice", "lob"

    @property
    def truth(self) -> tuple[str, str | None, str | None]:
        return (self.stroke, self.side, self.spin)


def _swing_keyframes(spec: SwingSpec) -> tuple[Keyframes, Keyframes | None]:
    """(dominant wrist keyframes, other wrist keyframes or None for 'stay at ready')."""
    if spec.stroke in ("serve", "overhead"):
        return _OVERHEAD, (_TOSS if spec.stroke == "serve" else None)
    frames = _VOLLEY if spec.stroke == "volley" else _GROUNDSTROKES[spec.spin or "flat"]
    if spec.side == "backhand":
        mirrored = [(t, -x, y) for t, x, y in frames]
        two_handed = [(t, x + 0.08, y - 0.12) for t, x, y in mirrored]  # other hand on the grip
        return mirrored, two_handed
    return frames, None


def _join_with_rest(
    segments: list[Keyframes], rest: tuple[float, float], duration: float, ramp: float = 0.8
) -> Keyframes:
    """Join absolute-time keyframe segments, resting at `rest` between them.

    The hand takes `ramp` seconds to leave and return to rest, or meets rest
    half way when two segments are closer than that.
    """
    keys: Keyframes = [(0.0, *rest)]
    prev_end = 0.0
    for seg in sorted(segments, key=lambda s: s[0][0]):
        start, end = seg[0][0], seg[-1][0]
        gap = start - prev_end
        if gap >= 2 * ramp:
            keys += [(prev_end + ramp, *rest), (start - ramp, *rest)]
        elif gap >= 0.3:
            keys.append((prev_end + gap / 2, *rest))
        keys += seg
        prev_end = end
    keys.append((max(prev_end + ramp, duration), *rest))
    return keys


def _track(keys: Keyframes, times: np.ndarray) -> np.ndarray:
    keys = sorted(keys)
    t = np.array([k[0] for k in keys])
    xy = np.array([[k[1], k[2]] for k in keys])
    _, unique = np.unique(t, return_index=True)
    return PchipInterpolator(t[unique], xy[unique], axis=0)(times)


def make_rally(
    swings: list[SwingSpec],
    cfg: AnalysisConfig | None = None,
    fps: float = 30.0,
    interval_s: float = 2.6,
    lead_in_s: float = 2.0,
    noise_px: float = 1.5,
    torso_px: float = 90.0,
    drift_px_per_s: float = 25.0,
    seed: int = 0,
) -> tuple[PoseSequence, list[float]]:
    """Build a pose sequence containing the given swings.

    Returns the sequence and the contact time (seconds) of each swing.
    A serve gets an extra pause before it, as in a real point.
    """
    cfg = cfg or AnalysisConfig()
    rng = np.random.default_rng(seed)

    contact_times: list[float] = []
    t = lead_in_s
    for i, spec in enumerate(swings):
        if spec.stroke == "serve" and i > 0:
            t += cfg.serve_min_gap_s
        contact_times.append(t)
        t += interval_s
    duration = t + 1.0
    n = int(round(duration * fps))
    times = np.arange(n) / fps

    dom_segments: list[Keyframes] = []
    oth_segments: list[Keyframes] = []
    for spec, tc in zip(swings, contact_times, strict=True):
        dom, oth = _swing_keyframes(spec)
        dom_segments.append([(tc + dt, x, y) for dt, x, y in dom])
        if oth is not None:
            oth_segments.append([(tc + dt, x, y) for dt, x, y in oth])
    # Unhurried take-back and recovery: much slower than the forward swing.
    dom_body = _track(_join_with_rest(dom_segments, READY, duration), times)
    oth_body = _track(_join_with_rest(oth_segments, OTHER_READY, duration), times)

    # Torso centre wanders slowly (player moving between shots).
    cx = 640.0 + drift_px_per_s * 2.0 * np.sin(times / 2.0)
    cy = np.full(n, 420.0)
    center = np.stack([cx, cy], axis=1)

    def body_point(x_right: float, y_up: float) -> np.ndarray:
        """A fixed body point, x towards the player's own right side."""
        return center + np.array([x_right * cfg.view_sign, -y_up]) * torso_px

    def wrist_px(body: np.ndarray) -> np.ndarray:
        return center + body * np.array([cfg.forehand_sign, -1.0]) * torso_px

    kp = np.full((n, NUM_LANDMARKS, 2), np.nan)
    fixed = {
        "nose": (0.0, 0.95),
        "right_shoulder": (0.4, 0.5),
        "left_shoulder": (-0.4, 0.5),
        "right_hip": (0.25, -0.5),
        "left_hip": (-0.25, -0.5),
        "right_knee": (0.28, -1.4),
        "left_knee": (-0.28, -1.4),
        "right_ankle": (0.3, -2.3),
        "left_ankle": (-0.3, -2.3),
    }
    for name, (xr, yu) in fixed.items():
        kp[:, LANDMARKS[name]] = body_point(xr, yu)

    dom_name, oth_name = ("right", "left") if cfg.handedness == "right" else ("left", "right")
    dom_px, oth_px = wrist_px(dom_body), wrist_px(oth_body)
    kp[:, LANDMARKS[f"{dom_name}_wrist"]] = dom_px
    kp[:, LANDMARKS[f"{oth_name}_wrist"]] = oth_px
    kp[:, LANDMARKS[f"{dom_name}_elbow"]] = (dom_px + kp[:, LANDMARKS[f"{dom_name}_shoulder"]]) / 2
    kp[:, LANDMARKS[f"{oth_name}_elbow"]] = (oth_px + kp[:, LANDMARKS[f"{oth_name}_shoulder"]]) / 2

    used = list(LANDMARKS.values())
    kp[:, used] += rng.normal(0.0, noise_px, size=(n, len(used), 2))
    return PoseSequence(kp, fps, 1280, 720), contact_times


DEMO_RALLY: list[SwingSpec] = [
    SwingSpec("serve"),
    SwingSpec("groundstroke", "forehand", "topspin"),
    SwingSpec("groundstroke", "backhand", "topspin"),
    SwingSpec("groundstroke", "forehand", "flat"),
    SwingSpec("groundstroke", "backhand", "slice"),
    SwingSpec("groundstroke", "forehand", "slice"),
    SwingSpec("volley", "forehand"),
    SwingSpec("volley", "backhand"),
    SwingSpec("overhead"),
    SwingSpec("groundstroke", "forehand", "lob"),
    SwingSpec("serve"),
    SwingSpec("groundstroke", "backhand", "flat"),
]
