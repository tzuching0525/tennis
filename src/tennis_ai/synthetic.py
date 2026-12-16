"""Synthetic pose sequences of tennis swings, for tests and demos.

Each stroke is a set of wrist keyframes in the body frame (x towards the
forehand side, y up, unit = torso length, t relative to contact). They are a
simplified sketch of real swing paths, so they show that the pipeline works
end to end, not that its thresholds suit real players. They are drawn to match
the hand-set rules, not the models learned from real players: analyse them with
``rules_config``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy.interpolate import PchipInterpolator

from .config import AnalysisConfig
from .pose import LANDMARKS, NUM_LANDMARKS, PoseSequence

if TYPE_CHECKING:
    from .ball import BallFrame

Keyframes = list[tuple[float, float, float]]  # (t, x, y)


def rules_config(**settings) -> AnalysisConfig:
    """Settings for analysing synthetic swings: classified by the hand-set rules."""
    return AnalysisConfig(classifier="rules", **settings)


READY = (0.3, -0.2)
OTHER_READY = (-0.15, -0.15)

_GROUNDSTROKES: dict[str, Keyframes] = {
    # Real drives (THETIS) finish around shoulder height or higher; topspin
    # swings rise more steeply than flat ones.
    "topspin": [
        (-0.60, 1.10, 0.10),
        (-0.20, 1.00, -0.85),
        (0.00, 0.55, -0.35),
        (0.12, 0.05, 0.50),
        (0.30, -0.40, 1.15),
        (0.50, -0.45, 1.15),
    ],
    "flat": [
        (-0.60, 1.10, 0.10),
        (-0.20, 1.00, -0.35),
        (0.00, 0.50, -0.25),
        (0.12, -0.20, 0.05),
        (0.30, -0.80, 0.50),
        (0.50, -0.85, 0.50),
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
    handedness: str = "right",
    camera_view: str = "behind",
    fps: float = 30.0,
    interval_s: float = 2.6,
    lead_in_s: float = 2.0,
    serve_pause_s: float = 4.0,
    noise_px: float = 1.5,
    torso_px: float = 90.0,
    drift_px_per_s: float = 25.0,
    mirrored: bool = False,
    seed: int = 0,
) -> tuple[PoseSequence, list[float]]:
    """Build a pose sequence containing the given swings.

    handedness: "right" / "left"; camera_view: "behind" / "front".
    mirrored: flip the image left-right, as some cameras (e.g. Kinect) do. The
    pose model then sees a mirror-image player and labels the arms accordingly.
    Returns the sequence and the contact time (seconds) of each swing.
    A serve gets an extra pause before it, as in a real point.
    """
    if handedness not in ("right", "left") or camera_view not in ("behind", "front"):
        raise ValueError("synthetic data needs an explicit handedness and camera view")
    rng = np.random.default_rng(seed)
    # A person's own right side is on the image right when seen from behind.
    view_sign = 1 if camera_view == "behind" else -1
    forehand_sign = (1 if handedness == "right" else -1) * view_sign

    contact_times: list[float] = []
    t = lead_in_s
    for i, spec in enumerate(swings):
        if spec.stroke == "serve" and i > 0:
            t += serve_pause_s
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
        return center + np.array([x_right * view_sign, -y_up]) * torso_px

    def wrist_px(body: np.ndarray) -> np.ndarray:
        return center + body * np.array([forehand_sign, -1.0]) * torso_px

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

    dom_name, oth_name = ("right", "left") if handedness == "right" else ("left", "right")
    dom_px, oth_px = wrist_px(dom_body), wrist_px(oth_body)
    kp[:, LANDMARKS[f"{dom_name}_wrist"]] = dom_px
    kp[:, LANDMARKS[f"{oth_name}_wrist"]] = oth_px
    kp[:, LANDMARKS[f"{dom_name}_elbow"]] = (dom_px + kp[:, LANDMARKS[f"{dom_name}_shoulder"]]) / 2
    kp[:, LANDMARKS[f"{oth_name}_elbow"]] = (oth_px + kp[:, LANDMARKS[f"{oth_name}_shoulder"]]) / 2

    used = list(LANDMARKS.values())
    kp[:, used] += rng.normal(0.0, noise_px, size=(n, len(used), 2))
    width = 1280
    if mirrored:
        # The image is flipped, and the pose model names the arms by how they look.
        kp[..., 0] = width - kp[..., 0]
        for a, b in _LEFT_RIGHT_PAIRS:
            kp[:, [a, b]] = kp[:, [b, a]]
    return PoseSequence(kp, fps, width, 720), contact_times


_LEFT_RIGHT_PAIRS = [
    (LANDMARKS[f"left_{part}"], LANDMARKS[f"right_{part}"])
    for part in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle")
]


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


def make_soundtrack(
    seconds: float,
    cracks: list[tuple[float, float]] = (),
    thumps: list[tuple[float, float]] = (),
    rate: int = 16000,
    seed: int = 0,
) -> np.ndarray:
    """A made-up soundtrack (mono float32): background hiss with racket cracks
    (short broadband bursts) and ball bounces (low, dull thumps), given as
    (time s, amplitude) pairs."""
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 0.002, int(seconds * rate))
    for t, amp in cracks:
        i, n = int(t * rate), int(0.006 * rate)
        x[i : i + n] += amp * rng.normal(0, 1, n) * np.exp(-np.arange(n) / (0.0015 * rate))
    for t, amp in thumps:
        i, n = int(t * rate), int(0.05 * rate)
        k = np.arange(n)
        x[i : i + n] += amp * np.sin(2 * np.pi * 120 * k / rate) * np.exp(-k / (0.01 * rate))
    return x.astype(np.float32)


def make_ball_frames(
    seq: PoseSequence,
    hits: list[float],
    fps: float = 30.0,
    still: list[tuple[float, float]] = (),
    leave_torso_per_s: float = 12.0,
    tossed: list[float] = (),
    bounced: list[float] = (),
    away: list[float] = (),
) -> list[BallFrame]:
    """Ball candidates as ball.BallFinder reports them, about fps frames a second.

    For each contact time in hits the ball comes down to the racket (a serve's
    toss, a torso length above the right wrist) and leaves it, up and to the
    side; still holds (x, y) pixels of ball-like things that do not move. At
    each time in tossed the ball is sent straight up from the left hand, and
    in bounced straight down from it; at each time in away it leaves the
    right hand slowly, mostly upwards, for 0.4 s: hit away from the camera.
    """
    from .ball import BallFrame, Blob

    def body(c: float) -> tuple[np.ndarray, float]:
        kp = seq.keypoints[min(round(c * seq.fps), seq.num_frames - 1)]
        shoulders = (kp[LANDMARKS["left_shoulder"]] + kp[LANDMARKS["right_shoulder"]]) / 2
        hips = (kp[LANDMARKS["left_hip"]] + kp[LANDMARKS["right_hip"]]) / 2
        return kp, float(np.linalg.norm(shoulders - hips))

    out = []
    for k in range(int(seq.duration_s * fps)):
        t = k / fps
        blobs = [Blob(x, y, 40.0, 1.0) for x, y in still]
        for c in hits:
            dt = t - c
            if not -0.3 <= dt <= 0.3:
                continue
            kp, torso = body(c)
            x, y = kp[LANDMARKS["right_wrist"]] + (0.0, -torso)
            if dt < 0:  # falling from the toss at 5 torso lengths a second
                y += 5.0 * torso * dt
            else:
                step = leave_torso_per_s * torso * dt
                x, y = x + 0.95 * step, y - 0.3 * step
            blobs.append(Blob(float(x), float(y), 40.0, 3.0))
        for c, sign in [(c, -1.0) for c in tossed] + [(c, 1.0) for c in bounced]:
            dt = t - c
            if 0 <= dt <= 0.3:
                kp, torso = body(c)
                x, y = kp[LANDMARKS["left_wrist"]]
                blobs.append(Blob(float(x), float(y + sign * 8.0 * torso * dt), 40.0, 3.0))
        for c in away:
            dt = t - c
            if 0 <= dt <= 0.4:
                kp, torso = body(c)
                x, y = kp[LANDMARKS["right_wrist"]] + (torso * dt, -0.5 * torso - 3 * torso * dt)
                blobs.append(Blob(float(x), float(y), 40.0, 3.0))
        out.append(BallFrame(t, tuple(sorted(blobs, key=lambda b: (b.y, b.x)))))
    return out
