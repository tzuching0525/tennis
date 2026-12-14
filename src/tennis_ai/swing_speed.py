"""Ball speed estimated from the swing, for when the ball itself is not tracked.

A rough figure. The wrist's speed at contact (metres per second, from
MediaPipe's 3D landmarks, which do not depend on the camera angle or
distance) is multiplied by a factor per kind of stroke:

    racket-head speed / wrist speed  x  ball speed / racket-head speed

with both ratios taken from biomechanics studies of club and tour players
(about 3 and 1.1 for groundstrokes, 3.5 and 1.4 for serves). Nothing here has
been checked against a radar gun: expect it to be off by a quarter or more,
and lower at low frame rates, which miss the fastest instant of the swing.
`scale` lets a player correct it with one shot of known speed. Ball tracking
with a calibrated court measures the real speed (ball_speed.py).
"""

from __future__ import annotations

import numpy as np

from .config import AnalysisConfig
from .pose import LANDMARKS, PoseSequence
from .swing import Orientation, SwingFeatures

# Ball speed per wrist speed, by stroke.
BALL_PER_WRIST: dict[str, float] = {
    "groundstroke": 3.3,
    "serve": 4.9,
    "overhead": 4.5,
    "volley": 2.5,
}
# MediaPipe's torso length in metres (THETIS median, 0.49): for poses without
# 3D landmarks, whose speeds are in torso lengths per second.
TORSO_M = 0.49
# Faster than the wrist of a top professional's serve: a pose glitch, not a swing.
MAX_WRIST_MS = 14.0


def wrist_speed_ms(
    pose: PoseSequence,
    orientation: Orientation,
    features: SwingFeatures,
    cfg: AnalysisConfig,
) -> float:
    """Peak speed of the hitting wrist around contact, in metres per second.

    pose: after clean_pose. Relative to the hips (the 3D landmarks are centred
    there), so running to the ball does not count.
    """
    arm = orientation.racket_arm
    if features.hitting_wrist == "other":
        arm = "left" if arm == "right" else "right"
    if pose.world is not None:
        wrist = pose.world[:, LANDMARKS[f"{arm}_wrist"]]
        if len(wrist) > 1:
            speed = np.linalg.norm(np.gradient(wrist, axis=0), axis=1) * pose.fps
            k = max(1, round(cfg.contact_window_s * pose.fps))
            c = features.contact_frame
            near = speed[max(0, c - k) : c + k + 1]
            if np.isfinite(near).any():
                return float(np.nanmax(near))
    return features.peak_speed * TORSO_M


def ball_speed_kmh(stroke: str, wrist_ms: float, scale: float = 1.0) -> float | None:
    factor = BALL_PER_WRIST.get(stroke)
    if factor is None or not np.isfinite(wrist_ms) or wrist_ms > MAX_WRIST_MS:
        return None
    return wrist_ms * factor * 3.6 * scale
