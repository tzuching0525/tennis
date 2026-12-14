"""Find swings in a pose sequence and measure them.

Everything is expressed in a body-centred frame so the numbers do not depend on
where the player stands or how far they are from the camera:

* origin: torso centre (mean of both shoulders and both hips)
* unit: torso length (shoulder centre to hip centre)
* x: positive towards the player's *forehand* side
* y: positive upwards
"""

from __future__ import annotations

import math
import warnings
from dataclasses import asdict, dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import find_peaks

from .config import AnalysisConfig
from .pose import PoseSequence


@dataclass
class BodyMotion:
    fps: float
    center: np.ndarray  # (T, 2) torso centre, image pixels
    scale: np.ndarray  # (T,) torso length, pixels
    dominant: np.ndarray  # (T, 2) dominant wrist in the body frame
    other: np.ndarray  # (T, 2) non-dominant wrist in the body frame
    dominant_speed: np.ndarray  # (T,) torso lengths per second
    other_speed: np.ndarray

    @property
    def num_frames(self) -> int:
        return len(self.scale)


@dataclass
class SwingFeatures:
    contact_frame: int
    start_frame: int
    end_frame: int
    contact_time_s: float
    hitting_wrist: str  # "dominant" or "other" (if pose labels were swapped)
    peak_speed: float  # torso lengths / s
    duration_s: float
    path_length: float  # torso lengths travelled from start to end
    x_start: float
    x_contact: float
    x_end: float
    y_start: float
    y_contact: float
    y_end: float
    y_low_before: float  # lowest wrist point between start and contact
    contact_height_max: float  # highest wrist point around contact
    path_angle_deg: float  # >0 low-to-high swing, <0 high-to-low
    contact_angle_deg: float  # direction of wrist motion at contact
    follow_angle_deg: float  # from the low point to the finish

    def to_dict(self) -> dict:
        return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in asdict(self).items()}


def _rolling_nanmedian(x: np.ndarray, window: int) -> np.ndarray:
    window = max(1, min(window, len(x)))
    if window % 2 == 0:
        window -= 1
    if window <= 1:
        return x.copy()
    half = window // 2
    padded = np.pad(x, half, mode="edge")
    windows = sliding_window_view(padded, window)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN windows stay NaN
        return np.nanmedian(windows, axis=1)


def compute_body_motion(seq: PoseSequence, cfg: AnalysisConfig) -> BodyMotion:
    ls, rs = seq.joint("left_shoulder"), seq.joint("right_shoulder")
    lh, rh = seq.joint("left_hip"), seq.joint("right_hip")
    center = (ls + rs + lh + rh) / 4.0
    torso = np.linalg.norm((ls + rs) / 2.0 - (lh + rh) / 2.0, axis=1)
    scale = _rolling_nanmedian(torso, round(seq.fps))

    if cfg.handedness == "right":
        dom_px, oth_px = seq.joint("right_wrist"), seq.joint("left_wrist")
    else:
        dom_px, oth_px = seq.joint("left_wrist"), seq.joint("right_wrist")

    flip = np.array([cfg.forehand_sign, -1.0])

    def to_body(p: np.ndarray) -> np.ndarray:
        return (p - center) / scale[:, None] * flip

    dominant, other = to_body(dom_px), to_body(oth_px)

    def speed(p: np.ndarray) -> np.ndarray:
        if len(p) < 2:
            return np.zeros(len(p))
        return np.linalg.norm(np.gradient(p, axis=0), axis=1) * seq.fps

    return BodyMotion(seq.fps, center, scale, dominant, other, speed(dominant), speed(other))


def _direction_at(motion: BodyMotion, p: int) -> np.ndarray:
    """Unit velocity of the faster wrist at frame p (NaNs if unknown)."""
    use_other = np.nan_to_num(motion.other_speed[p]) > np.nan_to_num(motion.dominant_speed[p])
    wrist = motion.other if use_other else motion.dominant
    lo, hi = max(0, p - 1), min(motion.num_frames - 1, p + 1)
    v = wrist[hi] - wrist[lo]
    norm = float(np.linalg.norm(v))
    if not np.isfinite(norm) or norm == 0:
        return np.array([np.nan, np.nan])
    return v / norm


def detect_swings(motion: BodyMotion, cfg: AnalysisConfig) -> list[int]:
    """Frame indices of swing contact (peak wrist speed), in time order.

    Candidate peaks of wrist speed are dropped when they look like preparation
    or recovery rather than a stroke:
    * a clearly faster swing in the opposite direction follows soon after
      (this peak was its backswing);
    * a clearly faster swing in the opposite direction came just before
      (this peak is the return to the ready position);
    * a much bigger peak is close by.
    """
    fps = motion.fps
    combined = np.nan_to_num(np.fmax(motion.dominant_speed, motion.other_speed), nan=0.0)
    distance = max(1, round(cfg.min_swing_interval_s * fps))
    peaks, _ = find_peaks(combined, height=cfg.min_peak_speed, distance=distance)
    if len(peaks) == 0:
        return []
    heights = combined[peaks]
    directions = [_direction_at(motion, int(p)) for p in peaks]

    prep_window = round(cfg.preparation_window_s * fps)
    recovery_window = round(cfg.recovery_window_s * fps)

    def faster_reverse_swing(i: int, j: int) -> bool:
        reverses = directions[i][0] * directions[j][0] < 0
        return reverses and heights[j] >= cfg.preparation_speed_ratio * heights[i]

    def preparation(i: int) -> bool:
        return any(
            faster_reverse_swing(i, j)
            for j in range(i + 1, len(peaks))
            if peaks[j] - peaks[i] <= prep_window
        )

    def recovery(i: int) -> bool:
        return any(
            faster_reverse_swing(i, j) for j in range(i) if peaks[i] - peaks[j] <= recovery_window
        )

    candidates = [i for i in range(len(peaks)) if not (preparation(i) or recovery(i))]
    if not candidates:
        return []
    kept_peaks, kept_heights = peaks[candidates], heights[candidates]
    window = round(cfg.dominance_window_s * fps)
    return [
        int(p)
        for p, h in zip(kept_peaks, kept_heights, strict=True)
        if h >= cfg.dominance_ratio * kept_heights[np.abs(kept_peaks - p) <= window].max()
    ]


def _angle(dy: float, dx: float) -> float:
    return math.degrees(math.atan2(dy, abs(dx)))


def extract_features(motion: BodyMotion, contact: int, cfg: AnalysisConfig) -> SwingFeatures:
    fps = motion.fps
    n = motion.num_frames

    # Track the wrist that actually swung (pose models sometimes swap left/right labels).
    dom_peak = np.nan_to_num(motion.dominant_speed[contact])
    oth_peak = np.nan_to_num(motion.other_speed[contact])
    use_other = oth_peak > 1.3 * dom_peak
    wrist = motion.other if use_other else motion.dominant
    speed = np.nan_to_num(motion.other_speed if use_other else motion.dominant_speed)
    peak = float(speed[contact])

    threshold = cfg.reversal_speed_ratio * peak
    lo = max(0, contact - round(cfg.max_backswing_s * fps))
    hi = min(n - 1, contact + round(cfg.max_followthrough_s * fps))

    start = lo
    for i in range(contact - 1, lo - 1, -1):
        if speed[i] < threshold:
            start = i
            break
    end = hi
    for i in range(contact + 1, hi + 1):
        if speed[i] < threshold:
            end = i
            break

    seg = wrist[start : end + 1]
    steps = np.linalg.norm(np.diff(seg, axis=0), axis=1)
    path_length = float(np.nansum(steps))

    k = max(1, round(cfg.contact_window_s * fps))
    a, b = max(start, contact - k), min(end, contact + k)
    lookback = max(k, round(cfg.overhead_lookback_s * fps))
    window = wrist[max(0, contact - lookback) : min(n, contact + k + 1)]

    before = wrist[start : contact + 1, 1]
    low_idx = start + int(np.nanargmin(before)) if np.isfinite(before).any() else contact

    xs, ys = wrist[:, 0], wrist[:, 1]
    contact_angle = _angle(ys[b] - ys[a], xs[b] - xs[a])
    follow_angle = _angle(ys[end] - ys[low_idx], xs[end] - xs[low_idx])

    return SwingFeatures(
        contact_frame=contact,
        start_frame=start,
        end_frame=end,
        contact_time_s=contact / fps,
        hitting_wrist="other" if use_other else "dominant",
        peak_speed=peak,
        duration_s=(end - start) / fps,
        path_length=path_length,
        x_start=float(xs[start]),
        x_contact=float(xs[contact]),
        x_end=float(xs[end]),
        y_start=float(ys[start]),
        y_contact=float(ys[contact]),
        y_end=float(ys[end]),
        y_low_before=float(ys[low_idx]),
        contact_height_max=float(np.nanmax(window[:, 1])),
        path_angle_deg=(contact_angle + follow_angle) / 2.0,
        contact_angle_deg=contact_angle,
        follow_angle_deg=follow_angle,
    )
