"""Tunable settings for swing detection and classification.

Units: positions are measured in *torso lengths* (shoulder-centre to hip-centre
distance in the image), so the thresholds do not depend on how far the player
stands from the camera. Speeds are torso lengths per second. Angles are degrees.

The default thresholds come from tennis biomechanics and synthetic swings, not
from labelled footage yet. Expect to retune them once real videos are labelled.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from typing import Literal

Handedness = Literal["right", "left"]
CameraView = Literal["behind", "front"]


@dataclass(frozen=True)
class AnalysisConfig:
    # --- Player and camera -------------------------------------------------
    handedness: Handedness = "right"
    # "behind": camera behind the player (the player faces away from it).
    # "front": camera faces the player (e.g. filmed from the other side of the net).
    camera_view: CameraView = "behind"

    # --- Pose clean-up ------------------------------------------------------
    max_gap_s: float = 0.25  # interpolate missing keypoints over gaps up to this long
    smoothing_window_s: float = 0.15  # Savitzky-Golay window

    # --- Swing detection ----------------------------------------------------
    min_peak_speed: float = 3.0  # wrist speed (torso/s) needed to count as a swing
    min_swing_interval_s: float = 0.8  # two swings cannot be closer than this
    # A smaller peak near a much bigger one is preparation or recovery, not a stroke.
    dominance_window_s: float = 1.3
    dominance_ratio: float = 0.6
    # A peak followed soon by a clearly faster swing the other way is its backswing;
    # one that comes soon after such a swing is the return to the ready position.
    preparation_window_s: float = 1.2
    recovery_window_s: float = 1.0
    preparation_speed_ratio: float = 1.25
    min_swing_path: float = 0.35  # shorter wrist paths are pose jitter, not swings
    reversal_speed_ratio: float = 0.2  # swing starts/ends where speed < ratio * peak
    max_backswing_s: float = 0.8
    max_followthrough_s: float = 0.8
    contact_window_s: float = 0.1  # half-width of the window around contact
    overhead_lookback_s: float = 0.25  # peak speed can come just after a high contact

    # --- Classification -----------------------------------------------------
    overhead_min_height: float = 1.3  # wrist height above torso centre at contact
    volley_max_path: float = 1.3  # wrist path length of a compact (volley) swing
    topspin_min_angle: float = 22.0  # swing path rising at least this steeply
    slice_max_angle: float = -8.0  # swing path descending at least this steeply
    lob_min_angle: float = 58.0
    lob_min_finish_height: float = 1.2
    serve_min_gap_s: float = 4.0  # an overhead after this long a pause is a serve

    @property
    def forehand_sign(self) -> int:
        """+1 if the player's forehand side is image-right, -1 if image-left."""
        dominant = 1 if self.handedness == "right" else -1
        view = 1 if self.camera_view == "behind" else -1
        return dominant * view

    @property
    def view_sign(self) -> int:
        """+1 if the player's own right side appears on the image right."""
        return 1 if self.camera_view == "behind" else -1

    def with_overrides(self, **overrides: object) -> AnalysisConfig:
        """Return a copy with the given (non-None) fields replaced."""
        known = {f.name for f in fields(self)}
        unknown = set(overrides) - known
        if unknown:
            raise ValueError(f"Unknown config fields: {sorted(unknown)}")
        return replace(self, **{k: v for k, v in overrides.items() if v is not None})
