"""Tunable settings for swing detection and classification.

Units: positions are measured in *torso lengths* (shoulder-centre to hip-centre
distance in the image), so the thresholds do not depend on how far the player
stands from the camera. Speeds are torso lengths per second. Angles are degrees.

Classification thresholds were fitted on the odd-numbered players of the THETIS
dataset (28 players, indoor, filmed from the front at ~18 fps) and checked on
the even-numbered players; see scripts/thetis.py. The flat/topspin split has no
labelled data behind it yet. Expect to retune on footage from your own camera.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from typing import Literal

Handedness = Literal["right", "left", "auto"]
CameraView = Literal["auto", "behind", "front"]
ViewCorrection = Literal["auto", "on", "off"]
Classifier = Literal["learned", "rules"]


@dataclass(frozen=True)
class AnalysisConfig:
    # --- Player and camera -------------------------------------------------
    # Which arm holds the racket, as the pose model labels it. "auto" picks the
    # arm that moves fastest over the whole video (unreliable for a clip with
    # only two-handed backhands).
    handedness: Handedness = "right"
    # Which side of the image the forehand side is on.
    # "auto": from which side the racket arm's shoulder is on; works for any
    #         camera position and for mirrored video.
    # "behind": camera behind the player. "front": camera faces the player.
    camera_view: CameraView = "auto"

    # Turn the 3D skeleton to a level view square to the player's stance before
    # analysing (see view.py). "auto": only when the camera is well off that
    # view. Needs MediaPipe's 3D landmarks; poses without them are left as they are.
    view_correction: ViewCorrection = "auto"
    view_min_side_on_deg: float = 20.0
    view_min_elev_deg: float = 15.0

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
    # Real strokes, even soft ones, move the hitting wrist faster than this
    # (3D, m/s); bouncing the ball, walking or picking balls up do not. It dropped
    # no labelled stroke, in THETIS (soft volleys reach about 1.8) or real play.
    min_wrist_ms: float = 1.5
    # A swing with a much faster one (3D wrist speed) this close is its
    # preparation or recovery. In real play it dropped 0.6% of strokes.
    wrist_dominance_window_s: float = 1.0
    wrist_dominance_ratio: float = 1.5
    # A slower swing this soon before an overhead one (not itself overhead) is the
    # serve's toss or take-back. On THETIS serves it removed 45% of the extra
    # detections; in real play it dropped another 0.6% of strokes.
    serve_preparation_s: float = 2.0
    # Serve practice: only overhead swings count, and each is a serve. Bouncing
    # the ball, walking and picking balls up move the wrist like a groundstroke.
    serves_only: bool = False
    # Keep only swings that come with the sound of the ball on the strings, when
    # the video has a soundtrack where some swing does (sound.py). Off by
    # default: bouncing the ball on the strings before a serve sounds the same.
    use_sound: bool = False
    # The sound is trusted when at least this share of the faster half of the
    # swings comes with an impact sound.
    sound_min_heard: float = 0.7
    # With sound: a swing this soon before an overhead one whose sound is this
    # much quieter is the ball bounced before a serve, not a stroke.
    serve_bounce_s: float = 5.0
    bounce_quieter_db: float = 8.0
    # Swings that do not send the ball away are not strokes, when the ball is
    # found in the video (ball.py) ...
    use_ball: bool = True
    # ... and seen leaving the racket in at least this share of the faster
    # half of the swings (on 80 SwingVision clips: used in 11, where it
    # dropped 28 swings that hit nothing and 3 real strokes).
    ball_min_seen: float = 0.5
    reversal_speed_ratio: float = 0.2  # swing starts/ends where speed < ratio * peak
    max_backswing_s: float = 0.8
    max_followthrough_s: float = 0.8
    contact_window_s: float = 0.1  # half-width of the window around contact
    overhead_lookback_s: float = 0.25  # peak speed can come just after a high contact

    # --- Classification -----------------------------------------------------
    # "learned": models trained on labelled real play (learned.py; also gives the
    # ball speed); "rules": the hand-set thresholds below, fitted on THETIS.
    classifier: Classifier = "learned"
    # Highest wrist point from just before to just after peak speed.
    overhead_min_height: float = 0.95
    # Forehand if side score >= this. Slightly negative: forehand slices and
    # volleys travel less across the body than drives do.
    side_threshold: float = -0.3
    volley_max_path: float = 1.5  # wrist path length of a compact (volley) swing
    # Slice: "lift" = swing path angle + weight * finish height is low, i.e. the
    # swing goes high-to-low and/or finishes low in front of the body.
    slice_finish_weight: float = 60.0  # degrees per torso length of finish height
    slice_max_lift: float = 29.0
    # Flat vs topspin: not validated (no labelled topspin data yet).
    topspin_min_angle: float = 45.0
    lob_min_angle: float = 65.0
    lob_min_finish_height: float = 1.2
    serve_min_gap_s: float = 4.0  # an overhead after this long a pause is a serve
    # In serve practice the serves come every 3 to 5 s: an overhead this long
    # after a serve is the next serve.
    serve_after_serve_s: float = 2.5

    def with_overrides(self, **overrides: object) -> AnalysisConfig:
        """Return a copy with the given (non-None) fields replaced."""
        known = {f.name for f in fields(self)}
        unknown = set(overrides) - known
        if unknown:
            raise ValueError(f"Unknown config fields: {sorted(unknown)}")
        return replace(self, **{k: v for k, v in overrides.items() if v is not None})
