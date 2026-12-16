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
    # Off: in tennis the camera angle MediaPipe's 3D landmarks give is often
    # wrong (a side-on stance filmed from behind reads as a side view, 60°),
    # and turning the skeleton then swapped forehand and backhand; the learned
    # models do better without it (held-out real play: side 72% vs 69%).
    view_correction: ViewCorrection = "off"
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
    # The routine before a serve (bouncing the ball, the toss, getting ready):
    # swings at most this share as fast (3D wrist speed) as an overhead swing,
    # in the serve_routine_s before it with nothing faster in between, are not
    # strokes. With max_off_frame below, in serve practice (pro videos and two
    # of the user's) it cut the extra detections from 64 to 26; in real play it
    # dropped 0.6% of strokes.
    serve_routine_s: float = 8.0
    serve_routine_ratio: float = 0.5
    # A swing while the hips are this far (a share of the picture) outside the
    # picture is the camera being picked up or the player walking out of view.
    max_off_frame: float = 0.2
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
    # Shots are counted from the ball when it is found in the video (ball.py):
    # each time someone sends it away is a shot ...
    use_ball: bool = True
    # ... when it was seen sent away at least this many times per swing found
    # from the motion (else it is too small, blurred or hidden in this video,
    # and the motion alone counts). The motion finds too many swings with
    # several people on court (moving about, getting ready), hence a low share.
    ball_min_seen: float = 0.25
    # A shot counted from the ball is the swing this close to it (s), or
    # without one the fastest movement of the hands this close.
    ball_swing_s: float = 0.45
    # A hit without a swing of that person this close counts only when the ball
    # looks next to them: at least this big (ball.Hit.size, pixels over the
    # torso length squared), not a ball of another court passing far behind.
    # (Real hits in pro serve practice all came with a swing; on far-away
    # players the motion misses many, so a near-looking ball is enough.)
    ball_alone_size: float = 0.0008
    # The ball is used only when at least this share of its hits come with the
    # hitter's swing: else they are mostly balls of other courts.
    ball_min_with_swing: float = 0.15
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
    # Swings at most this share as fast as the overhead one do not break the
    # pause before a serve (landing after the last serve, getting the next
    # ball). Pro serve practice: serves called serves 31 -> 43 of 44; real play:
    # 96 -> 98 of 107 serves, but 4 instead of 2 of 14 smashes called serves.
    serve_pause_ratio: float = 0.7
    # Several people on court: only one of them can hit the ball at a time, so
    # a swing this close to someone else's that was seen hitting the ball is
    # not a shot (pipeline.one_hit_at_a_time).
    one_hit_s: float = 0.3

    def with_overrides(self, **overrides: object) -> AnalysisConfig:
        """Return a copy with the given (non-None) fields replaced."""
        known = {f.name for f in fields(self)}
        unknown = set(overrides) - known
        if unknown:
            raise ValueError(f"Unknown config fields: {sorted(unknown)}")
        return replace(self, **{k: v for k, v in overrides.items() if v is not None})
