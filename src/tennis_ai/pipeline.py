"""From a pose sequence to a list of classified, rated shots."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field, replace

import numpy as np

from . import ball, ball_path, learned, sound
from .classify import StrokeClass, classify_swing, shot_label
from .config import AnalysisConfig
from .pose import LANDMARKS, PoseSequence, clean_pose
from .rating import ShotRating, rate_shot
from .swing import (
    BodyMotion,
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
    ball_seen: bool | None = None  # counted from the ball (None: the ball not used)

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
            "ball_seen": self.ball_seen,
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
    impact_db: float | None = None  # loudness of its impact sound, when the sound confirmed it
    ball_seen: bool | None = None  # counted from the ball (None: the ball not used)


@dataclass
class Analysis:
    shots: list[Shot]
    orientation: Orientation
    pose: PoseSequence  # as filmed, after gap filling and smoothing: for drawing
    view: View | None = None  # camera angle, when the pose has 3D landmarks
    view_corrected: bool = False  # analysed as seen square to the player's stance
    # With a soundtrack: how many swings an impact sound confirmed, how many
    # it ruled out, and how late the sound was (s).
    sound: dict | None = None
    # With the ball looked for (analyze_people): how many times it was sent
    # away, how many swings the motion found, and whether the shots were
    # counted from the ball.
    ball: dict | None = None


IN_PLAY_S = 2.0  # someone else sent the ball this soon before: in play, no serve

# Forehand or backhand from where the ball was when it was hit (when it was
# seen): on the player's right a forehand, on the left a backhand, everyone
# taken as right-handed unless set left-handed. The swing alone often had it
# wrong: on the three test clips the model called all 4 backhands forehands
# (the ball: 7 of 8 right), on held-out SwingVision clips the ball gave 75%
# for near players (the model 61%). The near player is taken as seen from
# behind, a far one from the front; not when the camera is side-on (there
# left and right in the picture are in front and behind), nor when the ball
# was this near the middle of the hips (torso lengths).
BALL_SIDE_TORSOS = 0.3
BALL_SIDE_MAX_SIDE_ON_DEG = 75.0


def analyze_pose(seq: PoseSequence, cfg: AnalysisConfig | None = None) -> list[Shot]:
    return analyze_people([seq], cfg)[0].shots


def analyze(
    seq: PoseSequence,
    cfg: AnalysisConfig | None = None,
    impacts: list[sound.Impact] | None = None,
    hits: list[float] | None = None,
    others: list[float] | None = None,
    far: bool = False,
    hit_x: list[float] | None = None,
) -> Analysis:
    """Shots plus what the display needs: the detected orientation and the cleaned pose.

    impacts: the impact sounds in the video's soundtrack (sound.impacts), or None
    without one. When some swing lines up with one, swings without an impact
    sound are not strokes.
    hits: when the shots are counted from the ball (analyze_people), the times
    this person sent it away (ball.hits). Each is a shot: the swing at it, or
    the fastest movement of the hands around it when no swing was found; other
    swings are not.
    others: with hits, when someone else sent the ball (or it came back from
    someone not followed): an overhead within IN_PLAY_S after it is no serve.
    hit_x: with hits, where the ball was across the picture then (ball_x_at):
    forehand or backhand from it (ball_side).
    The learned stroke type also sees how long after it a shot came, and,
    unless far (the person is on the far side), where the person was
    (learned.CONTEXT_INPUTS).
    """
    cfg = cfg or AnalysisConfig()
    raw, usual = seq, None if far else learned.usual_place(seq.keypoints)

    def context(frame: int, t: float) -> tuple[float, ...]:
        return (
            *learned.toward_net(raw.keypoints, frame, raw.fps, usual),
            learned.since_opponent(t, hits or [], others or []),
        )

    view = estimate_view(seq.world) if cfg.view_correction != "off" else None
    corrected = view is not None and (
        cfg.view_correction == "on"
        or needs_correction(view, cfg.view_min_side_on_deg, cfg.view_min_elev_deg)
    )
    shown = clean_pose(seq, cfg.max_gap_s, cfg.smoothing_window_s)
    side_view = (
        view if view is not None or seq.world is None or not hit_x else estimate_view(seq.world)
    )
    by_ball_side = side_view is None or side_view.side_on_deg < BALL_SIDE_MAX_SIDE_ON_DEG

    def side_at(t: float, x: float) -> str | None:
        return ball_side(shown, t, x, far, cfg) if by_ball_side else None

    if corrected:
        seq = clean_pose(standard_view(seq, view), cfg.max_gap_s, cfg.smoothing_window_s)
    else:
        seq = shown
    motion = compute_body_motion(seq, cfg)

    candidates: list[Candidate] = []
    for contact in detect_swings(motion, cfg):
        cand = _candidate(seq, motion, contact, cfg, context)
        if cand.features.path_length >= cfg.min_swing_path:
            candidates.append(cand)
    candidates = [c for c in candidates if in_picture(shown, c.features.contact_frame, cfg)]
    candidates, sound_check = by_sound(candidates, impacts, cfg)

    # The speed floor is for 3D wrist speeds; without 3D landmarks the speed is
    # estimated from the 2D pose and reads low, so only the comparison applies.
    # Nor are an overhead's and a groundstroke's speeds comparable then: the
    # serve rules that compare them are left out.
    min_ms = cfg.min_wrist_ms if seq.world is not None else 0.0
    if seq.world is None:
        cfg = cfg.with_overrides(serve_routine_ratio=0.0, serve_pause_ratio=0.0)
    if hits is None:
        strokes = real_strokes(candidates, cfg, min_ms)
    else:
        strokes = from_ball(candidates, hits, seq, motion, cfg, context, hit_x, side_at)

    shots: list[Shot] = []
    for cand in strokes:
        feats, wrist, cls = cand.features, cand.wrist_ms, cand.cls
        stroke = cls.stroke
        t = feats.contact_time_s
        if stroke == "overhead" and is_serve(t, wrist, shots, cfg):
            if not any(0 < t - o <= IN_PLAY_S for o in others or ()):
                stroke = "serve"
        shot = Shot(len(shots), stroke, cls.side, cls.spin, cls.confidence, feats)
        shot.swing_speed_ms = wrist
        shot.ball_seen = cand.ball_seen
        if cand.inputs is not None:
            shot.ball_speed_kmh = learned.ball_speed_kmh(cand.inputs)
            shot.model_inputs = cand.inputs
        else:
            shot.ball_speed_kmh = ball_speed_kmh(stroke, wrist)
        shots.append(shot)

    _rate_by_motion(shots)
    return Analysis(shots, motion.orientation, shown, view, corrected, sound_check, None)


Context = Callable[[int, float], tuple[float, ...]]  # (frame, time) -> learned.CONTEXT_INPUTS


def _candidate(
    seq: PoseSequence,
    motion: BodyMotion,
    contact: int,
    cfg: AnalysisConfig,
    context: Context | None = None,
) -> Candidate:
    """The swing with contact at frame contact, classified."""
    feats = extract_features(motion, contact, cfg)
    wrist = wrist_speed_ms(seq, motion.orientation, feats, cfg)
    if cfg.classifier == "learned":
        x = learned.inputs(
            feats,
            learned.wrists_at_contact(seq, motion.orientation, feats, wrist, cfg),
            learned.hands_at(motion, feats),
            context(feats.contact_frame, feats.contact_time_s) if context else learned.NOWHERE,
        )
        return Candidate(feats, wrist, learned.classify(x), x)
    return Candidate(feats, wrist, classify_swing(feats, cfg), None)


def from_ball(
    candidates: list[Candidate],
    hits: list[float],
    seq: PoseSequence,
    motion: BodyMotion,
    cfg: AnalysisConfig,
    context: Context | None = None,
    hit_x: list[float] | None = None,
    side_at: Callable[[float, float], str | None] | None = None,
) -> list[Candidate]:
    """One stroke per time the ball was sent away (hits, s), at that time: the
    nearest swing within cfg.ball_swing_s, else one made at the fastest
    movement of the hands within that (or at that time if it is not known).
    With the learned models it is classified again as at that time (context).
    A groundstroke's or volley's side is side_at(t, x) where that says, x
    the ball's place across the picture then (hit_x, in hits' order)."""
    out: list[Candidate] = []
    free = list(candidates)
    xs = hit_x if hit_x is not None else [math.nan] * len(hits)
    for t, ball_x in sorted(zip(hits, xs, strict=True), key=lambda h: h[0]):
        near = [c for c in free if abs(c.features.contact_time_s - t) <= cfg.ball_swing_s]
        if near:
            cand = min(near, key=lambda c: abs(c.features.contact_time_s - t))
            free.remove(cand)
        else:
            speed = np.fmax(motion.dominant_speed, motion.other_speed)
            lo = max(0, math.ceil((t - cfg.ball_swing_s) * seq.fps))
            hi = min(len(speed), math.floor((t + cfg.ball_swing_s) * seq.fps) + 1)
            frame = min(max(round(t * seq.fps), 0), seq.num_frames - 1)
            window = np.nan_to_num(speed[lo:hi], nan=0.0)
            if hi > lo and window.max() > 0:
                frame = lo + int(np.argmax(window))
            cand = _candidate(seq, motion, frame, cfg, context)
        if cand.inputs is not None and context:
            x = cand.inputs[: -len(learned.CONTEXT_INPUTS)]
            x += context(cand.features.contact_frame, t)
            cand = replace(cand, cls=learned.classify(x), inputs=x)
        side = side_at(t, ball_x) if side_at is not None and cand.cls.side is not None else None
        if side is not None:
            cand = replace(cand, cls=replace(cand.cls, side=side))
        frame = min(max(round(t * seq.fps), 0), seq.num_frames - 1)
        feats = replace(cand.features, contact_time_s=t, contact_frame=frame)
        out.append(replace(cand, features=feats, ball_seen=True))
    out.sort(key=lambda c: c.features.contact_time_s)
    return out


def analyze_people(
    people: list[PoseSequence],
    cfg: AnalysisConfig | None = None,
    impacts: list[sound.Impact] | None = None,
) -> list[Analysis]:
    """Everyone on court (people[k] is person k): their analyses, the shots
    counted from the ball when it was found in the video (their .balls), else
    from the motion, only one person hitting at a time.

    A hit counts when the hitter swung then (the motion found a swing within
    cfg.ball_swing_s), or when the ball looks next to them
    (cfg.ball_alone_size). A swing that gave no hit still counts when the
    ball was seen sent away from the swinger's hand then (ball.Rally.sent).
    The ball is used when the shots it gives are at least cfg.ball_min_seen of
    the swings the motion found, and at least cfg.ball_min_with_swing of its
    hits came with a swing. The opponent nobody followed is seen in the ball coming
    back: the times are in .ball["back"] (ball.Rally.came_back).
    """
    cfg = cfg or AnalysisConfig()
    far = learned.far_side([learned.usual_place(seq.keypoints) for seq in people])
    by_motion = [analyze(seq, cfg, impacts, far=far[k]) for k, seq in enumerate(people)]
    frames = next((seq.balls for seq in people if seq.balls is not None), None)
    if frames is None or not cfg.use_ball:
        return _one_hit(by_motion, cfg)
    if any(seq.ball_net for seq in people):
        return _by_ball_path(people, cfg, impacts, far, by_motion, frames)
    mine = [[s.time_s for s in a.shots] for a in by_motion]
    rally = ball.Rally(frames, people)
    found, with_swing = counted_hits(rally.hits(), mine, cfg)
    swings = len(_together([t for m in mine for t in m], ball.ONE_AT_A_TIME_S))
    # (time, person, the ball's track after) of every hit counted
    counted = [(h.t, h.person, h.track) for h in found]
    for k, times in enumerate(mine):
        for t in times:
            if any(h.person == k and abs(h.t - t) <= cfg.ball_swing_s for h in found):
                continue
            if any(abs(c[0] - t) <= ball.ONE_AT_A_TIME_S for c in counted):
                continue
            if any(c[1] == k and abs(c[0] - t) <= ball.OVER_AND_BACK_S for c in counted):
                continue  # the ball they hit cannot be back with them yet
            track = rally.sent(k, t)
            if track is not None:
                counted.append((t, k, track))
    counted.sort(key=lambda c: (c[0], c[1]))
    used = (
        bool(found)
        and len(counted) >= cfg.ball_min_seen * swings
        and with_swing >= cfg.ball_min_with_swing
    )
    check = {"hits": len(found), "swings": swings, "with_swing": round(with_swing, 2), "used": used}
    if not used:
        return [replace(a, ball=check) for a in _one_hit(by_motion, cfg)]
    check["back"] = came_back(rally, counted)
    return [
        replace(
            analyze(
                seq,
                cfg,
                impacts,
                [t for t, p, _ in counted if p == k],
                [t for t, p, _ in counted if p != k] + check["back"],
                far[k],
                [ball_x_at(track, t) for t, p, track in counted if p == k],
            ),
            ball=check,
        )
        for k, seq in enumerate(people)
    ]


def _by_ball_path(
    people: list[PoseSequence],
    cfg: AnalysisConfig,
    impacts: list[sound.Impact] | None,
    far: list[bool],
    by_motion: list[Analysis],
    frames: list,
) -> list[Analysis]:
    """analyze_people with the ball net's frames: the swings checked against
    the ball's path (ball_path.shots); the other side's hits it adds are
    .ball["back"] (only counted, like those of the opponent nobody followed)."""
    swings = [[s.time_s for s in a.shots] for a in _one_hit(by_motion, cfg)]
    width, height = people[0].width, people[0].height
    kept, added, pts = ball_path.shots(swings, far, frames, people, width, height)
    times = np.array([p[0] for p in pts])
    seen = sum(1 for h in kept if h[2])
    check = {
        "hits": seen,
        "swings": len(_together([t for m in swings for t in m], ball.ONE_AT_A_TIME_S)),
        "with_swing": 1.0,
        "used": True,
        "finder": "net",
        "kept": len(kept),
        "back": [t for t, _ in added],
    }
    out = []
    for k, seq in enumerate(people):
        mine = [h for h in kept if h[1] == k]
        hit_x = [ball_path.ball_x(pts, times, h[0]) if h[2] else math.nan for h in mine]
        others = [h[0] for h in kept if h[1] != k] + check["back"]
        mine_t = [h[0] for h in mine]
        result = analyze(seq, cfg, impacts, mine_t, others, far[k], hit_x)
        out.append(replace(result, ball=check))
    return out


def ball_x_at(track: tuple, t: float) -> float:
    """Where the ball was across the picture (pixels) at t, when it was hit:
    its track after (ball.Hit.track: (t, x, y), ...) followed back from its
    first two points."""
    if not track:
        return math.nan
    t0, x0 = track[0][0], track[0][1]
    if len(track) < 2 or track[1][0] <= t0:
        return float(x0)
    t1, x1 = track[1][0], track[1][1]
    return float(x0 + (x1 - x0) / (t1 - t0) * (t - t0))


def ball_side(seq: PoseSequence, t: float, x: float, far: bool, cfg: AnalysisConfig) -> str | None:
    """Forehand or backhand from where the ball was across the player when
    hit (x: picture pixels at time t; seq: the pose as filmed): the player's
    right is a right-handed player's forehand (see BALL_SIDE_TORSOS); None
    when it is not known or too near the middle."""
    if not math.isfinite(x) or seq.num_frames == 0:
        return None
    kp = seq.keypoints[min(max(round(t * seq.fps), 0), seq.num_frames - 1)]
    hips = (kp[LANDMARKS["left_hip"]] + kp[LANDMARKS["right_hip"]]) / 2
    shoulders = (kp[LANDMARKS["left_shoulder"]] + kp[LANDMARKS["right_shoulder"]]) / 2
    dx, dy = float(shoulders[0] - hips[0]), float(shoulders[1] - hips[1])
    torso = math.sqrt(dx * dx + dy * dy)
    if not (math.isfinite(torso) and torso > 0 and math.isfinite(float(hips[0]))):
        return None
    across = (x - float(hips[0])) / torso * (-1.0 if far else 1.0)  # the player's right positive
    if abs(across) < BALL_SIDE_TORSOS:
        return None
    right_handed = cfg.handedness != "left"
    return "forehand" if (across > 0) == right_handed else "backhand"


def came_back(rally: ball.Rally, counted: list[tuple[float, int, tuple]]) -> list[float]:
    """When someone not followed sent the ball back: to the
    person who hit it most, whose side is theirs and everyone whose ball went
    away from them too; the others are on the other side."""
    if not counted:
        return []
    people = sorted({p for _, p, _ in counted})
    main = max(people, key=lambda p: (sum(q == p for _, q, _ in counted), -p))
    side: list[float] = []
    other: list[float] = []
    for t, p, track in counted:
        v = None if p == main else rally.going(track, main)
        (side if p == main or (v is not None and v >= ball.AWAY_SPEED) else other).append(t)
    return rally.came_back(main, side, other)


def counted_hits(
    hits: list[ball.Hit], swings: list[list[float]], cfg: AnalysisConfig
) -> tuple[list[ball.Hit], float]:
    """The hits that count (those with a swing of the hitter within
    cfg.ball_swing_s, or a ball that looks next to them), and the share of all
    hits that came with a swing. swings[k]: the times person k swung."""
    swung = [any(abs(t - h.t) <= cfg.ball_swing_s for t in swings[h.person]) for h in hits]
    kept = [h for h, w in zip(hits, swung, strict=True) if w or h.size >= cfg.ball_alone_size]
    return kept, (sum(swung) / len(hits) if hits else 0.0)


def _one_hit(results: list[Analysis], cfg: AnalysisConfig) -> list[Analysis]:
    kept = one_hit_at_a_time([a.shots for a in results], cfg)
    return [replace(a, shots=shots) for a, shots in zip(results, kept, strict=True)]


def _together(times: list[float], within: float) -> list[float]:
    """The times, those within `within` of the one kept before them left out."""
    out: list[float] = []
    for t in sorted(times):
        if not out or t - out[-1] > within:
            out.append(t)
    return out


def in_picture(pose: PoseSequence, frame: int, cfg: AnalysisConfig) -> bool:
    """Whether the player is in the picture at this frame (pose as filmed).

    Not when the hips are more than cfg.max_off_frame (a share of the picture)
    outside it: the camera is being picked up, or the player walks out of view.
    """
    hip = (pose.joint("left_hip")[frame] + pose.joint("right_hip")[frame]) / 2.0
    x, y = hip[0] / pose.width, hip[1] / pose.height
    if not (math.isfinite(x) and math.isfinite(y)):
        return True
    return max(-x, x - 1.0, -y, y - 1.0) <= cfg.max_off_frame


def is_serve(t: float, wrist_ms: float, shots: list[Shot], cfg: AnalysisConfig) -> bool:
    """Whether an overhead swing at t (wrist speed wrist_ms) is a serve rather than a smash.

    shots: the shots before it. A serve comes at the start, after a pause, or
    soon after another serve in serve practice; a smash comes in a rally.
    Swings much slower than this one (cfg.serve_pause_ratio) do not break the
    pause: landing after the last serve, getting the next ball.
    """
    floor = cfg.serve_pause_ratio * min(wrist_ms, MAX_WRIST_MS) if math.isfinite(wrist_ms) else 0.0
    previous = next(
        (s for s in reversed(shots) if s.swing_speed_ms is None or not s.swing_speed_ms < floor),
        None,
    )
    if previous is None:
        return True
    gap = t - previous.time_s
    return gap >= cfg.serve_min_gap_s or (
        previous.stroke == "serve" and gap >= cfg.serve_after_serve_s
    )


def one_hit_at_a_time(shots: list[list[Shot]], cfg: AnalysisConfig) -> list[list[Shot]]:
    """Several people on court: shots[k] is person k's shots. Only one of them
    can hit the ball at a time, so a swing is not a shot when someone else's,
    closer than cfg.one_hit_s, was seen sending the ball away and it was not.
    (Without the ball, which swing hit it is not known: the speeds of people of
    different sizes do not tell.)"""
    hits = [(k, s.time_s) for k, mine in enumerate(shots) for s in mine if s.ball_seen is True]
    return [
        [
            s
            for s in mine
            if s.ball_seen is True
            or not any(j != k and abs(t - s.time_s) < cfg.one_hit_s for j, t in hits)
        ]
        for k, mine in enumerate(shots)
    ]


def by_sound(
    candidates: list[Candidate], impacts: list[sound.Impact] | None, cfg: AnalysisConfig
) -> tuple[list[Candidate], dict | None]:
    """The candidates an impact sound confirms (with its loudness), and a summary.

    Left as they are without a soundtrack, with sound checking off, or when the
    sound does not line up with the swings: unless most of the faster half of
    them come with an impact sound, the ball is not heard (filmed from far
    away, muted, music over it) and any match is chance.
    """
    if impacts is None or not cfg.use_sound:
        return candidates, None
    contacts = [c.features.contact_time_s for c in candidates]
    delay = sound.sound_delay(contacts, [i.t for i in impacts])
    hits = [sound.at_contact(t, impacts, delay) for t in contacts]
    kept = [replace(c, impact_db=h.db) for c, h in zip(candidates, hits, strict=True) if h]
    heard = faster_half_share(candidates, [h is not None for h in hits])
    used = bool(kept) and heard >= cfg.sound_min_heard
    check = {
        "impacts": len(impacts),
        "confirmed": len(kept),
        "dropped": len(candidates) - len(kept),
        "delay_s": round(delay, 2),
        "heard": round(heard, 2),
        "used": used,
    }
    return (kept, check) if used else (candidates, check)


def faster_half_share(candidates: list[Candidate], flags: list[bool]) -> float:
    """The share of the faster half of the candidates (by wrist speed) that are flagged."""
    speed = [c.wrist_ms if math.isfinite(c.wrist_ms) else 0.0 for c in candidates]
    middle = sorted(speed)[len(speed) // 2] if speed else 0.0
    fast = [f for f, v in zip(flags, speed, strict=True) if v >= middle]
    return sum(fast) / len(fast) if fast else 0.0


def real_strokes(
    candidates: list[Candidate], cfg: AnalysisConfig, min_ms: float
) -> list[Candidate]:
    """The candidates that are strokes (in time order).

    Dropped: swings slower than min_ms (m/s); those next to a much faster one
    (its preparation or recovery); slower ones shortly before an overhead swing
    (a serve's toss and take-back); by their sound, ones a little before an
    overhead swing that sound much quieter than it (bouncing the ball before a
    serve); and then the serve's routine (serve_routine).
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
        if candidates[j].cls.stroke != "overhead" or candidates[i].cls.stroke == "overhead":
            return False
        if 0 < dt <= cfg.serve_preparation_s and speed[j] >= speed[i]:
            return True
        db_i, db_j = candidates[i].impact_db, candidates[j].impact_db
        return (
            db_i is not None
            and db_j is not None
            and 0 < dt <= cfg.serve_bounce_s
            and db_i <= db_j - cfg.bounce_quieter_db
        )

    kept = [
        i
        for i in range(len(candidates))
        if speed[i] >= min_ms and not any(j != i and outdone(i, j) for j in range(len(candidates)))
    ]
    routine = serve_routine([candidates[i] for i in kept], [speed[i] for i in kept], cfg)
    return [candidates[i] for n, i in enumerate(kept) if n not in routine]


def serve_routine(candidates: list[Candidate], speed: list[float], cfg: AnalysisConfig) -> set[int]:
    """Indices of the swings that lead up to an overhead swing: a serve's routine.

    Going back from each overhead swing over cfg.serve_routine_s: swings at
    most cfg.serve_routine_ratio as fast as it (bouncing the ball, the toss,
    getting ready), until one that is faster or itself overhead (a stroke).
    """
    routine: set[int] = set()
    if not cfg.serve_routine_ratio > 0:
        return routine
    for j, cand in enumerate(candidates):
        if cand.cls.stroke != "overhead":
            continue
        t = cand.features.contact_time_s
        for i in range(j - 1, -1, -1):
            if t - candidates[i].features.contact_time_s > cfg.serve_routine_s:
                break
            if (
                candidates[i].cls.stroke == "overhead"
                or speed[i] > cfg.serve_routine_ratio * speed[j]
            ):
                break
            routine.add(i)
    return routine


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
