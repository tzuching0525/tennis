"""Stroke type, side, spin and ball speed from models learned on real play.

The models were trained on shots from SwingVision's public videos, whose
on-screen overlay labels every shot (type, spin and ball speed, from that
commercial ball-tracking app), plus the THETIS clips. The training data and
scripts are kept out of this repository. Inputs are the swing features
(swing.py), the 3D speeds of both wrists at contact, where both wrists are
during the swing (HAND_INPUTS) and, for the stroke type, where the player is
and when the opponent hit (CONTEXT_INPUTS). Stroke type and side are small
networks (one tanh layer, five averaged), slice and speed linear (logistic and
ridge regression); the phone app computes the same numbers from the same
weights (learned_model.json, copied to phone/core/learned-model.js).

On held-out real play (the player near the camera, net play included) the
stroke type was right 84% of the time; a third of the volleys were called
volleys (two thirds of the calls right), the rest mostly groundstrokes; side
was right 76% of the time (forehands 80%, backhands 70%; backhand volleys
about half).
Ball speed this way is a typical speed for a swing like this one: it is off
by about 19 km/h on average, and it tells fast from slow shots of the same
type only roughly; measuring a shot's real speed needs the ball tracked (see
README). Slice is the weakest call: about 1 in 3 of the shots called slice
were slices.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np

from .classify import StrokeClass
from .config import AnalysisConfig
from .pose import LANDMARKS, PoseSequence
from .swing import BodyMotion, Orientation, SwingFeatures

MODEL_PATH = Path(__file__).with_name("learned_model.json")
PHONE_COPY = Path(__file__).resolve().parents[2] / "phone" / "core" / "learned-model.js"
PHONE_HEADER = (
    "// Generated from src/tennis_ai/learned_model.json by `python -m tennis_ai.learned`;"
    " do not edit.\nexport const MODEL = "
)

# Swing features used as inputs, in this order, then the wrist inputs below.
SWING_INPUTS = (
    "peak_speed",
    "duration_s",
    "path_length",
    "x_start",
    "x_contact",
    "x_end",
    "y_start",
    "y_contact",
    "y_end",
    "y_low_before",
    "contact_height_max",
    "path_angle_deg",
    "contact_angle_deg",
    "follow_angle_deg",
)
WRIST_INPUTS = (
    "wrist_ms",
    "other_hand",
    "racket_wrist_ms",
    "other_wrist_ms",
    "log_wrist_ratio",
    "wrist_gap_m",
)
# Where each wrist is across the body (torso lengths, forehand side positive)
# at the swing's start, contact and end: the racket arm's, then the other's.
# The swing features follow the wrist that moved fastest, which can be the
# free hand (pulling back on a backhand volley, reaching out on a forehand):
# these keep the racket hand in view (held-out real play: side 72% -> 76%).
HAND_INPUTS = (
    "racket_x_start",
    "racket_x_contact",
    "racket_x_end",
    "other_x_start",
    "other_x_contact",
    "other_x_end",
)
# Besides the swing, where the player is and when the opponent last hit (the
# stroke-type model only): volleys are played near the net, soon after the
# opponent's shot (in real play 56% of volleys came within 1 s of it, 10% of
# groundstrokes). Unknown (NaN): counts as average.
CONTEXT_INPUTS = ("net_up", "net_smaller", "since_opponent_s")
INPUTS = SWING_INPUTS + WRIST_INPUTS + HAND_INPUTS + CONTEXT_INPUTS
# Above this a wrist speed is a pose glitch (see swing_speed.MAX_WRIST_MS).
WRIST_CAP_MS = 14.0
USUAL_SHARE = 0.2  # where a player usually is: the frames they are lowest in the picture
USUAL_MIN_FRAMES = 15
PLACE_WINDOW_S = 0.1  # where they are at a contact: this long either side of it
SINCE_MAX_S = 4.0  # an opponent's shot longer ago is not what this one answers
OWN_HIT_S = 0.8  # this person's hit this soon before is this very shot (ball.OVER_AND_BACK_S)
# Someone whose torso looks under this share of the largest person's is on the
# far side: where they are is not used (the models learned it of near players).
FAR_SHARE = 0.5
NOWHERE = (math.nan,) * len(CONTEXT_INPUTS)


@dataclass(frozen=True)
class Wrists:
    """Both wrists around contact, from the 3D landmarks (NaN without them)."""

    hitting_ms: float  # peak speed of the hitting wrist (swing_speed.wrist_speed_ms)
    racket_ms: float  # peak speed of the racket-arm wrist
    other_ms: float  # peak speed of the other wrist
    gap_m: float  # distance between the wrists at contact


def wrists_at_contact(
    pose: PoseSequence,
    orientation: Orientation,
    features: SwingFeatures,
    hitting_ms: float,
    cfg: AnalysisConfig,
) -> Wrists:
    """pose: after clean_pose (and the view correction, if any)."""
    if pose.world is None or len(pose.world) < 2:
        return Wrists(hitting_ms, math.nan, math.nan, math.nan)
    arm = orientation.racket_arm
    other = "left" if arm == "right" else "right"
    k = max(1, round(cfg.contact_window_s * pose.fps))
    c = features.contact_frame

    def peak(name: str) -> float:
        w = pose.world[:, LANDMARKS[f"{name}_wrist"]]
        speed = np.linalg.norm(np.gradient(w, axis=0), axis=1) * pose.fps
        near = speed[max(0, c - k) : c + k + 1]
        return float(np.nanmax(near)) if np.isfinite(near).any() else math.nan

    a = pose.world[c, LANDMARKS[f"{arm}_wrist"]]
    b = pose.world[c, LANDMARKS[f"{other}_wrist"]]
    return Wrists(hitting_ms, peak(arm), peak(other), float(np.linalg.norm(a - b)))


def hands_at(motion: BodyMotion, f: SwingFeatures) -> tuple[float, ...]:
    """The HAND_INPUTS of the swing f."""
    frames = (f.start_frame, f.contact_frame, f.end_frame)
    return tuple(float(w[i, 0]) for w in (motion.dominant, motion.other) for i in frames)


@dataclass(frozen=True)
class Usual:
    """Where a person usually stands, seen from behind: their hips' height in
    the picture and their torso length (pixels) in the frames they are lowest
    in it (nearest the camera, at the baseline). Nearer the net they are
    higher in the picture and smaller."""

    hip_y: float
    torso: float


def _hips_and_torso(kp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    shoulders = (kp[:, LANDMARKS["left_shoulder"]] + kp[:, LANDMARKS["right_shoulder"]]) / 2
    hips = (kp[:, LANDMARKS["left_hip"]] + kp[:, LANDMARKS["right_hip"]]) / 2
    return hips[:, 1], np.linalg.norm(shoulders - hips, axis=1)


def usual_place(keypoints: np.ndarray) -> Usual | None:
    """keypoints: (T, 33, 2) the person's pose as filmed (None: seen too little)."""
    y, torso = _hips_and_torso(keypoints)
    ok = np.isfinite(y) & np.isfinite(torso) & (torso > 0)
    if ok.sum() < USUAL_MIN_FRAMES:
        return None
    low = ok & (y >= np.percentile(y[ok], 100 * (1 - USUAL_SHARE)))
    return Usual(float(np.median(y[low])), float(np.median(torso[low])))


def far_side(usual: list[Usual | None]) -> list[bool]:
    """Who is on the far side of the court, from where each person usually
    stands (usual_place: their size there, not at the net)."""
    top = max((u.torso for u in usual if u is not None), default=math.nan)
    return [u is not None and u.torso < FAR_SHARE * top for u in usual]


def toward_net(keypoints: np.ndarray, frame: int, fps: float, usual: Usual | None):
    """How far toward the net from where they usually stand, around frame:
    torso lengths up the picture, and the log of how much smaller they look."""
    if usual is None:
        return math.nan, math.nan
    k = max(1, round(PLACE_WINDOW_S * fps))
    y, torso = _hips_and_torso(keypoints[max(0, frame - k) : frame + k + 1])
    ok = np.isfinite(y) & np.isfinite(torso) & (torso > 0)
    if not ok.any():
        return math.nan, math.nan
    return (
        (usual.hip_y - float(np.median(y[ok]))) / usual.torso,
        math.log(usual.torso / float(np.median(torso[ok]))),
    )


def since_opponent(t: float, mine: list[float], others: list[float]) -> float:
    """Seconds since someone else last sent the ball before t (others: their
    hits and the ball coming back from someone not followed; mine: this
    person's), NaN when nobody did within SINCE_MAX_S or this person hit it
    since."""
    before = [o for o in others if o < t]
    if not before:
        return math.nan
    last = max(before)
    if t - last > SINCE_MAX_S or any(last < h < t - OWN_HIT_S for h in mine):
        return math.nan
    return t - last


def inputs(
    f: SwingFeatures,
    w: Wrists,
    hands: tuple[float, ...] = (math.nan,) * len(HAND_INPUTS),
    context: tuple[float, ...] = NOWHERE,
) -> list[float]:
    """The model inputs, in INPUTS order (NaN where unknown); hands: hands_at;
    context: the CONTEXT_INPUTS (toward_net, since_opponent)."""
    x = [float(getattr(f, name)) for name in SWING_INPUTS]
    hitting = min(w.hitting_ms, WRIST_CAP_MS) if math.isfinite(w.hitting_ms) else math.nan
    ratio = (
        math.log(max(w.racket_ms, 0.1) / max(w.other_ms, 0.1))
        if math.isfinite(w.racket_ms) and math.isfinite(w.other_ms)
        else 0.0
    )
    x += [
        hitting,
        1.0 if f.hitting_wrist == "other" else 0.0,
        w.racket_ms,
        w.other_ms,
        ratio,
        w.gap_m,
        *hands,
        *context,
    ]
    return x


@cache
def model() -> dict:
    return json.loads(MODEL_PATH.read_text(encoding="utf-8"))


def _standard(m: dict, x: list[float]) -> list[float]:
    """Standardised inputs for one model; an unknown input counts as average (0)."""
    z = []
    for i, mu, sd in zip(m["use"], m["mu"], m["sd"], strict=True):
        v = x[i]
        z.append((v - mu) / sd if math.isfinite(v) else 0.0)
    return z


def _softmax(scores: list[float]) -> list[float]:
    top = max(scores)
    e = [math.exp(s - top) for s in scores]
    total = sum(e)
    return [v / total for v in e]


def _linear(W: list[list[float]], b: list[float], z: list[float]) -> list[float]:
    return [
        bi + sum(zi * wi for zi, wi in zip(z, row, strict=True))
        for row, bi in zip(W, b, strict=True)
    ]


def probabilities(name: str, x: list[float]) -> dict[str, float]:
    """Class probabilities of one classifier: the softmax of linear scores, or
    the mean of those of small networks (one tanh layer) when it has "nets"."""
    m = model()[name]
    z = _standard(m, x)
    if "nets" in m:
        p = [0.0] * len(m["classes"])
        for net in m["nets"]:
            hidden = [math.tanh(v) for v in _linear(net["W1"], net["b1"], z)]
            for k, v in enumerate(_softmax(_linear(net["W2"], net["b2"], hidden))):
                p[k] += v / len(m["nets"])
    else:
        p = _softmax(_linear(m["W"], m["b"], z))
    return dict(zip(m["classes"], p, strict=True))


def ball_speed_kmh(x: list[float]) -> float:
    """Typical ball speed (km/h) for this swing."""
    m = model()["speed"]
    z = _standard(m, x)
    v = m["b"] + sum(zi * wi for zi, wi in zip(z, m["w"], strict=True))
    return min(max(v, m["min"]), m["max"])


def _best(p: dict[str, float]) -> tuple[str, float]:
    c = max(p, key=lambda k: p[k])
    return c, p[c]


def classify(x: list[float]) -> StrokeClass:
    """Stroke type, side and spin from the models.

    "overhead" means an overhead swing (the pipeline calls it a serve after a
    pause). Groundstrokes are slice or topspin: the motion does not tell flat
    from topspin (a model of it did worse than always saying topspin). Volley
    and slice only from the models' thresholds on: few real-play shots are.
    """
    p = probabilities("kind", x)
    if p["volley"] >= model()["kind"]["volley_threshold"]:
        kind, p_kind = "volley", p["volley"]
    else:
        kind, p_kind = _best({k: v for k, v in p.items() if k != "volley"})
    if kind == "overhead":
        return StrokeClass("overhead", None, None, p_kind)
    side, p_side = _best(probabilities("side", x))
    if kind == "volley":
        return StrokeClass("volley", side, None, min(p_kind, p_side))
    p_slice = probabilities("slice", x)["slice"]
    if p_slice >= model()["slice"]["threshold"]:
        spin, p_spin = "slice", p_slice
    else:
        spin, p_spin = "topspin", 1.0 - p_slice
    return StrokeClass("groundstroke", side, spin, min(p_kind, p_side, p_spin))


def explain(x: list[float], cfg: AnalysisConfig) -> list[str]:
    """What the models said, one line per decision (Chinese, for the UI)."""

    def pct(p: dict[str, float], names: dict[str, str]) -> str:
        return "、".join(
            f"{names[c]} {100 * v:.0f}%" for c, v in sorted(p.items(), key=lambda kv: -kv[1])
        )

    cls = classify(x)
    kinds = {"groundstroke": "落地球", "volley": "截擊", "overhead": "過頭揮拍"}
    lines = ["擊球類型：" + pct(probabilities("kind", x), kinds)]
    if cls.stroke == "overhead":
        lines[0] += (
            f"（前面停頓 {cfg.serve_min_gap_s:g} 秒以上，"
            f"或接在發球後 {cfg.serve_after_serve_s:g} 秒以上，"
            "算發球；否則算高壓）"
        )
    if cls.side is not None:
        sides = {"forehand": "正拍", "backhand": "反拍"}
        lines.append("正反拍：" + pct(probabilities("side", x), sides))
    if cls.stroke == "groundstroke":
        spins = {"slice": "切削", "drive": "上旋／平擊"}
        lines.append(
            "旋轉："
            + pct(probabilities("slice", x), spins)
            + "（平擊和上旋從動作分不出來，一律記上旋）"
        )
    lines.append("球速：從揮拍動作估計同類擊球的一般球速（平均差約 19 km/h），不是量到的球速")
    return lines


def phone_copy() -> str:
    """The model as the phone app's module (phone/core/learned-model.js)."""
    return PHONE_HEADER + json.dumps(model(), separators=(",", ":")) + ";\n"


if __name__ == "__main__":
    PHONE_COPY.write_text(phone_copy(), encoding="utf-8", newline="\n")
    print(f"wrote {PHONE_COPY}")
