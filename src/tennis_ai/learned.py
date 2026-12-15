"""Stroke type, side, spin and ball speed from models learned on real play.

The models were trained on shots from SwingVision's public videos, whose
on-screen overlay labels every shot (type, spin and ball speed, from that
commercial ball-tracking app), plus the THETIS clips. The training data and scripts are
kept out of this repository. Inputs are the swing features (swing.py) and the
3D speeds of both wrists at contact; each model is a small linear one
(logistic or ridge regression), so the phone app computes exactly the same
numbers from the same weights (learned_model.json, copied to
phone/core/learned-model.js).

Ball speed this way is a typical speed for a swing like this one: on held-out
videos it is off by about 17 km/h on average, and it tells fast from slow
shots of the same type only roughly; measuring a shot's real speed needs the
ball tracked (see README). Slice is the weakest call: on held-out real play
about 4 in 10 of the shots called slice were slices.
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
from .swing import Orientation, SwingFeatures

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
INPUTS = SWING_INPUTS + WRIST_INPUTS
# Above this a wrist speed is a pose glitch (see swing_speed.MAX_WRIST_MS).
WRIST_CAP_MS = 14.0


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


def inputs(f: SwingFeatures, w: Wrists) -> list[float]:
    """The model inputs, in INPUTS order (NaN where unknown)."""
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


def probabilities(name: str, x: list[float]) -> dict[str, float]:
    """Class probabilities of one classifier (softmax of linear scores)."""
    m = model()[name]
    z = _standard(m, x)
    scores = [
        b + sum(zi * wi for zi, wi in zip(z, col, strict=True))
        for col, b in zip(m["W"], m["b"], strict=True)
    ]
    top = max(scores)
    e = [math.exp(s - top) for s in scores]
    total = sum(e)
    return {c: v / total for c, v in zip(m["classes"], e, strict=True)}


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
    from topspin (a model of it did worse than always saying topspin). Slice
    only from the model's threshold on: few real-play groundstrokes are slices.
    """
    kind, p_kind = _best(probabilities("kind", x))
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
    lines.append("球速：從揮拍動作估計同類擊球的一般球速（平均差約 17 km/h），不是量到的球速")
    return lines


def phone_copy() -> str:
    """The model as the phone app's module (phone/core/learned-model.js)."""
    return PHONE_HEADER + json.dumps(model(), separators=(",", ":")) + ";\n"


if __name__ == "__main__":
    PHONE_COPY.write_text(phone_copy(), encoding="utf-8", newline="\n")
    print(f"wrote {PHONE_COPY}")
