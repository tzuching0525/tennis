"""Rule-based stroke classification from swing motion (no ball needed).

Decisions, in order:

1. Contact height: wrist well above the head  -> overhead (a serve if it
   follows a pause; the pipeline decides that from rally context).
2. Side: where the swing starts and which way it travels across the body
   -> forehand / backhand.
3. Swing length: a short, compact swing -> volley.
4. Vertical swing path, for groundstrokes:
   steep low-to-high + high finish -> lob, low-to-high -> topspin,
   high-to-low -> slice, otherwise flat.

Every decision also gets a 0.5..1 confidence from how far the measurement is
from the threshold it was compared with.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .config import AnalysisConfig
from .swing import SwingFeatures

STROKES = ("serve", "overhead", "groundstroke", "volley")
SIDES = ("forehand", "backhand")
SPINS = ("topspin", "flat", "slice", "lob")

_ZH = {
    "serve": "發球",
    "overhead": "高壓",
    "volley": "截擊",
    "forehand": "正拍",
    "backhand": "反拍",
    "topspin": "上旋",
    "flat": "平擊",
    "slice": "切削",
    "lob": "高吊球",
}


@dataclass(frozen=True)
class StrokeClass:
    stroke: str  # one of STROKES
    side: str | None  # one of SIDES, None for serve/overhead
    spin: str | None  # one of SPINS, only for groundstrokes
    confidence: float

    def label(self, lang: str = "zh") -> str:
        return shot_label(self.stroke, self.side, self.spin, lang)


def shot_label(stroke: str, side: str | None, spin: str | None, lang: str = "zh") -> str:
    if lang == "zh":
        if stroke in ("serve", "overhead"):
            return _ZH[stroke]
        side_txt = _ZH.get(side or "", "")
        if stroke == "volley":
            return f"{side_txt}截擊"
        return f"{side_txt}{_ZH.get(spin or '', '')}"
    if stroke in ("serve", "overhead"):
        return stroke.capitalize()
    side_txt = (side or "").capitalize()
    if stroke == "volley":
        return f"{side_txt} volley"
    return f"{side_txt} {spin or ''}".strip()


def _confidence(margin: float, softness: float) -> float:
    """0.5 at the threshold, approaching 1 as the margin grows."""
    return 1.0 / (1.0 + math.exp(-abs(margin) / softness))


def side_score(f: SwingFeatures) -> float:
    """Positive for forehand: starts on the forehand side and swings across the body."""
    return (f.x_start - f.x_end) + f.x_contact


def classify_swing(f: SwingFeatures, cfg: AnalysisConfig) -> StrokeClass:
    if f.contact_height_max >= cfg.overhead_min_height:
        conf = _confidence(f.contact_height_max - cfg.overhead_min_height, 0.15)
        return StrokeClass("overhead", None, None, conf)

    s = side_score(f)
    side = "forehand" if s >= 0 else "backhand"
    side_conf = _confidence(s, 0.4)

    if f.path_length <= cfg.volley_max_path:
        conf = min(side_conf, _confidence(cfg.volley_max_path - f.path_length, 0.2))
        return StrokeClass("volley", side, None, conf)

    angle = f.path_angle_deg
    if angle >= cfg.lob_min_angle and f.y_end >= cfg.lob_min_finish_height:
        spin = "lob"
        margin = min(angle - cfg.lob_min_angle, 10.0 * (f.y_end - cfg.lob_min_finish_height))
    elif angle >= cfg.topspin_min_angle:
        spin = "topspin"
        margin = angle - cfg.topspin_min_angle
        if angle >= cfg.lob_min_angle:  # steep, but the finish was not high enough for a lob
            margin = min(margin, 10.0 * (cfg.lob_min_finish_height - f.y_end))
        else:
            margin = min(margin, cfg.lob_min_angle - angle)
    elif angle <= cfg.slice_max_angle:
        spin = "slice"
        margin = cfg.slice_max_angle - angle
    else:
        spin = "flat"
        margin = min(angle - cfg.slice_max_angle, cfg.topspin_min_angle - angle)

    spin_conf = _confidence(margin, 5.0)
    return StrokeClass("groundstroke", side, spin, min(side_conf, spin_conf))
