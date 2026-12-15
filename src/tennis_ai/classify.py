"""Rule-based stroke classification from swing motion (no ball needed).

Decisions, in order:

1. Contact height: wrist above the head around peak speed -> overhead
   (a serve if it follows a pause; the pipeline decides that from context).
2. Side: where the swing starts and which way it travels across the body
   -> forehand / backhand.
3. Swing length: a short, compact swing -> volley.
4. For groundstrokes, "lift" = swing path angle + weighted finish height:
   low lift (high-to-low swing and/or low finish) -> slice; otherwise a drive:
   very steep with a high finish -> lob, steep -> topspin, else flat.

Accuracy on held-out THETIS players is in README.md. Flat vs topspin is the
weakest call: the same low-to-high swing can produce either, so a reliable
split needs the ball's flight.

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

    s = side_score(f) - cfg.side_threshold
    side = "forehand" if s >= 0 else "backhand"
    side_conf = _confidence(s, 0.4)

    if f.path_length <= cfg.volley_max_path:
        conf = min(side_conf, _confidence(cfg.volley_max_path - f.path_length, 0.2))
        return StrokeClass("volley", side, None, conf)

    spin, spin_conf = classify_spin(f, cfg)
    return StrokeClass("groundstroke", side, spin, min(side_conf, spin_conf))


def lift_score(f: SwingFeatures, cfg: AnalysisConfig) -> float:
    """High for low-to-high swings that finish high; low for slices."""
    return f.path_angle_deg + cfg.slice_finish_weight * f.y_end


def classify_spin(f: SwingFeatures, cfg: AnalysisConfig) -> tuple[str, float]:
    lift = lift_score(f, cfg) - cfg.slice_max_lift
    if lift < 0:
        return "slice", _confidence(lift, 10.0)
    angle = f.path_angle_deg
    if angle >= cfg.lob_min_angle and f.y_end >= cfg.lob_min_finish_height:
        margin = min(angle - cfg.lob_min_angle, 10.0 * (f.y_end - cfg.lob_min_finish_height))
        return "lob", _confidence(margin, 5.0)
    if angle >= cfg.topspin_min_angle:
        margin = angle - cfg.topspin_min_angle
        if angle >= cfg.lob_min_angle:  # steep, but the finish was not high enough for a lob
            margin = min(margin, 10.0 * (cfg.lob_min_finish_height - f.y_end))
        else:
            margin = min(margin, cfg.lob_min_angle - angle)
        return "topspin", min(_confidence(margin, 5.0), _confidence(lift, 10.0))
    margin = min(cfg.topspin_min_angle - angle, lift / 2.0)
    return "flat", _confidence(margin, 5.0)


def explain_swing(f: SwingFeatures, cfg: AnalysisConfig) -> list[str]:
    """The measurements behind classify_swing, one decision per line (Chinese, for the UI).

    Heights and lengths are in torso lengths from the torso centre, up positive.
    """
    h = f.contact_height_max
    if h >= cfg.overhead_min_height:
        return [
            f"擊球時手腕高度 {h:.2f} ≥ {cfg.overhead_min_height:g} → 過頭揮拍"
            f"（前面停頓 {cfg.serve_min_gap_s:g} 秒以上，"
            f"或接在發球後 {cfg.serve_after_serve_s:g} 秒以上，"
            "算發球；否則算高壓）"
        ]
    steps = [f"擊球時手腕高度 {h:.2f} < {cfg.overhead_min_height:g} → 不是過頭揮拍"]
    s = side_score(f)
    side = "正拍" if s >= cfg.side_threshold else "反拍"
    steps.append(f"正反拍分數 {s:+.2f}（≥ {cfg.side_threshold:+g} 是正拍）→ {side}")
    if f.path_length <= cfg.volley_max_path:
        steps.append(f"揮拍長度 {f.path_length:.2f} ≤ {cfg.volley_max_path:g} → 截擊（揮拍短）")
        return steps
    steps.append(f"揮拍長度 {f.path_length:.2f} > {cfg.volley_max_path:g} → 落地球")
    lift = lift_score(f, cfg)
    steps.append(
        f"抬升分數 {lift:.0f} = 揮拍角度 {f.path_angle_deg:+.0f}° "
        f"+ {cfg.slice_finish_weight:g} × 收拍高度 {f.y_end:+.2f}"
    )
    if lift < cfg.slice_max_lift:
        steps.append(f"抬升分數 < {cfg.slice_max_lift:g} → 切削（由上往下、收拍低）")
        return steps
    steps.append(f"抬升分數 ≥ {cfg.slice_max_lift:g} → 不是切削")
    spin, _ = classify_spin(f, cfg)
    angle = f.path_angle_deg
    if spin == "lob":
        steps.append(
            f"揮拍角度 {angle:.0f}° ≥ {cfg.lob_min_angle:g}° 且收拍高度 {f.y_end:.2f} "
            f"≥ {cfg.lob_min_finish_height:g} → 高吊球（還沒用真實影片驗證）"
        )
    elif spin == "topspin":
        steps.append(
            f"揮拍角度 {angle:.0f}° ≥ {cfg.topspin_min_angle:g}° → 上旋（還沒用真實影片驗證）"
        )
    else:
        steps.append(
            f"揮拍角度 {angle:.0f}° < {cfg.topspin_min_angle:g}° → 平擊（還沒用真實影片驗證）"
        )
    return steps
