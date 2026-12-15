"""The ball on the strings: racket impacts in a video's soundtrack.

A racket hitting the ball makes a short, sharp crack: the treble of the sound
jumps by a lot within a few milliseconds and stands well above the sound
around it. A swing that comes with no such crack (tossing the ball, the
take-back and follow-through of a serve, bouncing the ball, walking) is not a
stroke.

The same steps run in the phone app (phone/core/sound.js); tests/test_phone.py
compares the two.
"""

from __future__ import annotations

import math
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000  # the soundtrack is analysed in mono at this rate
HOP = 128  # samples per level step (8 ms)
RISE_STEPS = 8  # an impact rises this fast (64 ms) ...
BACKGROUND_STEPS = 62  # ... above the median level over +-0.5 s
PEAK_STEPS = 10  # one impact per +-80 ms
MIN_RISE_DB = 12.0
MIN_ABOVE_DB = 12.0

# The sound of a hit reaches the camera a little after the picture (about 3 ms
# per metre), and recordings and our contact estimate add their own offset: the
# delay is measured per video, as the one that lines most swings up with a sound.
DELAY_RANGE_S = (-0.15, 0.35)
DELAY_STEP_S = 0.01
DEFAULT_DELAY_S = 0.03
MATCH_S = 0.15  # a swing is confirmed by a sound within this of its contact + delay
DELAY_MATCH_S = 0.1  # sounds this close count when measuring the delay


def load_sound(path: str | Path) -> np.ndarray | None:
    """The soundtrack as mono float32 at SAMPLE_RATE, or None (no ffmpeg or no sound)."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        return None
    # Silence before a late start, so times match the video's.
    pad = "aresample=async=1:first_pts=0"
    cmd = [
        ffmpeg,
        "-v",
        "error",
        "-i",
        str(path),
        "-vn",
        "-af",
        pad,
        "-ac",
        "1",
        "-ar",
        str(SAMPLE_RATE),
    ]
    run = subprocess.run([*cmd, "-f", "f32le", "-"], capture_output=True, check=False)
    if run.returncode != 0 or not run.stdout:
        return None
    return np.frombuffer(run.stdout, dtype="<f4").copy()


def treble_db(samples: np.ndarray) -> np.ndarray:
    """Level (dB) of the treble per HOP samples: second differences favour the crack
    of an impact (+12 dB per octave) over voices, wind and footsteps."""
    x = np.asarray(samples, dtype=np.float64)
    hp = x.copy()
    hp[1:] -= 2 * x[:-1]
    hp[2:] += x[:-2]
    n = len(hp) // HOP
    energy = (hp[: n * HOP].reshape(n, HOP) ** 2).mean(axis=1)
    return 10 * np.log10(energy + 1e-12)


def _running_median(db: np.ndarray, half: int) -> np.ndarray:
    padded = np.concatenate([np.full(half, db[0]), db, np.full(half, db[-1])])
    windows = np.lib.stride_tricks.sliding_window_view(padded, 2 * half + 1)
    return np.median(windows, axis=1)


@dataclass(frozen=True)
class Impact:
    t: float  # s
    db: float  # treble level at the impact (dB, relative to full scale)


def impacts(samples: np.ndarray, sample_rate: int = SAMPLE_RATE) -> list[Impact]:
    """Impact-like sounds, in time order."""
    if sample_rate != SAMPLE_RATE:
        raise ValueError(f"resample the sound to {SAMPLE_RATE} Hz first")
    db = treble_db(samples)
    n = len(db)
    if n < 2:
        return []
    before = np.concatenate([np.full(RISE_STEPS, db[0]), db])
    floor = np.lib.stride_tricks.sliding_window_view(before, RISE_STEPS + 1)[:, :-1].min(axis=1)
    rise = db - floor
    above = db - _running_median(db, BACKGROUND_STEPS)
    score = np.minimum(rise, above)
    padded = np.concatenate([np.full(PEAK_STEPS, -np.inf), score, np.full(PEAK_STEPS, -np.inf)])
    local_max = score >= np.lib.stride_tricks.sliding_window_view(padded, 2 * PEAK_STEPS + 1).max(1)
    steps = np.flatnonzero(local_max & (rise >= MIN_RISE_DB) & (above >= MIN_ABOVE_DB))
    found: list[Impact] = []
    for i in steps:  # equal scores on a plateau: keep the first
        t = float(i) * HOP / SAMPLE_RATE
        if not found or t - found[-1].t > PEAK_STEPS * HOP / SAMPLE_RATE:
            found.append(Impact(t, float(db[i])))
    return found


def sound_delay(contacts: list[float], times: list[float], match_s: float = DELAY_MATCH_S) -> float:
    """The delay of impact sounds (times) after swing contacts that lines up the most swings.

    Each swing scores 1 - |gap| / match_s for its nearest sound (gap measured
    from contact + delay), so the best delay sits in the middle of the matches.
    Without any match: DEFAULT_DELAY_S.
    """
    lo, hi = DELAY_RANGE_S
    steps = round((hi - lo) / DELAY_STEP_S)
    best, best_score = DEFAULT_DELAY_S, 0.0
    for k in range(steps + 1):
        delay = lo + k * DELAY_STEP_S
        score = 0.0
        for c in contacts:
            closest = min((abs(t - c - delay) for t in times), default=math.inf)
            if closest < match_s:
                score += 1 - closest / match_s
        if score > best_score + 1e-9:
            best, best_score = delay, score
    return best


def at_contact(
    contact: float, found: list[Impact], delay: float, match_s: float = MATCH_S
) -> Impact | None:
    """The loudest impact sound at this swing's contact, if any."""
    near = [i for i in found if abs(i.t - contact - delay) <= match_s]
    return max(near, key=lambda i: i.db) if near else None
