"""Where the ball is, and who hit it.

The whole picture is searched, for everyone on court at once. Each analysed
frame (about 30 a second) is compared with the frames GAP before and after it
(about 0.1 s each way), lined up first in case the camera moved: pixels that
became clearly brighter than everything around them there, both times, make a
candidate. Whether a candidate is the ball is decided by what it looks like: a
small neural net (ball_net.json) looks at a 15 x 15 patch of the three frames,
in colours relative to the court's (the median colour of the lower part of the
picture). The ball's colour is not fixed: optic yellow up close, nearly white
far away (overexposed, its colour lost to video compression), so the net was
trained on balls of all those looks painted into real court videos.

Candidates in consecutive frames moving at a steady speed make a track. A
track that starts at someone's hand (followed back to where it came from), then
goes away from it, is a hit by that person: the hits are counted from the ball,
and each is given to the person who sent it away. A toss is not a hit (the ball
sent straight up, then the same person sends it away), nor is the ball sent
straight down (bounced before a serve, dropped), and only one person can hit
the ball at a time.

Someone too small or blurred to be followed (the opponent far away) is seen
in the ball instead: after a player's side hit it, it goes away from them, and
when it is seen coming back, someone on the other side sent it back.

Everything here is done the same way by the phone app (phone/core/ball.js).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np

from .court import DOUBLES_HALF_WIDTH, HALF_LENGTH, invert, project
from .pose import NUM_LANDMARKS, PoseSequence

ANALYSIS_FPS = 30.0  # frames looked at per second of video (at most)

# Candidates (in the picture scaled so its long side is at most WORK_PX).
WORK_PX = 1280
GAP = 3  # analysed frames before and after a frame that it is compared with
SHIFT_PX = 8  # the camera may move this much between compared frames
RISE = 22  # luma (R + 2G + B) / 4 above the brightest of the 3 x 3 around, both ways
MAX_AREA = 1 / 1500  # share of the picture: larger changes are people moving
MAX_CANDIDATES = 300  # per frame, those that brightened most (trees in the wind ...)
COURT_EVERY = 30  # analysed frames between samples of the court's colour
COURT_FROM = 0.4  # the court: the picture below this share of its height
MIN_SCORE = -5.0  # the net's output (log odds) for a candidate to be kept

# Tracks (frame pixels; speeds per 1/30 s).
MAX_STEP = 0.06  # the ball moves at most this share of the picture's long side
MIN_STEP_PX = 0.75  # a track starts only from candidates that move
SEED_SCORE = -2.0  # ... and from a likely ball (any candidate may continue it)
MAX_GAP_S = 0.1  # frames farther apart are not joined
MIN_TRACK = 5  # candidates
SEED_TOL = (1.5, 0.15)  # px, + share of the step: the third where the first two point
GATE = (2.0, 0.35)  # px, + share of the predicted move: where the track goes on

# Hits (torso lengths).
REACH = 2.5  # from a wrist, where the ball left: the racket's reach
AWAY = 0.8  # the ball gets this much farther from the hand ...
LOOK = 8  # ... within this many candidates of the track
BACK_S = 0.25  # the track is followed back this far to where it left the hand
MIN_TRAVEL = 0.8  # torso lengths the ball travels (and at least MIN_TRAVEL_PX)
MIN_TRAVEL_PX = 10.0
SMOOTH = (1.2, 0.15)  # px + share of the step: the start of a track on a parabola
EDGE = 0.03  # share of the picture along its edges where tracks are not trusted
SAME_PERSON_S = 0.3  # one hit per person within this
AGAIN_S = 0.6  # nobody hits twice this soon: a hit of one person this soon after another,
# its ball starting where that one's was last seen (CAUGHT_S, CAUGHT_REACH), is the same
# ball's path seen in two pieces
ONE_AT_A_TIME_S = 0.35  # one hit for everyone within this: the ball nearest a hand
TOSS_S = 1.6  # the ball sent up, then sent away by the same person this soon: a toss
TOSS_SLANT = 0.35  # sideways / upwards, at most, of a toss (and downwards, of a bounce)
CAUGHT_S = 0.4  # a ball seen last this soon before the same person's next hit ...
CAUGHT_REACH = 2.0  # ... this many torso lengths from where that one starts: it came back
# to them (a toss, seen going sideways when the camera turns)
POSE_WITHIN_S = 0.2  # a missing pose is taken from the nearest frame this close
AWAY_SPEED = 2.0  # torso lengths a second the ball gets farther from a player (or nearer)
SENT_SCORE = -1.0  # a swing's ball: a track this likely the ball (median score) ...
SENT_FROM_S = (-0.3, 0.5)  # ... starting by the hand this soon before / after the swing
BACK_SCORE = -3.0  # the ball coming back: a track this likely the ball (median score) ...
BACK_POINTS = 8  # ... this long (candidates) ...
BACK_TRAVEL = 1.0  # ... over this many torso lengths (not one lying still, the player moving) ...
COME_BACK_S = 0.3  # ... starting this long after the player's side hit it, at least
RALLY_S = 4.0  # two hits of a side at most this far apart: the ball went over and back once
OVER_AND_BACK_S = 0.8  # the ball goes over the net and comes back no sooner (both at the net)

LIMB_RADIUS = 0.2  # torso lengths around the arms, legs and torso: the body, not the ball
HEAD_RADIUS = 0.45

NET_PATH = Path(__file__).with_name("ball_net.json")
PHONE_NET = Path(__file__).resolve().parents[2] / "phone" / "core" / "ball-net.js"
PHONE_HEADER = (
    "// Generated from src/tennis_ai/ball_net.json by `python -m tennis_ai.ball`;"
    " do not edit.\nexport const NET = "
)

_LEFT_WRIST, _RIGHT_WRIST = 15, 16
_LIMBS = [
    (11, 13), (13, 15), (12, 14), (14, 16),  # arms
    (23, 25), (25, 27), (24, 26), (26, 28),  # legs
    (11, 12), (23, 24), (11, 23), (12, 24),  # torso
    (27, 31), (28, 32), (27, 29), (28, 30),  # feet
    (15, 19), (16, 20), (15, 17), (16, 18),  # hands
]  # fmt: skip


@dataclass(frozen=True)
class Blob:
    """A ball candidate."""

    x: float  # centre, frame pixels
    y: float
    area: float  # frame pixels
    score: float  # the net's log odds that it is the ball


@dataclass(frozen=True)
class BallFrame:
    t: float  # seconds
    blobs: tuple[Blob, ...]


@dataclass(frozen=True)
class Hit:
    """The ball sent away by a person."""

    t: float  # seconds: when it left the hand (the track followed back)
    person: int  # index into the people looked at
    reach: float  # torso lengths from the nearer wrist then
    track: tuple[tuple[float, float, float], ...]  # the ball after: (t, x, y)
    # The ball's size: the median pixels of its first candidates over the
    # person's torso length squared. A ball far behind them is much smaller.
    size: float = 0.0


# --- The net ------------------------------------------------------------------


@cache
def net() -> dict:
    return json.loads(NET_PATH.read_text(encoding="utf-8"))


def phone_net() -> str:
    """The net as the phone app's module (phone/core/ball-net.js)."""
    return PHONE_HEADER + json.dumps(net(), separators=(",", ":")) + ";\n"


@cache
def _layers() -> list[tuple[np.ndarray, np.ndarray]]:
    m = net()
    return [
        (np.array(m[k]["w"], np.float64).reshape(m[k]["shape"]), np.array(m[k]["b"], np.float64))
        for k in ("conv1", "conv2", "conv3", "fc1", "fc2")
    ]


def _conv(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    """3 x 3 convolution, no padding, then ReLU: (n, c, h, w) -> (n, o, h - 2, w - 2)."""
    v = np.lib.stride_tricks.sliding_window_view(x, (3, 3), axis=(2, 3))
    return np.maximum(
        np.einsum("nchwij,ocij->nohw", v, w, optimize=True) + b[None, :, None, None], 0
    )


def scores(patches: np.ndarray) -> np.ndarray:
    """The net's log odds that each patch (n, 9, 15, 15: current, previous and
    next frame RGB, minus the court colour, / 64) is centred on the ball."""
    if not len(patches):
        return np.zeros(0)
    (w1, b1), (w2, b2), (w3, b3), (w4, b4), (w5, b5) = _layers()
    x = _conv(patches.astype(np.float64), w1, b1)
    x = _conv(x, w2, b2)
    n, c, h, w = x.shape
    x = x[:, :, : h // 2 * 2, : w // 2 * 2].reshape(n, c, h // 2, 2, w // 2, 2).max(axis=(3, 5))
    x = _conv(x, w3, b3).reshape(n, -1)
    x = np.maximum(x @ w4.T + b4, 0)
    return (x @ w5.T + b5)[:, 0]


# --- Candidates in a frame -------------------------------------------------------


def luma(rgb: np.ndarray) -> np.ndarray:
    """(R + 2G + B) // 4 of (..., 3) integers."""
    v = rgb.astype(np.int32)
    return (v[..., 0] + 2 * v[..., 1] + v[..., 2]) // 4


def court_colour(img: np.ndarray) -> np.ndarray:
    """RGB median of the lower part of a (scaled) frame (h, w, 3), every other pixel."""
    h = img.shape[0]
    part = img[math.floor(COURT_FROM * h) :: 2, ::2].reshape(-1, 3)
    return np.array([_lower_median(part[:, c]) for c in range(3)], np.float64)


def _lower_median(v: np.ndarray) -> float:
    k = (len(v) - 1) // 2
    return float(np.partition(v, k)[k])


def best_shift(a: np.ndarray, b: np.ndarray, most: int = SHIFT_PX) -> int:
    """s that makes a[i] most like b[i + s] (mean absolute difference over the overlap)."""
    n = len(a)
    best = None
    for s in range(-most, most + 1):
        lo, hi = max(0, -s), min(n, n - s)
        e = float(np.abs(a[lo:hi] - b[lo + s : hi + s]).mean())
        if best is None or e < best[0] - 1e-12:
            best = (e, s)
    assert best is not None
    return best[1]


def camera_shift(cur: np.ndarray, other: np.ndarray) -> tuple[int, int]:
    """How far other (h, w) grey moved from cur: compare their column and row means."""
    a, b = cur.astype(np.float64), other.astype(np.float64)
    return best_shift(a.mean(axis=0), b.mean(axis=0)), best_shift(a.mean(axis=1), b.mean(axis=1))


def grey(img: np.ndarray) -> np.ndarray:
    return luma(img)


def moved(img: np.ndarray, dx: int, dy: int) -> np.ndarray:
    """img[y + dy, x + dx] (edges repeated)."""
    h, w = img.shape[:2]
    ys = np.clip(np.arange(h) + dy, 0, h - 1)
    xs = np.clip(np.arange(w) + dx, 0, w - 1)
    return img[ys][:, xs]


def dilate(img: np.ndarray) -> np.ndarray:
    """The brightest of the 3 x 3 around each pixel, per channel (inside the picture)."""
    p = np.pad(img, ((1, 1), (1, 1), (0, 0)))
    h, w = img.shape[:2]
    rows = np.maximum(np.maximum(p[:, :-2], p[:, 1:-1]), p[:, 2:])
    return np.maximum(np.maximum(rows[:-2], rows[1:-1]), rows[2:])[:h, :w]


Component = tuple[int, float, float, int, int, int, int]  # pixels, sum of x, of y, box


def components(mask: np.ndarray, fast: bool = True) -> list[Component]:
    """8-connected regions of a bool mask: pixel count, sums of x and y, left, right, top, bottom.

    With OpenCV (fast) or by flood fill; the same numbers either way.
    """
    if fast:
        try:
            import cv2
        except ImportError:  # pragma: no cover - depends on the environment
            fast = False
    if fast:
        found = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        n, labels, stats, _ = found
        ys, xs = np.nonzero(labels)
        lab = labels[ys, xs]
        count = np.bincount(lab, minlength=n)
        sum_x = np.bincount(lab, weights=xs, minlength=n)
        sum_y = np.bincount(lab, weights=ys, minlength=n)
        return [
            (
                int(count[i]),
                float(sum_x[i]),
                float(sum_y[i]),
                int(stats[i, 0]),
                int(stats[i, 0] + stats[i, 2] - 1),
                int(stats[i, 1]),
                int(stats[i, 1] + stats[i, 3] - 1),
            )
            for i in range(1, n)
        ]
    h, w = mask.shape
    seen = np.zeros_like(mask, dtype=bool)
    out = []
    for y0, x0 in zip(*np.nonzero(mask), strict=True):
        if seen[y0, x0]:
            continue
        seen[y0, x0] = True
        stack = [(int(y0), int(x0))]
        n = sx = sy = 0
        left, right, top, bottom = int(x0), int(x0), int(y0), int(y0)
        while stack:
            y, x = stack.pop()
            n += 1
            sx += x
            sy += y
            left, right, top, bottom = min(left, x), max(right, x), min(top, y), max(bottom, y)
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    yy, xx = y + dy, x + dx
                    if 0 <= yy < h and 0 <= xx < w and mask[yy, xx] and not seen[yy, xx]:
                        seen[yy, xx] = True
                        stack.append((yy, xx))
        out.append((n, float(sx), float(sy), left, right, top, bottom))
    return out


def patch(imgs: list[np.ndarray], x: float, y: float) -> np.ndarray:
    """(9, P, P): the frames' RGB around (x, y) (edges repeated)."""
    size = net()["patch"]
    r = size // 2
    h, w = imgs[0].shape[:2]
    cx, cy = math.floor(x + 0.5), math.floor(y + 0.5)
    ys = np.clip(np.arange(cy - r, cy + r + 1), 0, h - 1)
    xs = np.clip(np.arange(cx - r, cx + r + 1), 0, w - 1)
    return np.concatenate([im[ys][:, xs].transpose(2, 0, 1) for im in imgs], 0)


def candidates(
    cur: np.ndarray,
    prev: np.ndarray,
    nxt: np.ndarray,
    court: np.ndarray,
    dilated: tuple[np.ndarray, np.ndarray] | None = None,
) -> list[tuple[float, float, int, float]]:
    """Ball candidates of a (scaled) frame (h, w, 3 RGB) given the frames GAP
    before and after it: (x, y, pixels, score), scaled pixels.

    dilated: dilate(prev), dilate(nxt), if already made.
    """
    g = grey(cur)
    c = cur.astype(np.int32)
    rise = None
    raw = []
    for k, other in enumerate((prev, nxt)):
        dx, dy = camera_shift(g, grey(other))
        raw.append(moved(other, dx, dy))
        d = moved(dilated[k] if dilated is not None else dilate(other), dx, dy)
        r = c - d.astype(np.int32)
        rise = r if rise is None else np.minimum(rise, r)
    assert rise is not None
    lum = luma(rise)
    mask = lum >= RISE
    h, w = mask.shape
    found = []
    for n, sx, sy, left, right, top, bottom in components(mask):
        if n > MAX_AREA * w * h:
            continue
        box = lum[top : bottom + 1, left : right + 1][mask[top : bottom + 1, left : right + 1]]
        found.append((-int(box.max()), sy / n, sx / n, n))
    found.sort()
    found = found[:MAX_CANDIDATES]
    if not found:
        return []
    imgs = [cur, raw[0], raw[1]]
    p = np.stack([patch(imgs, x, y) for _, y, x, _ in found]).astype(np.float64)
    p = (p - np.tile(court, 3)[None, :, None, None]) / net()["scale"]
    s = scores(p)
    return [(x, y, n, float(v)) for (_, y, x, n), v in zip(found, s, strict=True)]


class BallFinder:
    """Ball candidates in about ANALYSIS_FPS frames a second of the whole
    picture, fed one video frame at a time (RGB). Uses OpenCV to scale them."""

    def __init__(self, width: int, height: int) -> None:
        self.width, self.height = width, height
        self.scale = min(1.0, WORK_PX / max(width, height))
        self.frames: list[BallFrame] = []
        self._held: list[tuple[float, np.ndarray, np.ndarray]] = []  # t, frame, dilated
        self._courts: list[np.ndarray] = []
        self._count = 0
        self._last_t = -math.inf

    @property
    def court(self) -> np.ndarray:
        """The court's colour (RGB): the median of the samples so far."""
        return np.array([_lower_median(np.array(v)) for v in zip(*self._courts, strict=True)])

    def add(self, t: float, rgb: np.ndarray) -> None:
        if t - self._last_t < 0.9 / ANALYSIS_FPS:
            return
        self._last_t = t
        img = rgb
        if self.scale < 1:
            import cv2

            size = (round(self.width * self.scale), round(self.height * self.scale))
            img = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
        if self._count % COURT_EVERY == 0:
            self._courts.append(court_colour(img))
        self._count += 1
        self._held = [*self._held[-2 * GAP :], (t, img, dilate(img))]
        if len(self._held) == 2 * GAP + 1:
            self._look(GAP)
        elif len(self._held) <= GAP:
            self.frames.append(BallFrame(t, ()))  # nothing before it to compare with

    def finish(self) -> list[BallFrame]:
        """The frames so far; those in the last GAP frames have nothing after them."""
        done = {f.t for f in self.frames}
        for t, _, _ in self._held[-GAP:]:
            if t not in done:
                self.frames.append(BallFrame(t, ()))
        self._held = []
        return self.frames

    def _look(self, k: int) -> None:
        t, cur, _ = self._held[k]
        (_, prev, dp), (_, nxt, dn) = self._held[k - GAP], self._held[k + GAP]
        s = self.scale
        found = candidates(cur, prev, nxt, self.court, (dp, dn))
        blobs = tuple(
            Blob(x / s, y / s, n / (s * s), score) for x, y, n, score in found if score >= MIN_SCORE
        )
        self.frames.append(BallFrame(t, blobs))


# --- The people -----------------------------------------------------------------


def _hip_and_torso(kp: np.ndarray) -> tuple[float, float, float]:
    sx = (kp[11][0] + kp[12][0]) / 2
    sy = (kp[11][1] + kp[12][1]) / 2
    hx = (kp[23][0] + kp[24][0]) / 2
    hy = (kp[23][1] + kp[24][1]) / 2
    return float(hx), float(hy), float(math.hypot(sx - hx, sy - hy))


class _Poses:
    """Everyone's pose at a time: the nearest frame within POSE_WITHIN_S with a
    torso and a wrist (None if there is none)."""

    def __init__(self, people: list[PoseSequence]) -> None:
        self.people = people
        self._cache: dict[tuple[int, int], tuple[np.ndarray, float] | None] = {}

    def at(self, p: int, t: float) -> tuple[np.ndarray, float] | None:
        seq = self.people[p]
        f0 = round(t * seq.fps)
        key = (p, f0)
        if key not in self._cache:
            self._cache[key] = self._find(seq, f0)
        return self._cache[key]

    @staticmethod
    def _find(seq: PoseSequence, f0: int) -> tuple[np.ndarray, float] | None:
        for d in range(int(POSE_WITHIN_S * seq.fps) + 1):
            for f in (f0 - d, f0 + d) if d else (f0,):
                if 0 <= f < seq.num_frames:
                    kp = seq.keypoints[f]
                    torso = _hip_and_torso(kp)[2]
                    wrists = np.isfinite(kp[[_LEFT_WRIST, _RIGHT_WRIST]]).all(axis=1).any()
                    if math.isfinite(torso) and torso > 0 and wrists:
                        return kp, torso
        return None

    def hand(self, p: int, t: float, x: float, y: float) -> tuple[float, bool] | None:
        """Torso lengths from (x, y) to person p's nearer wrist, and whether above the knees."""
        a = self.at(p, t)
        if a is None:
            return None
        kp, torso = a
        ds = [
            math.hypot(x - kp[w][0], y - kp[w][1])
            for w in (_LEFT_WRIST, _RIGHT_WRIST)
            if np.isfinite(kp[w]).all()
        ]
        if not ds:
            return None
        knees = [kp[i][1] for i in (25, 26) if math.isfinite(kp[i][1])]
        knee = sum(knees) / len(knees) if knees else math.inf
        return min(ds) / torso, y <= knee

    def on_body(self, t: float, x: float, y: float) -> bool:
        for p in range(len(self.people)):
            a = self.at(p, t)
            if a is not None and _on_body(x, y, a[0], a[1]):
                return True
        return False


def _segment_distance(px: float, py: float, a: np.ndarray, b: np.ndarray) -> float:
    dx, dy = b[0] - a[0], b[1] - a[1]
    n = dx * dx + dy * dy
    u = 0.0 if n == 0 else max(0.0, min(1.0, ((px - a[0]) * dx + (py - a[1]) * dy) / n))
    return math.hypot(px - (a[0] + u * dx), py - (a[1] + u * dy))


def _on_body(x: float, y: float, kp: np.ndarray, torso: float) -> bool:
    if np.isfinite(kp[0]).all() and math.hypot(x - kp[0][0], y - kp[0][1]) <= HEAD_RADIUS * torso:
        return True
    for i, j in _LIMBS:
        if np.isfinite(kp[i]).all() and np.isfinite(kp[j]).all():
            if _segment_distance(x, y, kp[i], kp[j]) <= LIMB_RADIUS * torso:
                return True
    return False


# --- Tracks ---------------------------------------------------------------------

Point = tuple[float, float, float, float, float]  # t, x, y, score, area


class _Grid:
    """Candidates of a frame by square cells, for lookups near a point."""

    def __init__(self, blobs: list[Blob], cell: float) -> None:
        self.cell = cell
        self.blobs = blobs
        self.cells: dict[tuple[int, int], list[int]] = {}
        for k, b in enumerate(blobs):
            self.cells.setdefault((math.floor(b.x / cell), math.floor(b.y / cell)), []).append(k)

    def near(self, x: float, y: float, r: float) -> list[int]:
        c = self.cell
        out = []
        for gx in range(math.floor((x - r) / c), math.floor((x + r) / c) + 1):
            for gy in range(math.floor((y - r) / c), math.floor((y + r) / c) + 1):
                for k in self.cells.get((gx, gy), ()):
                    b = self.blobs[k]
                    if (b.x - x) ** 2 + (b.y - y) ** 2 <= r * r:
                        out.append(k)
        return out


def tracks(frames: list[tuple[float, list[Blob]]], width: int, height: int) -> list[list[Point]]:
    """The ball's paths: three candidates in a row moving evenly (the middle one
    a likely ball), extended both ways while a candidate is where it should be."""
    step = MAX_STEP * max(width, height)
    times = [t for t, _ in frames]
    blobs = [b for _, b in frames]
    grids = [_Grid(b, max(8.0, step / 2)) for b in blobs]
    used: list[set[int]] = [set() for _ in blobs]
    out: list[list[Point]] = []
    for i in range(1, len(blobs) - 1):
        if not blobs[i]:
            continue
        d1, d2 = times[i] - times[i - 1], times[i + 1] - times[i]
        if d1 <= 0 or d2 <= 0 or d1 > MAX_GAP_S or d2 > MAX_GAP_S:
            continue
        for k1 in sorted(range(len(blobs[i])), key=lambda k: -blobs[i][k].score):
            b1 = blobs[i][k1]
            if k1 in used[i] or b1.score < SEED_SCORE:
                continue
            best = None
            for k0 in grids[i - 1].near(b1.x, b1.y, step * d1 * ANALYSIS_FPS):
                if k0 in used[i - 1]:
                    continue
                b0 = blobs[i - 1][k0]
                vx, vy = (b1.x - b0.x) / d1, (b1.y - b0.y) / d1
                if math.hypot(vx, vy) / ANALYSIS_FPS < MIN_STEP_PX:
                    continue
                px, py = b1.x + vx * d2, b1.y + vy * d2
                tol = SEED_TOL[0] + SEED_TOL[1] * math.hypot(px - b0.x, py - b0.y)
                for k2 in grids[i + 1].near(px, py, tol):
                    if k2 in used[i + 1]:
                        continue
                    b2 = blobs[i + 1][k2]
                    err = math.hypot(b2.x - px, b2.y - py) / 2 - 0.5 * (b0.score + b2.score)
                    if best is None or err < best[0]:
                        best = (err, k0, k2)
            if best is None:
                continue
            path = {i - 1: best[1], i: k1, i + 1: best[2]}
            for direction in (1, -1):
                _extend(path, direction, times, blobs, grids, used)
            if len(path) >= MIN_TRACK:
                for j, k in path.items():
                    used[j].add(k)
                out.append(
                    [
                        (times[j], b.x, b.y, b.score, b.area)
                        for j, k in sorted(path.items())
                        for b in [blobs[j][k]]
                    ]
                )
    return out


def _extend(path, direction, times, blobs, grids, used) -> None:
    keys = sorted(path)
    last, prev = (keys[-1], keys[-2]) if direction == 1 else (keys[0], keys[1])
    j = last
    while (
        0 <= j + direction < len(blobs)
        and abs(times[j + direction] - times[last]) <= MAX_GAP_S + 1e-9
    ):
        j += direction
        pl, pp = blobs[last][path[last]], blobs[prev][path[prev]]
        vx = (pl.x - pp.x) / (times[last] - times[prev])
        vy = (pl.y - pp.y) / (times[last] - times[prev])
        dt = times[j] - times[last]
        px, py = pl.x + vx * dt, pl.y + vy * dt
        r = GATE[0] + GATE[1] * math.hypot(vx, vy) * abs(dt)
        best = None
        for q in grids[j].near(px, py, r):
            if q in used[j]:
                continue
            b = blobs[j][q]
            d = math.hypot(b.x - px, b.y - py) - 0.5 * b.score
            if best is None or d < best[0]:
                best = (d, q)
        if best is None:
            continue
        path[j] = best[1]
        prev, last = last, j


def _smooth(head: list[Point]) -> bool:
    """Whether the points lie on a parabola in time (each of x and y)."""
    t = np.array([p[0] for p in head]) - head[0][0]
    a = np.stack([np.ones_like(t), t, t * t], axis=1)
    res = 0.0
    for k in (1, 2):
        v = np.array([p[k] for p in head])
        c = np.linalg.solve(a.T @ a, a.T @ v)
        res += float(((v - a @ c) ** 2).sum())
    xs = np.array([p[1] for p in head])
    ys = np.array([p[2] for p in head])
    step = float(np.hypot(np.diff(xs), np.diff(ys)).mean())
    return math.sqrt(res / len(head)) <= SMOOTH[0] + SMOOTH[1] * step


# --- Hits -------------------------------------------------------------------------


@dataclass
class _Event:
    t: float
    person: int
    reach: float
    track: list[Point]
    size: float = 0.0


def hits(frames: list[BallFrame], people: list[PoseSequence]) -> list[Hit]:
    """Who sent the ball away, and when, over everyone on court (in time order)."""
    return Rally(frames, people).hits()


class Rally:
    """The ball's paths among the people on court: who hit it, and when it came
    back from someone not followed."""

    def __init__(self, frames: list[BallFrame], people: list[PoseSequence]) -> None:
        self.people = people
        self.poses = _Poses(people)
        self.paths = paths(frames, people, self.poses) if people else []

    def hits(self) -> list[Hit]:
        """Who sent the ball away, and when (in time order)."""
        events = [e for tr in self.paths for e in [_leaving(tr, self.poses)] if e is not None]
        events.sort(key=lambda e: (e.t, e.person))
        events = _not_continued(_not_down(_one_per_person(events)), self.poses)
        events = _not_tosses(events, self.poses, self.paths)
        kept: list[_Event] = []
        for e in sorted(events, key=lambda e: e.reach):
            if not any(abs(e.t - k.t) <= ONE_AT_A_TIME_S for k in kept):
                kept.append(e)
        kept.sort(key=lambda e: (e.t, e.person))
        return [
            Hit(e.t, e.person, e.reach, tuple((p[0], p[1], p[2]) for p in e.track), e.size)
            for e in kept
        ]

    def going(self, track, p: int) -> float | None:
        """How fast the ball gets farther from person p's hips along the track
        (torso lengths a second, negative: nearer), None when p is seen at too
        few of its points."""
        seen = self._seen(track, p)
        return _slope([s[0] for s in seen], [s[1] for s in seen]) if len(seen) >= 4 else None

    def _seen(self, track, p: int) -> list[tuple[float, float, float]]:
        """(t, torso lengths from person p's hips, their torso length) along the
        track, where p is seen."""
        out = []
        for q in track:
            a = self.poses.at(p, q[0])
            if a is not None:
                hx, hy, torso = _hip_and_torso(a[0])
                out.append((q[0], math.hypot(q[1] - hx, q[2] - hy) / torso, torso))
        return out

    def coming(self, track, p: int) -> bool:
        """Whether the track is the ball coming back to person p: likely the
        ball, long enough, moving, and getting nearer to them fast enough."""
        if len(track) < BACK_POINTS or _median([q[3] for q in track]) < BACK_SCORE:
            return False
        seen = self._seen(track, p)
        if len(seen) < 4:
            return False
        moved = math.hypot(track[-1][1] - track[0][1], track[-1][2] - track[0][2])
        if moved < BACK_TRAVEL * _median([s[2] for s in seen]):
            return False
        return _slope([s[0] for s in seen], [s[1] for s in seen]) <= -AWAY_SPEED

    def sent(self, p: int, t: float) -> list[Point] | None:
        """The ball sent away by person p swinging at t, when the swing gave no
        hit: a likely track of it that starts by their hand about then and
        goes away from them (the first, None if there is none)."""
        for tr in self.paths:
            t0, x0, y0 = tr[0][:3]
            if not t + SENT_FROM_S[0] <= t0 <= t + SENT_FROM_S[1]:
                continue
            if _median([q[3] for q in tr]) < SENT_SCORE:
                continue
            h = self.poses.hand(p, t0, x0, y0)
            if h is None or h[0] > REACH:
                continue
            v = self.going(tr, p)
            if v is not None and v >= AWAY_SPEED:
                return tr
        return None

    def came_back(self, p: int, side: list[float], other: list[float]) -> list[float]:
        """When someone not followed sent the ball back to person p's side:
        side are the times p's side hit it, other those someone followed on
        the other side did. Between two hits of p's side at most RALLY_S apart
        the ball went over and back once: when no one followed hit it then and
        a track of it is seen coming back to p (from COME_BACK_S after the
        first), the start of the first such track."""
        side = sorted(side)
        back = sorted(tr[0][0] for tr in self.paths if self.coming(tr, p))
        out = []
        for a, b in zip(side[:-1], side[1:], strict=True):
            if b - a > RALLY_S or any(a < t < b for t in other):
                continue
            first = next((t for t in back if a + COME_BACK_S <= t < b), None)
            if first is not None:
                out.append(first)
        return out


def paths(frames: list[BallFrame], people: list[PoseSequence], poses: _Poses | None = None):
    """The tracks hits looks at: of the candidates not on anyone's body, those
    away from the picture's edges."""
    if not people:
        return []
    poses = poses or _Poses(people)
    width, height = people[0].width, people[0].height
    seen = [(f.t, [b for b in f.blobs if not poses.on_body(f.t, b.x, b.y)]) for f in frames]
    return [tr for tr in tracks(seen, width, height) if _inside(tr, width, height)]


def _median(xs: list[float]) -> float:
    """The middle value (of an even count, the mean of the middle two), as ball.js has it."""
    v = sorted(xs)
    m = len(v) // 2
    return v[m] if len(v) % 2 else (v[m - 1] + v[m]) / 2


def _slope(ts: list[float], ys: list[float]) -> float:
    """The least-squares line's slope, in the same order of arithmetic as ball.js."""
    n = len(ts)
    mt = 0.0
    my = 0.0
    for t, y in zip(ts, ys, strict=True):  # not sum(): it compensates, ball.js does not
        mt += t
        my += y
    mt /= n
    my /= n
    num = 0.0
    den = 0.0
    for t, y in zip(ts, ys, strict=True):
        num += (t - mt) * (y - my)
        den += (t - mt) * (t - mt)
    return num / den if den > 0 else 0.0


def _inside(track: list[Point], width: int, height: int) -> bool:
    mx, my = EDGE * width, EDGE * height

    def ok(p: Point) -> bool:
        return mx <= p[1] <= width - mx and my <= p[2] <= height - my

    return ok(track[0]) and sum(ok(p) for p in track) >= 0.8 * len(track)


def _leaving(track: list[Point], poses: _Poses) -> _Event | None:
    """The person the track leaves (nearest hand where it started), if any."""
    t0, x0, y0 = track[0][:3]
    travel = max(math.hypot(p[1] - x0, p[2] - y0) for p in track)
    head = track[:8]
    if len(track) < MIN_TRACK or travel < MIN_TRAVEL_PX or not _smooth(head):
        return None
    t1, x1, y1 = head[min(3, len(head) - 1)][:3]
    vx, vy = (x1 - x0) / (t1 - t0), (y1 - y0) / (t1 - t0)
    best = None
    for p in range(len(poses.people)):
        back = []
        for k in range(math.floor(BACK_S * ANALYSIS_FPS + 1e-9) + 1):
            s = k / ANALYSIS_FPS
            h = poses.hand(p, t0 - s, x0 - vx * s, y0 - vy * s)
            if h is not None and h[1]:
                back.append((h[0], t0 - s))
        if not back:
            continue
        d0, tc = min(back)
        a = poses.at(p, tc)
        if d0 > REACH or a is None or travel < MIN_TRAVEL * a[1]:
            continue
        away = 0.0
        for t, x, y, *_ in track[1 : LOOK + 1]:
            h = poses.hand(p, t, x, y)
            if h is not None:
                away = max(away, h[0] - d0)
        if away < AWAY:
            continue
        if best is None or d0 < best.reach:
            best = _Event(tc, p, d0, track, float(np.median([q[4] for q in head])) / a[1] ** 2)
    if best is not None:
        start = poses.hand(best.person, t0, x0, y0)
        if start is None or not start[1]:
            return None  # the ball starts below the knees: off the ground
    return best


def _not_continued(events: list[_Event], poses: _Poses) -> list[_Event]:
    """Without the hits that are the rest of an earlier hit's ball: the same
    person within AGAIN_S, starting where it was last seen (_caught)."""
    out: list[_Event] = []
    last: list[_Event] = []  # the last piece of each kept hit's ball
    for e in events:
        k = next(
            (
                k
                for k, f in enumerate(out)
                if f.person == e.person and 0 < e.t - f.t <= AGAIN_S and _caught(last[k], e, poses)
            ),
            None,
        )
        if k is None:
            out.append(e)
            last.append(e)
        else:
            last[k] = e
    return out


def _one_per_person(events: list[_Event]) -> list[_Event]:
    out: list[_Event] = []
    for e in events:
        if not any(f.person == e.person and abs(e.t - f.t) <= SAME_PERSON_S for f in out):
            out.append(e)
    return out


def _direction(e: _Event) -> tuple[float, float]:
    tr = e.track
    k = min(3, len(tr) - 1)
    return tr[k][1] - tr[0][1], tr[k][2] - tr[0][2]


def _upright(e: _Event, up: bool) -> bool:
    """Whether the ball was sent straight up (or down)."""
    dx, dy = _direction(e)
    return (dy < 0 if up else dy > 0) and abs(dx) <= TOSS_SLANT * abs(dy)


def _not_tosses(events: list[_Event], poses: _Poses, tracks: list[list[Point]]) -> list[_Event]:
    """Without the toss of a serve: the ball sent straight up, or seen coming
    back to the same person (_caught), then sent away by them within TOSS_S.
    A ball seen in pieces (_last_seen) is taken for a toss only when that next
    hit starts above their head, as a serve does: lost from sight, it may as
    well have gone over the net and come back."""
    out = []
    for i, e in enumerate(events):
        after = [f for f in events[i + 1 :] if 0 < f.t - e.t <= TOSS_S]
        if after and after[0].person == e.person:
            f = after[0]
            if _upright(e, up=True) or _caught(e, f, poses):
                continue
            end = _last_seen(e, tracks, poses, f.track[0][0])
            if _above_head(f, poses) and _same_ball(end, f.track[0], f.person, poses):
                continue
        out.append(e)
    return out


def _above_head(f: _Event, poses: _Poses) -> bool:
    """Whether f's ball starts above the hitter's head."""
    t, _, y = f.track[0][:3]
    a = poses.at(f.person, t)
    return a is not None and bool(np.isfinite(a[0][0]).all()) and y < a[0][0][1]


def _caught(e: _Event, f: _Event, poses: _Poses) -> bool:
    """Whether e's ball was last seen where f's starts, just before: the same
    ball, back with the person who sent it away."""
    return _same_ball(e.track[-1], f.track[0], f.person, poses)


def _same_ball(end: Point, start: Point, person: int, poses: _Poses) -> bool:
    """Whether a ball last seen at end is the one seen from start: just after
    (CAUGHT_S), near (CAUGHT_REACH of the person's torso lengths)."""
    t0, x0, y0 = end[:3]
    t1, x1, y1 = start[:3]
    a = poses.at(person, t1)
    if a is None or not 0 <= t1 - t0 <= CAUGHT_S:
        return False
    return math.hypot(x1 - x0, y1 - y0) <= CAUGHT_REACH * a[1]


def _last_seen(e: _Event, tracks: list[list[Point]], poses: _Poses, before: float) -> Point:
    """Where e's ball was last seen before the time `before`: the end of its
    track, or of the tracks going on from there (_same_ball: lost for a
    moment, such as a toss seen going up, then coming down)."""
    end = e.track[-1]
    while True:
        more = next(
            (
                tr
                for tr in tracks
                if end[0] < tr[0][0] < before and _same_ball(end, tr[0], e.person, poses)
            ),
            None,
        )
        if more is None:
            return end
        end = more[-1]


def _not_down(events: list[_Event]) -> list[_Event]:
    """Without the ball sent straight down: bounced before a serve, dropped.
    (No hit in the evaluation videos went straight down.)"""
    return [e for e in events if not _upright(e, up=False)]


# --- Bounces ----------------------------------------------------------------------
#
# The ball meets the ground where its path turns up sharply: falling before,
# rising after (in the picture, on top of the ground's own steady motion). Seen
# as a kink in a track, or one track ending and the next starting where the
# two meet. With the court's homography the turn is in metres a second (by how
# many pixels a metre across the court is there), and where it bounced on the
# court is known: the bounce lies on the ground.

BOUNCE_FIT_S = 0.2  # the path before and after a bounce: parabolas fitted over this long
BOUNCE_POINTS = 4  # candidates, at least, each side
BOUNCE_JOIN_S = 0.2  # a track ending this long before the next starts, at most
BOUNCE_JOIN_M = 0.6  # where the two meet: this far apart across, at most (+ 3 px)
MIN_TURN_MS = 2.5  # m/s: the ball's fall turned into a rise, by this much at least
BOUNCE_CLEAR_S = 0.15  # not a bounce this near a hit (the racket turns it too)
BOUNCE_MARGIN_M = 2.0  # on the court, or this near (a turn farther out: someone hitting it)
SAME_BOUNCE_S = 0.3


@dataclass(frozen=True)
class Bounce:
    t: float
    x: float  # picture pixels
    y: float
    court: tuple[float, float]  # metres (court.py)
    turn: float  # m/s


def _fit(points: list[Point], t0: float, k: int, degree: int) -> list[float] | None:
    """Least-squares polynomial (degree 1 or 2) of coordinate k against time
    from t0: its coefficients, lowest first (None if they cannot be found)."""
    m = degree + 1
    a = [[0.0] * (m + 1) for _ in range(m)]
    for p in points:
        s = p[0] - t0
        pw = [1.0, s, s * s][:m]
        for i in range(m):
            for j in range(m):
                a[i][j] += pw[i] * pw[j]
            a[i][m] += pw[i] * p[k]
    for c in range(m):
        piv = c
        for r in range(c + 1, m):
            if abs(a[r][c]) > abs(a[piv][c]):
                piv = r
        if abs(a[piv][c]) < 1e-12:
            return None
        a[c], a[piv] = a[piv], a[c]
        for r in range(c + 1, m):
            f = a[r][c] / a[c][c]
            for j in range(c, m + 1):
                a[r][j] -= f * a[c][j]
    x = [0.0] * m
    for r in range(m - 1, -1, -1):
        v = a[r][m]
        for j in range(r + 1, m):
            v -= a[r][j] * x[j]
        x[r] = v / a[r][r]
    return x


def _ground_scale(
    G: list[float], H: list[float], x: float, y: float
) -> tuple[tuple[float, float], float]:
    """Where a picture point is on the ground (metres), and how many pixels a
    metre across the court is there."""
    gx, gy = project(G, x, y)
    a = project(H, gx - 0.5, gy)
    b = project(H, gx + 0.5, gy)
    return (gx, gy), math.hypot(b[0] - a[0], b[1] - a[1])


def _bounce_at(
    before: list[Point], after: list[Point], t0: float, H, G, lo: float, hi: float, join: bool
):
    """The bounce where the path `before` turns into `after` (parabolas in time
    fitted to each), if the two meet between lo and hi and it turns up enough
    there."""
    if len(before) < BOUNCE_POINTS or len(after) < BOUNCE_POINTS:
        return None
    fa, fb = _fit(before, t0, 2, 2), _fit(after, t0, 2, 2)
    if fa is None or fb is None:
        return None
    qa, qb, qc = fb[2] - fa[2], fb[1] - fa[1], fb[0] - fa[0]
    if abs(qa) < 1e-9:
        if qb == 0:
            return None
        roots = [-qc / qb]
    else:
        disc = qb * qb - 4 * qa * qc
        if disc < 0:
            return None
        r = math.sqrt(disc)
        roots = [(-qb - r) / (2 * qa), (-qb + r) / (2 * qa)]
    roots = [v for v in roots if lo - t0 <= v <= hi - t0]
    if not roots:
        return None
    dt = min(roots, key=abs)
    va, vb = fa[1] + 2 * fa[2] * dt, fb[1] + 2 * fb[2] * dt
    if va <= vb:
        return None
    xa, xb = _fit(before, t0, 1, 1), _fit(after, t0, 1, 1)
    if xa is None or xb is None:
        return None
    x_a, x_b = xa[0] + xa[1] * dt, xb[0] + xb[1] * dt
    x, y = (x_a + x_b) / 2, fa[0] + fa[1] * dt + fa[2] * dt * dt
    court, scale = _ground_scale(G, H, x, y)
    if not scale > 0 or not math.isfinite(scale):
        return None
    if join and abs(x_a - x_b) > BOUNCE_JOIN_M * scale + 3:
        return None
    turn = (va - vb) / scale
    if turn < MIN_TURN_MS:
        return None
    return Bounce(t0 + dt, x, y, court, turn)


def bounces(tracks: list[list[Point]], H: list[float], hits: list[float]) -> list[Bounce]:
    """Where and when the ball bounced on the court (H: the court's homography,
    court metres to picture pixels, court.find_court), not near the times of
    hits; in time order."""
    G = invert(H)
    found: list[Bounce] = []
    # Kinks in a track.
    for tr in tracks:
        for i in range(len(tr)):
            t = tr[i][0]
            before = [p for p in tr if t - BOUNCE_FIT_S - 1e-9 <= p[0] <= t]
            after = [p for p in tr if t <= p[0] <= t + BOUNCE_FIT_S + 1e-9]
            lo = tr[max(0, i - 1)][0]
            hi = tr[min(len(tr) - 1, i + 1)][0]
            b = _bounce_at(before, after, t, H, G, lo, hi, False)
            if b:
                found.append(b)
    # One track ending where the next starts.
    for a in tracks:
        for c in tracks:
            gap = c[0][0] - a[-1][0]
            if not 0 < gap <= BOUNCE_JOIN_S:
                continue
            end = a[-1][0]
            before = [p for p in a if p[0] >= end - BOUNCE_FIT_S - 1e-9]
            after = [p for p in c if p[0] <= c[0][0] + BOUNCE_FIT_S + 1e-9]
            b = _bounce_at(before, after, end, H, G, end - 0.05, c[0][0] + 0.05, True)
            if b:
                found.append(b)
    mx, my = DOUBLES_HALF_WIDTH + BOUNCE_MARGIN_M, HALF_LENGTH + BOUNCE_MARGIN_M
    found = [
        b
        for b in found
        if abs(b.court[0]) <= mx
        and abs(b.court[1]) <= my
        and all(abs(b.t - h) >= BOUNCE_CLEAR_S for h in hits)
    ]
    # One a moment: the sharpest turn.
    found.sort(key=lambda b: (-b.turn, b.t))
    kept: list[Bounce] = []
    for b in found:
        if all(abs(b.t - k.t) >= SAME_BOUNCE_S for k in kept):
            kept.append(b)
    return sorted(kept, key=lambda b: b.t)


# --- Saving -----------------------------------------------------------------------


def frames_to_array(frames: list[BallFrame]) -> tuple[np.ndarray, np.ndarray]:
    """(times (n,), blobs (m, 5): frame number, x, y, area, score), for saving."""
    times = np.array([f.t for f in frames], dtype=np.float64)
    rows = [(k, b.x, b.y, b.area, b.score) for k, f in enumerate(frames) for b in f.blobs]
    return times, np.array(rows, dtype=np.float64).reshape(-1, 5)


def frames_from_array(times: np.ndarray, rows: np.ndarray) -> list[BallFrame]:
    per: list[list[Blob]] = [[] for _ in times]
    for k, x, y, area, score in rows:
        per[int(k)].append(Blob(float(x), float(y), float(area), float(score)))
    return [BallFrame(float(t), tuple(b)) for t, b in zip(times, per, strict=True)]


assert NUM_LANDMARKS == 33

if __name__ == "__main__":
    PHONE_NET.write_text(phone_net(), encoding="utf-8", newline="\n")
    print(f"wrote {PHONE_NET}")
