"""The ball near the player, and whether a swing sent it away.

A swing is a hit when the ball is seen leaving the racket: three detections in
consecutive frames, evenly spaced on a line, moving away from the hands; or a
ball coming to the racket whose path turns there (after a hard hit the ball is
often seen only once more, a blurred streak, before it is gone).

The ball is a small optic-yellow blob near the player. In each analysed frame
(about 30 a second) the region around the player is scaled so that a torso is
TORSO_PX pixels tall. Ball pixels are yellow, or turn yellower than the same
pixel in the frames before and after (a fast, blurred ball over any
background). Blobs that stay put (yellow things in the background, balls on
the ground), on the body (a yellow shirt, neon shoes) or of the wrong size are
not the ball.

Everything here is done the same way by the phone app (phone/core/ball.js).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .pose import NUM_LANDMARKS, PoseSequence

ANALYSIS_FPS = 30.0  # frames looked at per second of video (at most)
TORSO_PX = 50.0  # the region is scaled so a torso is this many pixels (never enlarged)
REGION = (5.0, 7.0, 4.0)  # torso lengths from the hips: to each side, up, down

# Colours (0..255 RGB of the scaled region).
YELLOW_MIN = 45  # min(red, green) - blue of a ball pixel
GREEN_MIN = 90
RED_PER_GREEN = (55, 125)  # red is 55..125% of green
MOVED_YELLOW_MIN = 30  # a pixel that turned this much yellower than before and after
MOVED_GREEN_MIN = 25  # ... and greener by this much

SIZE_RANGE = (0.07, 0.45)  # blob diameter in torso lengths
MAX_ASPECT = 5.0  # longest side / shortest side of a blob's box (a blurred streak is long)
LIMB_RADIUS = 0.2  # torso lengths around the arms, legs and torso: the body, not the ball
HEAD_RADIUS = 0.45
STILL_S = 0.1  # torso lengths: a blob with one this near in the frames around is not moving

# Tracks: three blobs in consecutive analysed frames make a seed, extended
# both ways. Positions are predicted by time: on the phone a frame is now and
# then skipped.
SEED_SPAN = (0.2, 6.0)  # torso lengths from the first to the third, two frames apart
SEED_BEND = (0.1, 0.15)  # the middle one within a + b * span of where it should be
SEED_SIZES = 3.0  # largest / smallest blob
GATE = (0.3, 0.3)  # the next blob within a torso lengths + b * the last step of the prediction
MAX_STEP_S = 2.5 / ANALYSIS_FPS  # frames farther apart are not joined (one may be missing)

# A hit, around a swing's contact time.
WINDOW_S = (-0.35, 0.45)  # ball frames looked at
CONTACT_S = (-0.2, 0.3)  # where the ball leaves (or turns) the pose contact may be early
REACH = 2.5  # torso lengths from a wrist: the racket's reach
AWAY = 0.5  # torso lengths the ball gets farther from the hands ...
AWAY_FRAMES = 3  # ... in this many frames (on a serve the hand follows the ball a while)
LEAVE_SPEED = 12.0  # torso lengths per second
TURN_OFF = 1.2  # torso lengths from where the ball was going
TURN_JUMP = 3.0  # torso lengths per frame (1 / ANALYSIS_FPS), at most
TURN_SIZES = 2.0
TURN_ASPECT = 3.0

_LEFT_WRIST, _RIGHT_WRIST = 15, 16
_LIMBS = [
    (11, 13), (13, 15), (12, 14), (14, 16),  # arms
    (23, 25), (25, 27), (24, 26), (26, 28),  # legs
    (11, 12), (23, 24), (11, 23), (12, 24),  # torso
    (27, 31), (28, 32), (27, 29), (28, 30),  # feet
    (15, 19), (16, 20), (15, 17), (16, 18),  # hands
]  # fmt: skip


@dataclass(frozen=True)
class Box:
    """The region looked at: frame pixels x0, y0, width, height, scaled by scale."""

    x0: int
    y0: int
    width: int
    height: int
    scale: float
    hip_x: float  # where the player was when the box was made
    hip_y: float
    torso: float

    @property
    def size(self) -> tuple[int, int]:
        """Width and height of the scaled region."""
        return max(1, round(self.width * self.scale)), max(1, round(self.height * self.scale))


@dataclass(frozen=True)
class Blob:
    x: float  # centre, frame pixels
    y: float
    size: float  # diameter of a disc of the same area, torso lengths
    aspect: float  # longest side / shortest side of its box


@dataclass(frozen=True)
class BallFrame:
    t: float  # seconds
    blobs: tuple[Blob, ...]


def _hip_and_torso(kp: np.ndarray) -> tuple[float, float, float]:
    sx = (kp[11][0] + kp[12][0]) / 2
    sy = (kp[11][1] + kp[12][1]) / 2
    hx = (kp[23][0] + kp[24][0]) / 2
    hy = (kp[23][1] + kp[24][1]) / 2
    return float(hx), float(hy), float(math.hypot(sx - hx, sy - hy))


def ball_box(kp: np.ndarray, width: int, height: int, current: Box | None = None) -> Box | None:
    """The region to look for the ball in, around the player's pose kp (33, 2).

    The current box is kept while the player stays near where it was made and
    about the same size, so that consecutive frames can be compared.
    """
    hx, hy, torso = _hip_and_torso(kp)
    if not (math.isfinite(hx) and math.isfinite(hy) and math.isfinite(torso)) or torso < 8:
        return None
    if (
        current is not None
        and math.hypot(hx - current.hip_x, hy - current.hip_y) <= 0.75 * current.torso
        and 0.8 <= torso / current.torso <= 1.25
    ):
        return current
    side, up, down = REGION
    x0 = max(0, math.floor(hx - side * torso))
    x1 = min(width, math.ceil(hx + side * torso))
    y0 = max(0, math.floor(hy - up * torso))
    y1 = min(height, math.ceil(hy + down * torso))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    return Box(x0, y0, x1 - x0, y1 - y0, min(1.0, TORSO_PX / torso), hx, hy, torso)


def ball_pixels(
    cur: np.ndarray, prev: np.ndarray | None = None, nxt: np.ndarray | None = None
) -> np.ndarray:
    """(h, w) bool: pixels of the scaled region (h, w, 3 RGB) that look like the ball."""
    c = cur.astype(np.int32)
    r, g, b = c[..., 0], c[..., 1], c[..., 2]
    lo, hi = RED_PER_GREEN
    out = (
        (np.minimum(r, g) - b >= YELLOW_MIN)
        & (g >= GREEN_MIN)
        & (100 * r >= lo * g)
        & (100 * r <= hi * g)
    )
    if prev is None or nxt is None:
        return out
    turned = np.ones_like(out)
    for other in (prev, nxt):
        d = c - other.astype(np.int32)
        turned &= np.minimum(d[..., 0], d[..., 1]) - np.maximum(d[..., 2], 0) >= MOVED_YELLOW_MIN
        turned &= d[..., 1] >= MOVED_GREEN_MIN
    return out | turned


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


def find_blobs(
    cur: np.ndarray,
    box: Box,
    kp: np.ndarray,
    prev: np.ndarray | None = None,
    nxt: np.ndarray | None = None,
) -> list[Blob]:
    """Ball-like blobs in a frame's scaled region (h, w, 3 RGB), in frame pixels.

    prev and nxt are the same region in the analysed frames before and after
    (None where the region moved): with them, a fast blurred ball is found too.
    kp is the player's pose (33, 2) in this frame.
    """
    mask = ball_pixels(cur, prev, nxt)
    _, _, torso = _hip_and_torso(kp)
    if not math.isfinite(torso) or torso <= 0:
        torso = box.torso
    blobs = []
    for n, sx, sy, left, right, top, bottom in components(mask):
        size = 2 * math.sqrt(n / math.pi) / (box.scale * torso)
        bw, bh = right - left + 1, bottom - top + 1
        aspect = max(bw, bh) / min(bw, bh)
        if not (SIZE_RANGE[0] <= size <= SIZE_RANGE[1]) or aspect > MAX_ASPECT:
            continue
        x = box.x0 + (sx / n + 0.5) / box.scale
        y = box.y0 + (sy / n + 0.5) / box.scale
        if not _on_body(x, y, kp, torso):
            blobs.append(Blob(x, y, size, aspect))
    blobs.sort(key=lambda b: (b.y, b.x))
    return blobs


class BallFinder:
    """Ball blobs in about ANALYSIS_FPS frames a second, fed one video frame at a time.

    The region around the player comes from the pose in the previous analysed
    frame (as on the phone, where it is cut before the pose model has run).
    Uses OpenCV to scale the regions.
    """

    def __init__(self, width: int, height: int) -> None:
        self.width, self.height = width, height
        self.frames: list[BallFrame] = []
        self._box: Box | None = None
        self._last_kp: np.ndarray | None = None
        self._last_t = -math.inf
        self._held: list[tuple[float, Box, np.ndarray, np.ndarray]] = []  # t, box, pose, region

    def add(self, t: float, rgb: np.ndarray, kp: np.ndarray) -> None:
        """A video frame at t seconds (h, w, 3 RGB) and the player's pose in it (33, 2)."""
        import cv2

        if t - self._last_t < 0.9 / ANALYSIS_FPS:
            return
        self._last_t = t
        last = self._last_kp
        if np.isfinite(kp).all(axis=1).sum() >= 4:
            self._last_kp = kp
        box = ball_box(last, self.width, self.height, self._box) if last is not None else None
        self._box = box
        if box is None:
            self.finish()
            return
        cut = rgb[box.y0 : box.y0 + box.height, box.x0 : box.x0 + box.width]
        region = cv2.resize(cut, box.size, interpolation=cv2.INTER_AREA) if box.scale < 1 else cut
        item = (t, box, kp, region)
        if self._held:
            self._flush(item)
        self._held = [*self._held[-1:], item]

    def finish(self) -> list[BallFrame]:
        if self._held:
            self._flush(None)
            self._held = []
        return self.frames

    def _flush(self, after: tuple | None) -> None:
        t, box, kp, region = self._held[-1]
        before = self._held[-2] if len(self._held) > 1 else None
        prev = before[3] if before is not None and before[1] is box else None
        nxt = after[3] if after is not None and after[1] is box else None
        self.frames.append(BallFrame(t, tuple(find_blobs(region, box, kp, prev, nxt))))


# --- Was a ball hit? --------------------------------------------------------


@dataclass
class _Frames:
    """The ball frames around one swing, with the player's body in each."""

    t: list[float]
    blobs: list[list[Blob]]
    wrists: list[tuple[np.ndarray, np.ndarray]]
    torso: list[float]
    knee_y: list[float]


def _body(seq: PoseSequence, t: float) -> tuple[tuple[np.ndarray, np.ndarray], float, float]:
    f = min(max(round(t * seq.fps), 0), seq.num_frames - 1)
    kp = seq.keypoints[f]
    _, _, torso = _hip_and_torso(kp)
    knees = [y for y in (kp[25][1], kp[26][1]) if math.isfinite(y)]
    knee_y = sum(knees) / len(knees) if knees else math.nan
    return (kp[_LEFT_WRIST], kp[_RIGHT_WRIST]), torso, knee_y


def _window(frames: list[BallFrame], seq: PoseSequence, contact_s: float) -> _Frames:
    lo, hi = WINDOW_S
    w = _Frames([], [], [], [], [])
    for fr in frames:
        if contact_s + lo <= fr.t <= contact_s + hi:
            wrists, torso, knee_y = _body(seq, fr.t)
            w.t.append(fr.t)
            w.blobs.append(list(fr.blobs))
            w.wrists.append(wrists)
            w.torso.append(torso)
            w.knee_y.append(knee_y)
    return w


def _moving(w: _Frames) -> list[list[Blob]]:
    """Blobs with no blob at the same spot one or two frames before or after."""
    out = []
    for k, blobs in enumerate(w.blobs):
        torso = w.torso[k] if math.isfinite(w.torso[k]) else 50.0
        near = [
            o for j in (k - 2, k - 1, k + 1, k + 2) if 0 <= j < len(w.blobs) for o in w.blobs[j]
        ]
        out.append(
            [
                b
                for b in blobs
                if all(math.hypot(b.x - o.x, b.y - o.y) > STILL_S * torso for o in near)
            ]
        )
    return out


def _tracks(
    blobs: list[list[Blob]], torsos: list[float], times: list[float]
) -> list[list[tuple[int, Blob]]]:
    """Ball paths: seeds of three blobs in a row moving evenly, extended both ways."""
    tracks: list[list[tuple[int, Blob]]] = []
    used: set[tuple[int, int]] = set()
    for k in range(len(blobs) - 2):
        torso = torsos[k + 1]
        if not math.isfinite(torso):
            continue
        if times[k + 1] - times[k] > MAX_STEP_S or times[k + 2] - times[k + 1] > MAX_STEP_S:
            continue
        for ia, a in enumerate(blobs[k]):
            if (k, ia) in used:
                continue
            seed = _seed(blobs, times, k, a, torso)
            if seed is None:
                continue
            track = {k: (ia, a), k + 1: seed[0], k + 2: seed[1]}
            for direction in (1, -1):
                _extend(track, blobs, times, direction, torso, used)
            for kk, (ii, _) in track.items():
                used.add((kk, ii))
            tracks.append([(kk, track[kk][1]) for kk in sorted(track)])
    return tracks


def _seed(blobs, times, k, a, torso):
    # Blobs already on a path may start another: a stray seed can take a
    # ball's later blobs, and the ball's own path must still be found.
    lo, hi = SEED_SPAN
    u = (times[k + 1] - times[k]) / (times[k + 2] - times[k])  # where the middle one is due
    frames = (times[k + 2] - times[k]) * ANALYSIS_FPS / 2  # 1 when no frame is missing
    for ic, c in enumerate(blobs[k + 2]):
        span = math.hypot(c.x - a.x, c.y - a.y) / torso
        if not lo <= span / frames <= hi:
            continue
        mx, my = a.x + u * (c.x - a.x), a.y + u * (c.y - a.y)
        for ib, b in enumerate(blobs[k + 1]):
            if math.hypot(b.x - mx, b.y - my) / torso > SEED_BEND[0] + SEED_BEND[1] * span:
                continue
            sizes = sorted((a.size, b.size, c.size))
            if sizes[2] > SEED_SIZES * sizes[0]:
                continue
            return (ib, b), (ic, c)
    return None


def _extend(track, blobs, times, direction, torso, used) -> None:
    while True:
        keys = sorted(track)
        k1, k2 = (keys[-2], keys[-1]) if direction == 1 else (keys[1], keys[0])
        p1, p2 = track[k1][1], track[k2][1]
        nk = k2 + direction
        if not 0 <= nk < len(blobs) or abs(times[nk] - times[k2]) > MAX_STEP_S:
            return
        f = (times[nk] - times[k2]) / (times[k2] - times[k1])  # 1 for evenly spaced frames
        px, py = p2.x + f * (p2.x - p1.x), p2.y + f * (p2.y - p1.y)
        gate = GATE[0] * torso + GATE[1] * f * math.hypot(p2.x - p1.x, p2.y - p1.y)
        best = None
        for iq, q in enumerate(blobs[nk]):
            if (nk, iq) in used:
                continue
            d = math.hypot(q.x - px, q.y - py)
            if d <= gate and (best is None or d < best[0]):
                best = (d, iq, q)
        if best is None:
            return
        track[nk] = (best[1], best[2])


def _hand_distance(w: _Frames, k: int, b: Blob) -> float | None:
    """Torso lengths from the ball to the nearer wrist (None if unknown)."""
    torso = w.torso[k]
    ds = [math.hypot(b.x - p[0], b.y - p[1]) for p in w.wrists[k] if np.isfinite(p).all()]
    if not ds or not math.isfinite(torso) or torso <= 0:
        return None
    return min(ds) / torso


def _at_racket(w: _Frames, k: int, b: Blob) -> float | None:
    """The distance to the nearer wrist if the ball is within reach and above the knees."""
    if math.isfinite(w.knee_y[k]) and b.y > w.knee_y[k]:
        return None  # bounced on the ground
    d = _hand_distance(w, k, b)
    return d if d is not None and d <= REACH else None


def hit(frames: list[BallFrame], seq: PoseSequence, contact_s: float) -> bool:
    """Whether the ball is seen leaving the racket around contact_s."""
    w = _window(frames, seq, contact_s)
    blobs = _moving(w)
    lo, hi = CONTACT_S
    for track in _tracks(blobs, w.torso, w.t):
        (k0, a), (k1, b) = track[0], track[min(2, len(track) - 1)]
        # leaving the racket
        if lo <= w.t[k0] - contact_s <= hi:
            d0 = _at_racket(w, k0, a)
            kf, f = track[min(AWAY_FRAMES, len(track) - 1)]
            d1 = _hand_distance(w, kf, f)
            if d0 is not None and d1 is not None and d1 - d0 > AWAY:
                speed = math.hypot(b.x - a.x, b.y - a.y) / w.torso[k0] / (w.t[k1] - w.t[k0])
                if speed >= LEAVE_SPEED:
                    return True
        # coming to the racket and turned there
        (ke, e), (kp, p) = track[-1], track[-2]
        if not lo <= w.t[ke] - contact_s <= hi or _at_racket(w, ke, e) is None:
            continue
        torso = w.torso[ke]
        vx, vy = (e.x - p.x) / (w.t[ke] - w.t[kp]), (e.y - p.y) / (w.t[ke] - w.t[kp])
        for gap in (1, 2):  # the next frame or the one after
            kn = ke + gap
            if kn >= len(blobs):
                break
            dt = w.t[kn] - w.t[ke]
            px, py = e.x + vx * dt, e.y + vy * dt
            for q in blobs[kn]:
                off = math.hypot(q.x - px, q.y - py) / torso
                jump = math.hypot(q.x - e.x, q.y - e.y) / torso
                sizes = max(q.size, e.size) / min(q.size, e.size)
                speed = jump / dt
                if (
                    off >= TURN_OFF
                    and jump <= TURN_JUMP * dt * ANALYSIS_FPS
                    and sizes <= TURN_SIZES
                    and q.aspect <= TURN_ASPECT
                    and speed >= LEAVE_SPEED
                ):
                    return True
    return False


def frames_to_array(frames: list[BallFrame]) -> tuple[np.ndarray, np.ndarray]:
    """(times (n,), blobs (m, 5): frame number, x, y, size, aspect), for saving."""
    times = np.array([f.t for f in frames], dtype=np.float64)
    rows = [(k, b.x, b.y, b.size, b.aspect) for k, f in enumerate(frames) for b in f.blobs]
    return times, np.array(rows, dtype=np.float64).reshape(-1, 5)


def frames_from_array(times: np.ndarray, rows: np.ndarray) -> list[BallFrame]:
    per: list[list[Blob]] = [[] for _ in times]
    for k, x, y, size, aspect in rows:
        per[int(k)].append(Blob(float(x), float(y), float(size), float(aspect)))
    return [BallFrame(float(t), tuple(b)) for t, b in zip(times, per, strict=True)]


assert NUM_LANDMARKS == 33
