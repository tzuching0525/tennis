"""Court dimensions and the image <-> court-plane mapping (homography).

Court coordinates, in metres:
* origin at the centre of the net
* x across the court, positive to the right as seen from the near baseline
* y along the court, negative on the near (camera) side, positive on the far side
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HALF_LENGTH = 11.885  # net to baseline
SINGLES_HALF_WIDTH = 4.115
DOUBLES_HALF_WIDTH = 5.485
SERVICE_LINE = 6.40  # net to service line
NET_HEIGHT_CENTER = 0.914

COURT_KEYPOINTS: dict[str, tuple[float, float]] = {
    "near_left_doubles": (-DOUBLES_HALF_WIDTH, -HALF_LENGTH),
    "near_right_doubles": (DOUBLES_HALF_WIDTH, -HALF_LENGTH),
    "far_left_doubles": (-DOUBLES_HALF_WIDTH, HALF_LENGTH),
    "far_right_doubles": (DOUBLES_HALF_WIDTH, HALF_LENGTH),
    "near_left_singles": (-SINGLES_HALF_WIDTH, -HALF_LENGTH),
    "near_right_singles": (SINGLES_HALF_WIDTH, -HALF_LENGTH),
    "far_left_singles": (-SINGLES_HALF_WIDTH, HALF_LENGTH),
    "far_right_singles": (SINGLES_HALF_WIDTH, HALF_LENGTH),
    "near_service_left": (-SINGLES_HALF_WIDTH, -SERVICE_LINE),
    "near_service_right": (SINGLES_HALF_WIDTH, -SERVICE_LINE),
    "near_service_t": (0.0, -SERVICE_LINE),
    "far_service_left": (-SINGLES_HALF_WIDTH, SERVICE_LINE),
    "far_service_right": (SINGLES_HALF_WIDTH, SERVICE_LINE),
    "far_service_t": (0.0, SERVICE_LINE),
    "near_center_mark": (0.0, -HALF_LENGTH),
    "far_center_mark": (0.0, HALF_LENGTH),
}


def _normalize(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Hartley normalisation: centre at origin, mean distance sqrt(2)."""
    mean = pts.mean(axis=0)
    dist = np.linalg.norm(pts - mean, axis=1).mean()
    s = np.sqrt(2) / dist if dist > 0 else 1.0
    t = np.array([[s, 0, -s * mean[0]], [0, s, -s * mean[1]], [0, 0, 1]])
    homog = np.column_stack([pts, np.ones(len(pts))]) @ t.T
    return homog, t


def _apply(h: np.ndarray, pts: np.ndarray) -> np.ndarray:
    pts = np.atleast_2d(np.asarray(pts, dtype=np.float64))
    homog = np.column_stack([pts, np.ones(len(pts))]) @ h.T
    return homog[:, :2] / homog[:, 2:3]


@dataclass
class Homography:
    """Maps image pixels to court metres (on the ground plane) and back."""

    matrix: np.ndarray  # 3x3, image -> court

    @classmethod
    def from_points(cls, image_pts: np.ndarray, court_pts: np.ndarray) -> Homography:
        """Direct linear transform from >= 4 point pairs (least squares if more)."""
        src = np.asarray(image_pts, dtype=np.float64)
        dst = np.asarray(court_pts, dtype=np.float64)
        if src.shape != dst.shape or src.shape[0] < 4 or src.shape[1] != 2:
            raise ValueError("Need at least 4 matching (x, y) point pairs")
        src_n, t_src = _normalize(src)
        dst_n, t_dst = _normalize(dst)
        rows = []
        for (x, y, _), (u, v, _) in zip(src_n, dst_n, strict=True):
            rows.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
            rows.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
        _, _, vt = np.linalg.svd(np.asarray(rows))
        h_n = vt[-1].reshape(3, 3)
        h = np.linalg.inv(t_dst) @ h_n @ t_src
        return cls(h / h[2, 2])

    @classmethod
    def from_named_points(cls, image_points: dict[str, tuple[float, float]]) -> Homography:
        """Build from {court keypoint name: (x_px, y_px)}; names from COURT_KEYPOINTS."""
        unknown = set(image_points) - set(COURT_KEYPOINTS)
        if unknown:
            raise ValueError(f"Unknown court keypoints: {sorted(unknown)}")
        names = list(image_points)
        return cls.from_points(
            np.array([image_points[n] for n in names]),
            np.array([COURT_KEYPOINTS[n] for n in names]),
        )

    @classmethod
    def from_calibration_file(cls, path: str | Path) -> Homography:
        """JSON: {"points": {"near_left_singles": [x_px, y_px], ...}} with >= 4 entries."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_named_points({k: tuple(v) for k, v in data["points"].items()})

    def image_to_court(self, pts: np.ndarray) -> np.ndarray:
        return _apply(self.matrix, pts)

    def court_to_image(self, pts: np.ndarray) -> np.ndarray:
        return _apply(np.linalg.inv(self.matrix), pts)


def is_in_court(xy: tuple[float, float], singles: bool = True, margin: float = 0.0) -> bool:
    """True if a bounce at xy is on or inside the lines (line counts as in)."""
    half_w = SINGLES_HALF_WIDTH if singles else DOUBLES_HALF_WIDTH
    return abs(xy[0]) <= half_w + margin and abs(xy[1]) <= HALF_LENGTH + margin


def is_in_service_box(xy: tuple[float, float], target_side: int, box: str | None = None) -> bool:
    """Bounce inside a service box on the half with sign(y) == target_side.

    box: "left" / "right" (as seen from the near baseline) or None for either box.
    """
    x, y = xy
    if y * target_side < 0 or abs(y) > SERVICE_LINE or abs(x) > SINGLES_HALF_WIDTH:
        return False
    if box == "left":
        return x <= 0
    if box == "right":
        return x >= 0
    return True


# --- Finding the court in a picture -------------------------------------------------
#
# The court's lines are found in a picture and the court's shape fitted to them,
# for a camera behind a baseline (the lines across the court are the flatter
# ones in the picture). phone/core/court.js is a port: keep the two in step
# (tests/test_phone.py runs both on the same pictures).
#
# 1. The court's region: the convex hull of the largest patch of the court's
#    colours (the two commonest colours of the lower part of the picture).
# 2. Its line pixels: thin and white (brighter than both sides in each colour
#    channel, by about as much).
# 3. Lines: the strongest in a Hough transform, each refitted to its pixels and
#    kept if it has a long enough run of them.
# 4. Two lines across the court and two along it, taken for each pair of the
#    court's lines across and along, give a homography; of those a camera could
#    give, the one whose court lines lie on the most line pixels (and the fewest
#    off them) wins.

WORK_PX = 960  # the picture's long side, at most
COLOURS_FROM = 0.4  # the court's colours: counted below this share of the height
COLOUR_SHARE = 0.08  # of the pixels there, at least
GRID = 160  # cells along the long side, for the court's region
MIN_RISE = 10  # a line pixel: each channel brighter than both sides by this
HOUGH_THETAS = 360
HOUGH_PEAKS = 40
MIN_VOTES = 0.05  # of the long side
NEAR_PX = 2.0  # pixels of a line, around it
RUN_GAP = 8  # pixels missing in a line's run, at most
MIN_RUN = 0.08  # of the long side
SAME_SIN = math.sin(2.5 * math.pi / 180)
SAME_PX = 5
MAX_LINES = 16
MAX_FAMILY = 10  # lines tried as the lines across, and as those along
FLAT_DEG = 30
PAIR_DEG = 20
STEEPER_DEG = 4
SAMPLE_PX = 3.0
# A line in front of the near baseline (metres beyond it, within the doubles
# sidelines and this much more): the court is further down the picture.
BEYOND_M = 1.0
MIN_AREA = 0.05  # of the picture: the court's, at least
# The camera the court implies: its focal length (share of the long side), how
# far from square its directions may be.
FOCAL = (0.25, 4.0)
MAX_COS = 0.25
MAX_RATIO = 1.25
# A court found: its score (supported minus unsupported pixels of its lines) at
# least this share of the long side, and at least MIN_ACROSS of its lines across
# and MIN_ALONG of those along seen (SEEN_SHARE of their pixels in the picture
# on lines, at least SEEN_PX of them).
MIN_SCORE = 0.5
MIN_ACROSS = 2
MIN_ALONG = 3
SEEN_SHARE = 0.6
SEEN_PX = 8

_L, _S, _D, _V = HALF_LENGTH, SINGLES_HALF_WIDTH, DOUBLES_HALF_WIDTH, SERVICE_LINE
# The lines across the court, from the top of the picture: far baseline, far
# service line, near service line, near baseline ([x from, x to, y]).
ACROSS = [(-_D, _D, _L), (-_S, _S, _V), (-_S, _S, -_V), (-_D, _D, -_L)]
# The lines along it, from the left: doubles and singles sidelines, the centre
# service line, singles and doubles sidelines ([x, y from, y to]).
ALONG = [(-_D, _L, -_L), (-_S, _L, -_L), (0.0, _V, -_V), (_S, _L, -_L), (_D, _L, -_L)]
LINES = [((x0, y), (x1, y)) for x0, x1, y in ACROSS] + [((x, y0), (x, y1)) for x, y0, y1 in ALONG]
_CORNERS = [(-_D, _L), (_D, _L), (_D, -_L), (-_D, -_L)]
# The top of the net (metres, z up): from a post (0.914 m outside the doubles
# sidelines, 1.07 m high) to the centre (0.914 m) and on to the other.
_POST = _D + 0.914
NET = [((-_POST, 0.0, 1.07), (0.0, 0.0, 0.914)), ((0.0, 0.0, 0.914), (_POST, 0.0, 1.07))]


def _floor_half(x: float) -> int:
    return math.floor(x + 0.5)


def _shrink(img: np.ndarray, most: int = WORK_PX) -> tuple[np.ndarray, float, float]:
    """The picture (RGB), its long side at most `most` (each pixel the rounded
    mean of the pixels it covers), and the scales it was shrunk by (x, y)."""
    height, width = img.shape[:2]
    k = min(1.0, most / max(width, height))
    if k >= 1:
        return img[..., :3].astype(np.uint8), 1.0, 1.0
    w = max(1, _floor_half(width * k))
    h = max(1, _floor_half(height * k))
    xs = np.array([math.floor(j * width / w) for j in range(w + 1)])
    ys = np.array([math.floor(i * height / h) for i in range(h + 1)])
    sums = np.add.reduceat(
        np.add.reduceat(img[..., :3].astype(np.int64), ys[:-1], axis=0), xs[:-1], axis=1
    )
    n = np.outer(np.diff(ys), np.diff(xs))[..., None]
    return ((2 * sums + n) // (2 * n)).astype(np.uint8), w / width, h / height


def _morph(g: np.ndarray, grow: bool) -> np.ndarray:
    """3 x 3 dilation (grow) or erosion of a boolean grid (outside it ignored)."""
    gh, gw = g.shape
    p = np.pad(g, 1, constant_values=not grow)
    out = np.zeros_like(g) if grow else np.ones_like(g)
    for di in range(3):
        for dj in range(3):
            part = p[di : di + gh, dj : dj + gw]
            out = (out | part) if grow else (out & part)
    return out


def _convex_hull(points: list[tuple[int, int]]) -> list[tuple[int, int]]:
    pts = sorted(points)
    if len(pts) < 3:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[tuple[int, int]] = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper: list[tuple[int, int]] = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def _court_region(img: np.ndarray) -> np.ndarray:
    """Where the court is: the convex hull of the largest patch of the court's
    colours (the two commonest colours of the lower part of the picture, not dark
    ones), on a coarse grid; as a mask of the picture."""
    h, w = img.shape[:2]
    q = (img >> 5).astype(np.int32)
    code = (q[..., 0] << 6) | (q[..., 1] << 3) | q[..., 2]
    start = math.floor(COLOURS_FROM * h)
    counts = np.bincount(code[start:].ravel(), minlength=512).astype(float)
    for b in range(512):
        if max(b >> 6, (b >> 3) & 7, b & 7) < 2:
            counts[b] = 0
    order = sorted(range(512), key=lambda b: (-counts[b], b))
    top = [b for b in order[:2] if counts[b] >= COLOUR_SHARE * ((h - start) * w)]
    near = np.zeros((h, w), bool)
    for b in top:
        cb = np.array([b >> 6, (b >> 3) & 7, b & 7])
        near |= np.abs(q - cb).max(axis=2) <= 1
    # The grid: cells mostly of the court's colours, closed.
    cell = max(4, _floor_half(max(w, h) / GRID))
    gw, gh = w // cell, h // cell
    k = near[: gh * cell, : gw * cell].reshape(gh, cell, gw, cell).sum(axis=(1, 3))
    g = _morph(_morph(2 * k > cell * cell, True), False)
    # Its largest patch (4-connected; the first one found of the largest).
    label = np.full((gh, gw), -1)
    best: list[tuple[int, int]] = []
    for si in range(gh):
        for sj in range(gw):
            if not g[si, sj] or label[si, sj] >= 0:
                continue
            patch = [(si, sj)]
            label[si, sj] = 1
            k2 = 0
            while k2 < len(patch):
                pi, pj = patch[k2]
                k2 += 1
                for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    qi, qj = pi + di, pj + dj
                    if 0 <= qi < gh and 0 <= qj < gw and g[qi, qj] and label[qi, qj] < 0:
                        label[qi, qj] = 1
                        patch.append((qi, qj))
            if len(patch) > len(best):
                best = patch
    if not best:
        return np.ones((h, w), bool)
    in_grid = np.zeros((gh, gw), bool)
    hull = _convex_hull([(pj, pi) for pi, pj in best])
    if len(hull) < 3:
        for pi, pj in best:
            in_grid[pi, pj] = True
    else:
        ci, cj = np.mgrid[0:gh, 0:gw]
        in_grid[:] = True
        for a, b in zip(hull, hull[1:] + hull[:1], strict=True):
            in_grid &= (b[0] - a[0]) * (ci - a[1]) - (b[1] - a[1]) * (cj - a[0]) >= 0
    in_grid = _morph(in_grid, True)
    rows = np.minimum(gh - 1, np.arange(h) // cell)
    cols = np.minimum(gw - 1, np.arange(w) // cell)
    return in_grid[rows][:, cols]


def line_pixels(img: np.ndarray, region: np.ndarray) -> np.ndarray:
    """The pixels of thin white lines on the court: each colour channel brighter
    than the pixels tau away on both sides (across or down), by about as much
    (white, not a coloured thing), the two sides alike; in the region."""
    h, w = img.shape[:2]
    tau = min(6, max(2, _floor_half(max(w, h) / 240)))
    f = img.astype(np.int32)

    def lum(x):
        return (2 * x[..., 0] + 5 * x[..., 1] + x[..., 2]) >> 3

    xs = np.arange(w)
    ys = np.arange(h)
    sides = (
        (f[:, np.maximum(0, xs - tau)], f[:, np.minimum(w - 1, xs + tau)]),
        (f[np.maximum(0, ys - tau)], f[np.minimum(h - 1, ys + tau)]),
    )
    out = np.zeros((h, w), bool)
    for a, b in sides:
        rise = f - np.maximum(a, b)
        lo, hi = rise.min(axis=2), rise.max(axis=2)
        la, lb = lum(a), lum(b)
        lr = lum(f) - np.maximum(la, lb)
        out |= (lo >= MIN_RISE) & (20 * lo >= 9 * hi) & (5 * np.abs(la - lb) < 3 * lr + 20)
    return out & region


def _hough(xs: np.ndarray, ys: np.ndarray, w: int, h: int) -> list[tuple[float, int, int]]:
    """The strongest lines of the mask, (theta, rho, votes) (x cos theta + y sin
    theta = rho), each with its neighbours put out."""
    diag = math.ceil(math.hypot(w, h))
    nr = 2 * diag + 1
    acc = np.zeros((HOUGH_THETAS, nr), np.int64)
    for k in range(HOUGH_THETAS):
        c, s = math.cos(k * math.pi / HOUGH_THETAS), math.sin(k * math.pi / HOUGH_THETAS)
        r = np.floor(xs * c + ys * s + 0.5).astype(np.int64) + diag
        acc[k] = np.bincount(r, minlength=nr)
    work = acc.copy()
    work[:, 1:] += acc[:, :-1]
    work[:, :-1] += acc[:, 1:]
    out = []
    for _ in range(HOUGH_PEAKS):
        at = int(np.argmax(work))
        k, r = divmod(at, nr)
        v = int(work[k, r])
        if v < MIN_VOTES * max(w, h):
            break
        out.append((k * math.pi / HOUGH_THETAS, r - diag, v))
        for kk in range(k - 4, k + 5):
            rr = r if 0 <= kk < HOUGH_THETAS else 2 * diag - r
            work[kk % HOUGH_THETAS, max(0, rr - 6) : min(nr - 1, rr + 6) + 1] = 0
    return out


def _refit(xs: np.ndarray, ys: np.ndarray, theta: float, rho: float):
    """The line through the mask pixels within NEAR_PX of (theta, rho) (least
    squares, across the line), and its longest run of pixels (gaps of at most
    RUN_GAP) as (length, from, to) along it; None if too few."""
    c, s = math.cos(theta), math.sin(theta)
    sel = np.abs(xs * c + ys * s - rho) <= NEAR_PX
    n = int(sel.sum())
    if n < 10:
        return None
    px, py = xs[sel], ys[sel]
    mx, my = float(px.sum()) / n, float(py.sum()) / n
    dx, dy = px - mx, py - my
    # (Added up in order, as the phone does.)
    sxx, sxy, syy = (float(np.cumsum(v)[-1]) for v in (dx * dx, dx * dy, dy * dy))
    phi = 0.5 * math.atan2(2 * sxy, sxx - syy)
    nx, ny = -math.sin(phi), math.cos(phi)
    if ny < 0 or (ny == 0 and nx < 0):
        nx, ny = -nx, -ny
    t2 = math.fmod(math.atan2(ny, nx), math.pi)
    c2, s2 = math.cos(t2), math.sin(t2)
    r2 = mx * c2 + my * s2
    along = np.unique(np.floor(-px * s2 + py * c2 + 0.5).astype(np.int64)).tolist()
    run, start = (0, 0, 0), along[0]
    for a, b in zip(along[:-1], along[1:], strict=True):
        if b - a > RUN_GAP:
            if a - start > run[0]:
                run = (a - start, start, a)
            start = b
    if along[-1] - start > run[0]:
        run = (along[-1] - start, start, along[-1])
    return t2, r2, run


def _lines(mask: np.ndarray) -> list[dict]:
    """The court's line candidates in the mask, longest first, each once:
    {theta, rho, run, mx, my} (mx, my: the middle of its run)."""
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    xs, ys = xs.astype(float), ys.astype(float)
    found = []
    for theta, rho, _ in _hough(xs, ys, w, h):
        f = _refit(xs, ys, theta, rho)
        if f is None:
            continue
        for _ in range(2):
            f = _refit(xs, ys, f[0], f[1]) or f
        t2, r2, (run, lo, hi) = f
        if run < MIN_RUN * max(w, h):
            continue
        mid = (lo + hi) / 2
        found.append(
            {
                "theta": t2,
                "rho": r2,
                "run": run,
                "mx": r2 * math.cos(t2) - mid * math.sin(t2),
                "my": r2 * math.sin(t2) + mid * math.cos(t2),
            }
        )
    found.sort(key=lambda ln: -ln["run"])
    kept: list[dict] = []
    for ln in found:
        if not any(
            abs(math.sin(ln["theta"] - m["theta"])) < SAME_SIN
            and abs(ln["mx"] * math.cos(m["theta"]) + ln["my"] * math.sin(m["theta"]) - m["rho"])
            < SAME_PX
            for m in kept
        ):
            kept.append(ln)
    return kept[:MAX_LINES]


def _cross(a: dict, b: dict):
    """Where two lines cross (x, y), or None if (nearly) parallel."""
    c1, s1 = math.cos(a["theta"]), math.sin(a["theta"])
    c2, s2 = math.cos(b["theta"]), math.sin(b["theta"])
    det = c1 * s2 - s1 * c2
    if abs(det) < 1e-3:
        return None
    return ((a["rho"] * s2 - s1 * b["rho"]) / det, (c1 * b["rho"] - a["rho"] * c2) / det)


def homography4(src, dst) -> list[float] | None:
    """The homography taking four points to four (h33 = 1; 9 numbers, row by
    row), or None (Gaussian elimination, as the phone does it)."""
    a = []
    for (x, y), (u, v) in zip(src, dst, strict=True):
        a.append([x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y, u])
        a.append([0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y, v])
    for c in range(8):
        p = c
        for r in range(c + 1, 8):
            if abs(a[r][c]) > abs(a[p][c]):
                p = r
        if abs(a[p][c]) < 1e-12:
            return None
        a[c], a[p] = a[p], a[c]
        for r in range(c + 1, 8):
            f = a[r][c] / a[c][c]
            for k in range(c, 9):
                a[r][k] -= f * a[c][k]
    x = [0.0] * 8
    for r in range(7, -1, -1):
        s = a[r][8]
        for k in range(r + 1, 8):
            s -= a[r][k] * x[k]
        x[r] = s / a[r][r]
    return [*x, 1.0]


def project(H, x: float, y: float) -> tuple[float, float]:
    """A point through a homography (9 numbers)."""
    d = H[6] * x + H[7] * y + H[8]
    return ((H[0] * x + H[1] * y + H[2]) / d, (H[3] * x + H[4] * y + H[5]) / d)


def invert(H) -> list[float]:
    a, b, c, d, e, f, g, h, i = H
    A, B, C = e * i - f * h, -(d * i - f * g), d * h - e * g
    det = a * A + b * B + c * C
    return [
        A / det,
        -(b * i - c * h) / det,
        (b * f - c * e) / det,
        B / det,
        (a * i - c * g) / det,
        -(a * f - c * d) / det,
        C / det,
        -(a * h - b * g) / det,
        (a * e - b * d) / det,
    ]


def camera(H, w: int, h: int) -> dict | None:
    """The camera a homography implies, if it is one (a camera with square
    pixels, its axis through the picture's centre): its focal length f (pixels;
    the least-squares fit), and how far from a camera's the court's two
    directions are: cos (of the angle between them, 0 for a camera) and ratio (of
    their lengths, 1 for a camera); None if no focal length fits."""
    cx, cy = w / 2, h / 2
    a1, b1, c1 = H[0] - cx * H[6], H[3] - cy * H[6], H[6]
    a2, b2, c2 = H[1] - cx * H[7], H[4] - cy * H[7], H[7]
    A0, A1 = c1 * c2, c1 * c1 - c2 * c2
    B0, B1 = a1 * a2 + b1 * b2, a1 * a1 + b1 * b1 - a2 * a2 - b2 * b2
    AA = A0 * A0 + A1 * A1
    if not AA > 0:
        return None
    u = -(A0 * B0 + A1 * B1) / AA
    if not u > 0:
        return None
    f = math.sqrt(u)
    v1, v2 = (a1 / f, b1 / f, c1), (a2 / f, b2 / f, c2)
    n1, n2 = _norm(v1), _norm(v2)
    return {
        "f": f,
        "cos": (v1[0] * v2[0] + v1[1] * v2[1] + v1[2] * v2[2]) / (n1 * n2),
        "ratio": n1 / n2,
    }


def _norm(v) -> float:
    return math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])


def lift(H, cam: dict, w: int, h: int):
    """Where points above the court (x, y, z metres; z up) are in the picture,
    through the camera the homography implies (cam: camera's): a function."""
    cx, cy, f = w / 2, h / 2, cam["f"]

    def col(k):
        return [(H[k] - cx * H[6 + k]) / f, (H[3 + k] - cy * H[6 + k]) / f, H[6 + k]]

    s = 2 / (_norm(col(0)) + _norm(col(1)))
    if col(2)[2] < 0:
        s = -s
    r1, r2, t = ([v * s for v in col(k)] for k in range(3))
    r3 = [
        r1[1] * r2[2] - r1[2] * r2[1],
        r1[2] * r2[0] - r1[0] * r2[2],
        r1[0] * r2[1] - r1[1] * r2[0],
    ]
    n3 = _norm(r3)
    r3 = [v / n3 for v in r3]
    # Up: above the court's centre is higher in the picture.
    if (t[1] + r3[1]) / (t[2] + r3[2]) > t[1] / t[2]:
        r3 = [-v for v in r3]

    def to_picture(x: float, y: float, z: float) -> tuple[float, float]:
        v0 = x * r1[0] + y * r2[0] + z * r3[0] + t[0]
        v1 = x * r1[1] + y * r2[1] + z * r3[1] + t[1]
        v2 = x * r1[2] + y * r2[2] + z * r3[2] + t[2]
        return (f * v0 / v2 + cx, f * v1 / v2 + cy)

    return to_picture


def _plausible(H, w: int, h: int) -> dict | None:
    """The camera (camera's) if it is above the court and upright: all of the
    court on the near side of its horizon, the far baseline higher and shorter
    than the near one, the court a sensible size, and a camera could see it so;
    else None."""
    den = [H[6] * x + H[7] * y + H[8] for x, y in _CORNERS]
    if not (all(d > 0 for d in den) or all(d < 0 for d in den)):
        return None
    c = [project(H, x, y) for x, y in _CORNERS]
    most = 20 * max(w, h)
    if not all(
        math.isfinite(x) and math.isfinite(y) and abs(x) <= most and abs(y) <= most for x, y in c
    ):
        return None
    if (c[0][1] + c[1][1]) / 2 >= (c[2][1] + c[3][1]) / 2:
        return None
    far_w, near_w = c[1][0] - c[0][0], c[2][0] - c[3][0]
    if far_w <= 0 or near_w <= 0 or far_w > near_w * 1.02:
        return None
    area = 0.0
    for k in range(4):
        area += c[k][0] * c[(k + 1) % 4][1] - c[(k + 1) % 4][0] * c[k][1]
    area = abs(area) / 2
    if not (MIN_AREA * w * h < area < 40 * w * h):
        return None
    cam = camera(H, w, h)
    ok = (
        cam is not None
        and FOCAL[0] * max(w, h) <= cam["f"] <= FOCAL[1] * max(w, h)
        and abs(cam["cos"]) <= MAX_COS
        and 1 / MAX_RATIO <= cam["ratio"] <= MAX_RATIO
    )
    return cam if ok else None


def _score(H, cam: dict, grown: np.ndarray) -> tuple[float, list[tuple[int, int]]]:
    """The court's lines' pixels on the mask (grown by a pixel) minus those off
    it, and per line (on, in the picture): the nine on the ground, then the
    net's top (each half; through the camera cam)."""
    h, w = grown.shape
    total = 0.0
    per = []

    def add(p, q):
        nonlocal total
        length = math.hypot(q[0] - p[0], q[1] - p[1])
        n = math.floor(min(2000, max(2, length / SAMPLE_PX)))
        u = np.arange(n) * (1 / (n - 1))
        u[-1] = 1.0
        x = (1 - u) * p[0] + u * q[0]
        y = (1 - u) * p[1] + u * q[1]
        sel = (x >= 0) & (x < w - 0.5) & (y >= 0) & (y < h - 0.5)
        seen = int(sel.sum())
        if seen < 2:
            per.append((0, 0))
            return
        on = int(
            grown[np.floor(y[sel] + 0.5).astype(int), np.floor(x[sel] + 0.5).astype(int)].sum()
        )
        total += (length / (n - 1)) * (on - (seen - on))
        per.append((on, seen))

    for (x0, y0), (x1, y1) in LINES:
        add(project(H, x0, y0), project(H, x1, y1))
    up = lift(H, cam, w, h)
    for a, b in NET:
        add(up(*a), up(*b))
    return total, per


def _beyond(H, lines: list[dict]) -> float:
    """The pixels of the lines seen in front of the court's near baseline (its
    lines there are not the court's lines it took them for)."""
    G = invert(H)
    total = 0
    for ln in lines:
        x, y = project(G, ln["mx"], ln["my"])
        if y < -_L - BEYOND_M and abs(x) < _D + BEYOND_M:
            total += ln["run"]
    return total


def _tilt(ln: dict) -> float:
    return abs(ln["theta"] * 180 / math.pi - 90)


def find_court(img: np.ndarray) -> dict:
    """The court in a picture (RGB): {found (whether it is one, see MIN_SCORE),
    H (court metres to picture pixels, 9 numbers, or None if no court shape
    fits), score (share of the picture's long side), per (each line's [pixels
    on, in the picture], the nine on the ground then the net's two halves),
    lines, size ([w, h] worked on)}."""
    small, sx, sy = _shrink(img)
    h, w = small.shape[:2]
    mask = line_pixels(small, _court_region(small))
    grown = _morph(mask, True)
    lines = _lines(mask)

    def y_mid(ln):
        return (ln["rho"] - (w / 2) * math.cos(ln["theta"])) / max(1e-6, math.sin(ln["theta"]))

    def x_mid(ln):
        c = math.cos(ln["theta"])
        return (ln["rho"] - (h / 2) * math.sin(ln["theta"])) / c if abs(c) > 1e-6 else 1e9

    flat = sorted([ln for ln in lines if _tilt(ln) < FLAT_DEG][:MAX_FAMILY], key=y_mid)
    best_total, best_H, best_per = -math.inf, None, None
    tried = 0
    for i1 in range(len(flat)):
        for i2 in range(i1 + 1, len(flat)):
            A1, A2 = flat[i1], flat[i2]
            if abs((A1["theta"] - A2["theta"]) * 180 / math.pi) > PAIR_DEG:
                continue
            least = max(_tilt(A1), _tilt(A2)) + STEEPER_DEG
            steep = sorted([ln for ln in lines if _tilt(ln) > least][:MAX_FAMILY], key=x_mid)
            for j1 in range(len(steep)):
                for j2 in range(j1 + 1, len(steep)):
                    B1, B2 = steep[j1], steep[j2]
                    pts = [_cross(A1, B1), _cross(A1, B2), _cross(A2, B2), _cross(A2, B1)]
                    if any(
                        p is None or abs(p[0] - w / 2) > 4 * w or abs(p[1] - h / 2) > 4 * h
                        for p in pts
                    ):
                        continue
                    for a1 in range(4):
                        for a2 in range(a1 + 1, 4):
                            ya, yb = ACROSS[a1][2], ACROSS[a2][2]
                            for b1 in range(5):
                                for b2 in range(b1 + 1, 5):
                                    xa, xb = ALONG[b1][0], ALONG[b2][0]
                                    H = homography4([(xa, ya), (xb, ya), (xb, yb), (xa, yb)], pts)
                                    tried += 1
                                    cam = _plausible(H, w, h) if H is not None else None
                                    if cam is None:
                                        continue
                                    s, per = _score(H, cam, grown)
                                    total = s - _beyond(H, lines)
                                    if total > best_total:
                                        best_total, best_H, best_per = total, H, per
    score = best_total / max(w, h) if best_H else 0.0
    H = None
    if best_H:
        H = [v / sx for v in best_H[:3]] + [v / sy for v in best_H[3:6]] + best_H[6:]

    def seen(per):
        return sum(1 for on, n in per if n >= SEEN_PX and on >= SEEN_SHARE * n)

    found = (
        H is not None
        and score >= MIN_SCORE
        and seen(best_per[:4]) >= MIN_ACROSS
        and seen(best_per[4:9]) >= MIN_ALONG
    )
    return {
        "found": found,
        "H": H,
        "score": score,
        "per": best_per,
        "tried": tried,
        "size": [w, h],
        "lines": [[ln["theta"], ln["rho"], ln["run"]] for ln in lines],
    }
