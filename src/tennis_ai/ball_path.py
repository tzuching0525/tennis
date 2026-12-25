"""The shots, from the swings and the ball net's path (with ball frames from the
trained ball net, see ball_net in the phone app; phone/core/ball-path.js is this
in JavaScript).

The ball's path: the net's tracks (ball.tracks of its likely balls), without
balls lying or rolling, the set of tracks not overlapping in time that holds
the most (the ball in play).

The shots: the swings the motion found, each checked against the path: kept
when the ball is at the swinger's hand then and leaves it (its time moved to
when the ball left the hand fastest: confirmed), or, not confirmed, when the
ball is at the hand but not seen leaving or the path is nowhere near (the
ball not followed then); left out when the ball is seen then, never at the
hand. Of two people's swings this close, the confirmed one is kept (both:
the near one, a far player only looks to be where the ball is). A swing not
confirmed counts only within RALLY_S of a confirmed hit (out of a rally the
players walk, pick balls up, hold one), unless the net confirms almost none
of the swings (it does not see this video's ball: the motion decides). In a
rally, two hits in a row by one side mean the other side hit once in between:
that hit is added, at the sharpest turn of the ball's path in the middle of
the interval (the far side's player is often too small to see swing), when the ball was
followed in between.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from . import ball

MIN_P = 0.3  # the net's likely balls: at least this likely
SLOW = 0.03  # picture long sides a second: tracks slower than this (median) are lying or rolling
# Where the ball's path turns sharply (a hit or a bounce): its velocity over
# WIN_S before and after (MIN_PTS points at least) changes by KINK long sides
# a second and KINK_RATIO of the faster one; turns APART_S apart at least,
# within pieces of the path with no gap over JOIN_S.
WIN_S = 0.14
MIN_PTS = 3
JOIN_S = 0.4
KINK = 0.25
KINK_RATIO = 0.6
APART_S = 0.15
MIDDLE = (0.25, 0.75)  # the share of an interval where the other side's hit is looked for
MIDDLE_PAD_S = 0.2
MIDDLE_MIN_PTS = 8
# A swing at t: the ball at the hand (REACH torso lengths from a wrist) from
# t + HAND_S[0] to t + HAND_S[1] (the motion's time is often early); the
# ball seen within SEEN_S: it was in the picture; nor within LOST_S: not
# followed then.
HAND_S = (-0.3, 0.6)
SEEN_S = 0.4
LOST_S = 1.0
REACH = 2.5
# The hit's time: from t + RETIME_S[0] to t + RETIME_S[1], where the ball
# leaves the hand (gets LEAVE_GAP further than REACH within LEAVE_S),
# fastest over SPEED_S after (a serve's toss leaves slowly).
RETIME_S = (-0.3, 0.7)
LEAVE_S = 0.35
LEAVE_GAP = 1.0
SPEED_S = 0.2
ONE_S = 0.35  # one hit at a time
CONFIRMED_SHARE = 0.1  # the net sees this video's ball: it confirms this share of the swings
RALLY_S = 4.0  # hits this close: one rally
OVER_AND_BACK_S = 0.8  # the ball goes over and comes back no sooner
INFER_MIN_PTS = 5  # ... only with this many points of the ball's path in between (it was followed)
BALL_X_S = 0.3  # the ball's place across the picture at a hit: from its path this long after

Point = tuple[float, float, float, float]  # t, x, y (frame pixels), likelihood


def _logistic(z: float) -> float:
    return 1 / (1 + math.exp(-z))


def _total(values) -> float:
    """Added up one after the other, as JavaScript does (not sum(), which
    compensates the rounding since Python 3.12)."""
    out = 0.0
    for v in values:
        out += v
    return out


def _norm(dx: float, dy: float) -> float:
    """The length of (dx, dy), to the last bit as JavaScript gets it (not
    math.hypot: ties between turns then go the same way in both)."""
    return math.sqrt(dx * dx + dy * dy)


def chosen(frames: Sequence[ball.BallFrame], width: int, height: int) -> list[list[tuple]]:
    """The tracks of the ball in play (ball.tracks' points), in time order."""
    lo = math.log(MIN_P / (1 - MIN_P))
    seen = [(f.t, [b for b in f.blobs if b.score >= lo]) for f in frames]
    long_side = max(width, height)
    trs = []
    for tr in ball.tracks(seen, width, height):
        steps = [
            _norm(b[1] - a[1], b[2] - a[2]) / (b[0] - a[0])
            for a, b in zip(tr, tr[1:], strict=False)
            if b[0] > a[0]
        ]
        if steps and float(np.median(steps)) >= SLOW * long_side:
            trs.append(tr)
    # The tracks not overlapping in time with the most likely points in all
    # (weighted interval scheduling).
    trs.sort(key=lambda tr: tr[-1][0])
    ends = [tr[-1][0] for tr in trs]
    weight = [_total(_logistic(q[3]) for q in tr) for tr in trs]
    best = [0.0] * (len(trs) + 1)
    take = [False] * len(trs)
    before = []
    for i, tr in enumerate(trs):
        # the tracks 0..j-1 end before it starts
        j = int(np.searchsorted(ends, tr[0][0], side="left"))
        before.append(j)
        with_it = weight[i] + best[j]
        take[i] = with_it > best[i]
        best[i + 1] = max(best[i], with_it)
    out, i = [], len(trs) - 1
    while i >= 0:
        if take[i]:
            out.append(trs[i])
            i = before[i] - 1
        else:
            i -= 1
    out.reverse()
    return out


def path(frames: Sequence[ball.BallFrame], width: int, height: int) -> list[Point]:
    """The ball in play: (t, x, y, likelihood) in time order."""
    return [(q[0], q[1], q[2], _logistic(q[3])) for tr in chosen(frames, width, height) for q in tr]


def _velocity(pts: Sequence[Point]) -> tuple[float, float] | None:
    """The least-squares velocity (pixels a second) of the points."""
    if len(pts) < 2:
        return None
    t = [p[0] for p in pts]
    mt = _total(t) / len(t)
    var = _total((u - mt) * (u - mt) for u in t)
    if var <= 0:
        return None
    mx = _total(p[1] for p in pts) / len(pts)
    my = _total(p[2] for p in pts) / len(pts)
    vx = _total((u - mt) * (p[1] - mx) for u, p in zip(t, pts, strict=True)) / var
    vy = _total((u - mt) * (p[2] - my) for u, p in zip(t, pts, strict=True)) / var
    return vx, vy


def turns(pts: Sequence[Point], width: int, height: int) -> list[tuple[float, float]]:
    """Where the path turns sharply: (t, the velocity's change), in time order."""
    long_side = max(width, height)
    out = []
    pieces, start = [], 0
    for i in range(1, len(pts) + 1):
        if i == len(pts) or pts[i][0] - pts[i - 1][0] > JOIN_S:
            pieces.append(pts[start:i])
            start = i
    for piece in pieces:
        if len(piece) < 2 * MIN_PTS:
            continue
        found = []
        for i in range(1, len(piece)):
            before = [p for p in piece[:i] if p[0] >= piece[i - 1][0] - WIN_S]
            after = [p for p in piece[i:] if p[0] <= piece[i][0] + WIN_S]
            if len(before) < MIN_PTS or len(after) < MIN_PTS:
                continue
            vb, va = _velocity(before), _velocity(after)
            if vb is None or va is None:
                continue
            dv = _norm(va[0] - vb[0], va[1] - vb[1])
            fast = max(_norm(*vb), _norm(*va))
            if dv >= KINK * long_side and dv >= KINK_RATIO * fast:
                found.append(((piece[i - 1][0] + piece[i][0]) / 2, dv))
        kept: list[tuple[float, float]] = []
        for t, dv in sorted(found, key=lambda c: -c[1]):
            if all(abs(t - k[0]) >= APART_S for k in kept):
                kept.append((t, dv))
        out += kept
    return sorted(out)


def other_side_time(pts: Sequence[Point], a: float, b: float, width: int, height: int) -> float:
    """When the other side hit, between two hits of one side at a and b: the
    sharpest turn of the path in the middle of the interval, else its middle."""
    lo, hi = a + MIDDLE[0] * (b - a), a + MIDDLE[1] * (b - a)
    inside = [p for p in pts if lo - MIDDLE_PAD_S <= p[0] <= hi + MIDDLE_PAD_S]
    if len(inside) >= MIDDLE_MIN_PTS:
        sharp = [tu for tu in turns(inside, width, height) if lo <= tu[0] <= hi]
        if sharp:
            return max(sharp, key=lambda tu: tu[1])[0]
    return (a + b) / 2


def _span(times: np.ndarray, lo: float, hi: float) -> tuple[int, int]:
    return int(np.searchsorted(times, lo, side="left")), int(
        np.searchsorted(times, hi, side="left")
    )


def evidence(times: np.ndarray, pts: Sequence[Point], poses: ball._Poses, k: int, t: float) -> str:
    """What the path says of person k's swing at t: 'hand' (the ball at their
    hand), 'away' (seen, never there), 'unseen' (not in the picture then),
    'lost' (nowhere near: not followed then)."""
    a, b = _span(times, t - SEEN_S, t + SEEN_S)
    if b <= a:
        a, b = _span(times, t - LOST_S, t + LOST_S)
        return "lost" if b <= a else "unseen"
    a, b = _span(times, t + HAND_S[0], t + HAND_S[1])
    for i in range(a, b):
        h = poses.hand(k, pts[i][0], pts[i][1], pts[i][2])
        if h is not None and h[0] <= REACH:
            return "hand"
    return "away"


def retime(
    times: np.ndarray, pts: Sequence[Point], poses: ball._Poses, k: int, t: float
) -> float | None:
    """When the ball left person k's hand fastest near their swing at t, or None."""
    a, b = _span(times, t + RETIME_S[0], t + RETIME_S[1])
    best = None
    for i in range(a, b):
        h = poses.hand(k, pts[i][0], pts[i][1], pts[i][2])
        if h is None or h[0] > REACH:
            continue
        here = poses.at(k, pts[i][0])
        torso = here[1] if here else None
        left, fastest = False, 0.0
        j = i + 1
        while j < len(pts) and pts[j][0] <= pts[i][0] + LEAVE_S:
            hj = poses.hand(k, pts[j][0], pts[j][1], pts[j][2])
            if hj is not None and hj[0] >= REACH + LEAVE_GAP:
                left = True
            if pts[j][0] <= pts[i][0] + SPEED_S and torso:
                dt = pts[j][0] - pts[j - 1][0]
                if dt > 0:
                    v = _norm(pts[j][1] - pts[j - 1][1], pts[j][2] - pts[j - 1][2]) / dt / torso
                    fastest = max(fastest, v)
            j += 1
        if left and (best is None or fastest > best[1]):
            best = (pts[i][0], fastest)
    return best[0] if best else None


def ball_x(pts: Sequence[Point], times: np.ndarray, t: float) -> float:
    """Where the ball was across the picture at t (a hit): its path just after,
    followed back; NaN when not seen then."""
    a, b = _span(times, t, t + BALL_X_S)
    return math.nan if b <= a else _x_back(pts[a:b], t)


def _x_back(after: Sequence[Point], t: float) -> float:
    t0, x0 = after[0][0], after[0][1]
    if len(after) < 2 or after[1][0] <= t0:
        return x0
    return x0 + (after[1][1] - x0) / (after[1][0] - t0) * (t - t0)


def shots(
    swings: list[list[float]],
    far: list[bool],
    frames: Sequence[ball.BallFrame],
    people: list,
    width: int,
    height: int,
) -> tuple[list[tuple[float, int, bool]], list[tuple[float, str]], list[Point]]:
    """swings[k]: the times person k swung (the motion's shots). Returns the
    shots kept ((t, person, confirmed: the ball seen leaving their hand) in time order), the
    other side's hits added ((t, 'near' | 'far')), and the ball's path."""
    pts = path(frames, width, height)
    times = np.array([p[0] for p in pts])
    poses = ball._Poses(people)
    found = []
    confirmed = 0
    for k, ts in enumerate(swings):
        for t in ts:
            ev = evidence(times, pts, poses, k, t)
            left_at = retime(times, pts, poses, k, t) if ev == "hand" else None
            if left_at is not None:
                confirmed += 1
                found.append((left_at, k, True))
            elif ev in ("hand", "lost"):
                found.append((t, k, False))
    found.sort()
    kept: list[tuple[float, int, bool]] = []
    for h in found:
        clash = [i for i, g in enumerate(kept) if abs(g[0] - h[0]) <= ONE_S and g[1] != h[1]]
        if not clash:
            kept.append(h)
            continue
        i = clash[0]
        if (not kept[i][2] and h[2]) or (kept[i][2] and h[2] and not far[h[1]] and far[kept[i][1]]):
            kept[i] = h
    kept.sort()
    swung = sum(len(ts) for ts in swings)
    if swung and confirmed >= CONFIRMED_SHARE * swung:
        hits = [h[0] for h in kept if h[2]]
        kept = [h for h in kept if h[2] or any(abs(h[0] - c) <= RALLY_S for c in hits)]
    side = ["far" if f else "near" for f in far]
    added = []
    rally: list[tuple[float, int, bool]] = []
    for h in [*kept, None]:
        if rally and (h is None or h[0] - rally[-1][0] > RALLY_S):
            for x, y in zip(rally, rally[1:], strict=False):
                between = int(np.sum((times > x[0]) & (times < y[0])))
                if (
                    side[x[1]] == side[y[1]]
                    and y[0] - x[0] >= OVER_AND_BACK_S
                    and between >= INFER_MIN_PTS
                ):
                    other = "far" if side[x[1]] == "near" else "near"
                    added.append((other_side_time(pts, x[0], y[0], width, height), other))
            rally = []
        if h is not None:
            rally.append(h)
    return kept, sorted(added), pts


def windows(swings: list[list[float]], pad: float = LOST_S + 0.1) -> list[list[float]]:
    """The times the phone app looks for the ball in with the net (after
    finding the swings): around each swing (swings[k]: person k's), and all
    along a rally (swings at most RALLY_S apart), [from, to] in time order."""
    ts = sorted(t for m in swings for t in m)
    spans = [[t - pad, t + pad] for t in ts]
    spans += [[a, b] for a, b in zip(ts, ts[1:], strict=False) if b - a <= RALLY_S]
    spans.sort(key=lambda s: s[0])
    out: list[list[float]] = []
    for a, b in spans:
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([max(0.0, a), b])
    return out
