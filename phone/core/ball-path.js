// ball_path.py in JavaScript: the shots, from the swings and the ball net's
// path (ball frames from the trained ball net, core/ball-detector.js).
//
// The ball's path: the net's tracks (ball.js tracks of its likely balls),
// without balls lying or rolling, the set of tracks not overlapping in time
// that holds the most (the ball in play).
//
// The shots: the swings the motion found, each checked against the path:
// kept when the ball is at the swinger's hand then and leaves it (its time
// moved to when the ball left the hand fastest: confirmed), or, not
// confirmed, when the ball is at the hand but not seen leaving or the path is
// nowhere near (the ball not followed then); left out when the ball is seen
// then, never at the hand. Of two people's swings this close, the confirmed
// one is kept (both: the near one). A swing not confirmed counts only within
// RALLY_S of a confirmed hit (out of a rally the players walk, pick balls up,
// hold one), unless the net confirms almost none of the swings (it does not
// see this video's ball: the motion decides). In a rally, two hits in a row by one side mean
// the other side hit once in between: that hit is added, at the sharpest
// turn of the ball's path in the middle of the interval, when the ball was
// followed in between.

import { Poses, tracks } from './ball.js';

export const MIN_P = 0.3;
export const SLOW = 0.03;
const WIN_S = 0.14;
const MIN_PTS = 3;
const JOIN_S = 0.4;
const KINK = 0.25;
const KINK_RATIO = 0.6;
const APART_S = 0.15;
const MIDDLE = [0.25, 0.75];
const MIDDLE_PAD_S = 0.2;
const MIDDLE_MIN_PTS = 8;
const HAND_S = [-0.3, 0.6];
const SEEN_S = 0.4;
export const LOST_S = 1.0;
const REACH = 2.5;
const RETIME_S = [-0.3, 0.7];
const LEAVE_S = 0.35;
const LEAVE_GAP = 1.0;
const SPEED_S = 0.2;
const ONE_S = 0.35;
const CONFIRMED_SHARE = 0.1;
export const RALLY_S = 4.0;
const OVER_AND_BACK_S = 0.8;
const INFER_MIN_PTS = 5;
const BALL_X_S = 0.3;

const logistic = (z) => 1 / (1 + Math.exp(-z));
// (Not Math.hypot: to the last bit as Python's ball_path._norm.)
const norm = (dx, dy) => Math.sqrt(dx * dx + dy * dy);

// numpy's median
function median(values) {
  const s = [...values].sort((a, b) => a - b);
  const n = s.length;
  return n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2;
}

// numpy's searchsorted(sorted, v, side='left')
function left(sorted, v) {
  let lo = 0; let hi = sorted.length;
  while (lo < hi) {
    const m = (lo + hi) >> 1;
    if (sorted[m] < v) lo = m + 1; else hi = m;
  }
  return lo;
}

// numpy's searchsorted(sorted, v, side='right')
function right(sorted, v) {
  let lo = 0; let hi = sorted.length;
  while (lo < hi) {
    const m = (lo + hi) >> 1;
    if (sorted[m] <= v) lo = m + 1; else hi = m;
  }
  return lo;
}

// ball_path.chosen: the tracks of the ball in play ([[t, x, y, score, area]]), in time order.
export function chosen(frames, width, height) {
  const lo = Math.log(MIN_P / (1 - MIN_P));
  const seen = frames.map((f) => ({ t: f.t, blobs: f.blobs.filter((b) => b.score >= lo) }));
  const longSide = Math.max(width, height);
  const trs = [];
  for (const tr of tracks(seen, width, height)) {
    const steps = [];
    for (let i = 1; i < tr.length; i++) {
      if (tr[i][0] > tr[i - 1][0]) {
        steps.push(norm(tr[i][1] - tr[i - 1][1], tr[i][2] - tr[i - 1][2]) / (tr[i][0] - tr[i - 1][0]));
      }
    }
    if (steps.length && median(steps) >= SLOW * longSide) trs.push(tr);
  }
  trs.sort((a, b) => a[a.length - 1][0] - b[b.length - 1][0]);
  const ends = trs.map((tr) => tr[tr.length - 1][0]);
  const weight = trs.map((tr) => tr.reduce((s, q) => s + logistic(q[3]), 0));
  const best = new Array(trs.length + 1).fill(0);
  const take = [];
  const before = [];
  trs.forEach((tr, i) => {
    const j = left(ends, tr[0][0]); // the tracks 0..j-1 end before it starts
    before.push(j);
    const withIt = weight[i] + best[j];
    take.push(withIt > best[i]);
    best[i + 1] = Math.max(best[i], withIt);
  });
  const out = [];
  for (let i = trs.length - 1; i >= 0;) {
    if (take[i]) { out.push(trs[i]); i = before[i] - 1; } else i--;
  }
  return out.reverse();
}

// ball_path.path: the ball in play, [t, x, y, likelihood] in time order.
export function path(frames, width, height) {
  return chosen(frames, width, height).flatMap((tr) => tr.map((q) => [q[0], q[1], q[2], logistic(q[3])]));
}

function velocity(pts) {
  if (pts.length < 2) return null;
  const t = pts.map((p) => p[0]);
  const mt = t.reduce((a, u) => a + u, 0) / t.length;
  const v = t.reduce((a, u) => a + (u - mt) * (u - mt), 0);
  if (v <= 0) return null;
  const mx = pts.reduce((a, p) => a + p[1], 0) / pts.length;
  const my = pts.reduce((a, p) => a + p[2], 0) / pts.length;
  let vx = 0; let vy = 0;
  pts.forEach((p, i) => { vx += (t[i] - mt) * (p[1] - mx); vy += (t[i] - mt) * (p[2] - my); });
  return [vx / v, vy / v];
}

// ball_path.turns: where the path turns sharply, [t, the velocity's change] in time order.
export function turns(pts, width, height) {
  const longSide = Math.max(width, height);
  const out = [];
  const pieces = [];
  let start = 0;
  for (let i = 1; i <= pts.length; i++) {
    if (i === pts.length || pts[i][0] - pts[i - 1][0] > JOIN_S) {
      pieces.push(pts.slice(start, i));
      start = i;
    }
  }
  for (const piece of pieces) {
    if (piece.length < 2 * MIN_PTS) continue;
    const found = [];
    for (let i = 1; i < piece.length; i++) {
      const before = piece.slice(0, i).filter((p) => p[0] >= piece[i - 1][0] - WIN_S);
      const after = piece.slice(i).filter((p) => p[0] <= piece[i][0] + WIN_S);
      if (before.length < MIN_PTS || after.length < MIN_PTS) continue;
      const vb = velocity(before); const va = velocity(after);
      if (vb === null || va === null) continue;
      const dv = norm(va[0] - vb[0], va[1] - vb[1]);
      const fast = Math.max(norm(...vb), norm(...va));
      if (dv >= KINK * longSide && dv >= KINK_RATIO * fast) found.push([(piece[i - 1][0] + piece[i][0]) / 2, dv]);
    }
    const kept = [];
    for (const [t, dv] of [...found].sort((a, b) => b[1] - a[1])) {
      if (kept.every((k) => Math.abs(t - k[0]) >= APART_S)) kept.push([t, dv]);
    }
    out.push(...kept);
  }
  return out.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
}

// ball_path.other_side_time
export function otherSideTime(pts, a, b, width, height) {
  const lo = a + MIDDLE[0] * (b - a); const hi = a + MIDDLE[1] * (b - a);
  const inside = pts.filter((p) => lo - MIDDLE_PAD_S <= p[0] && p[0] <= hi + MIDDLE_PAD_S);
  if (inside.length >= MIDDLE_MIN_PTS) {
    const sharp = turns(inside, width, height).filter((tu) => lo <= tu[0] && tu[0] <= hi);
    if (sharp.length) return sharp.reduce((m, tu) => (tu[1] > m[1] ? tu : m))[0];
  }
  return (a + b) / 2;
}

const span = (times, lo, hi) => [left(times, lo), left(times, hi)];

// ball_path.evidence: 'hand' | 'away' | 'unseen' | 'lost'
export function evidence(times, pts, poses, k, t) {
  let [a, b] = span(times, t - SEEN_S, t + SEEN_S);
  if (b <= a) {
    [a, b] = span(times, t - LOST_S, t + LOST_S);
    return b <= a ? 'lost' : 'unseen';
  }
  [a, b] = span(times, t + HAND_S[0], t + HAND_S[1]);
  for (let i = a; i < b; i++) {
    const h = poses.hand(k, pts[i][0], pts[i][1], pts[i][2]);
    if (h !== null && h[0] <= REACH) return 'hand';
  }
  return 'away';
}

// ball_path.retime: when the ball left person k's hand fastest near their swing at t, or null.
export function retime(times, pts, poses, k, t) {
  const [a, b] = span(times, t + RETIME_S[0], t + RETIME_S[1]);
  let best = null;
  for (let i = a; i < b; i++) {
    const h = poses.hand(k, pts[i][0], pts[i][1], pts[i][2]);
    if (h === null || h[0] > REACH) continue;
    const here = poses.at(k, pts[i][0]);
    const torso = here ? here[1] : null;
    let leftHand = false; let fastest = 0;
    for (let j = i + 1; j < pts.length && pts[j][0] <= pts[i][0] + LEAVE_S; j++) {
      const hj = poses.hand(k, pts[j][0], pts[j][1], pts[j][2]);
      if (hj !== null && hj[0] >= REACH + LEAVE_GAP) leftHand = true;
      if (pts[j][0] <= pts[i][0] + SPEED_S && torso) {
        const dt = pts[j][0] - pts[j - 1][0];
        if (dt > 0) {
          const v = norm(pts[j][1] - pts[j - 1][1], pts[j][2] - pts[j - 1][2]) / dt / torso;
          fastest = Math.max(fastest, v);
        }
      }
    }
    if (leftHand && (best === null || fastest > best[1])) best = [pts[i][0], fastest];
  }
  return best ? best[0] : null;
}

// ball_path.ball_x: where the ball was across the picture at t (a hit), NaN when not seen then.
export function ballX(pts, times, t) {
  const [a, b] = span(times, t, t + BALL_X_S);
  if (b <= a) return NaN;
  const [t0, x0] = pts[a];
  if (b - a < 2 || pts[a + 1][0] <= t0) return x0;
  return x0 + ((pts[a + 1][1] - x0) / (pts[a + 1][0] - t0)) * (t - t0);
}

const byTime = (a, b) => a[0] - b[0] || a[1] - b[1] || Number(a[2]) - Number(b[2]);

// ball_path.shots: swings[k] the times person k swung. Returns { kept: [[t,
// person, the ball seen at their hand]] in time order, added: [[t, 'near' |
// 'far']] (the other side's hits), pts: the ball's path, tracks: its tracks }.
export function shots(swings, far, frames, people, width, height) {
  const trs = chosen(frames, width, height);
  const pts = trs.flatMap((tr) => tr.map((q) => [q[0], q[1], q[2], logistic(q[3])]));
  const times = pts.map((p) => p[0]);
  const poses = new Poses(people);
  const found = [];
  let confirmed = 0;
  swings.forEach((ts, k) => {
    for (const t of ts) {
      const ev = evidence(times, pts, poses, k, t);
      const leftAt = ev === 'hand' ? retime(times, pts, poses, k, t) : null;
      if (leftAt !== null) {
        confirmed++;
        found.push([leftAt, k, true]);
      } else if (ev === 'hand' || ev === 'lost') found.push([t, k, false]);
    }
  });
  found.sort(byTime);
  const kept = [];
  for (const h of found) {
    const i = kept.findIndex((g) => Math.abs(g[0] - h[0]) <= ONE_S && g[1] !== h[1]);
    if (i < 0) { kept.push(h); continue; }
    if ((!kept[i][2] && h[2]) || (kept[i][2] && h[2] && !far[h[1]] && far[kept[i][1]])) kept[i] = h;
  }
  kept.sort(byTime);
  const swung = swings.reduce((n, ts) => n + ts.length, 0);
  let shown = kept;
  if (swung && confirmed >= CONFIRMED_SHARE * swung) {
    const hits = kept.filter((h) => h[2]).map((h) => h[0]);
    shown = kept.filter((h) => h[2] || hits.some((c) => Math.abs(h[0] - c) <= RALLY_S));
  }
  const side = far.map((f) => (f ? 'far' : 'near'));
  const added = [];
  let rally = [];
  for (const h of [...shown, null]) {
    if (rally.length && (h === null || h[0] - rally[rally.length - 1][0] > RALLY_S)) {
      for (let i = 1; i < rally.length; i++) {
        const x = rally[i - 1]; const y = rally[i];
        const between = left(times, y[0]) - right(times, x[0]); // path points strictly between
        if (side[x[1]] === side[y[1]] && y[0] - x[0] >= OVER_AND_BACK_S && between >= INFER_MIN_PTS) {
          added.push([otherSideTime(pts, x[0], y[0], width, height), side[x[1]] === 'near' ? 'far' : 'near']);
        }
      }
      rally = [];
    }
    if (h !== null) rally.push(h);
  }
  added.sort((a, b) => a[0] - b[0] || (a[1] < b[1] ? -1 : a[1] > b[1] ? 1 : 0));
  return { kept: shown, added, pts, tracks: trs };
}

// The times to look for the ball in (with the net): around each swing (the
// motion's shots, swings[k] person k's), and all along a rally (swings at
// most RALLY_S apart), as [from, to] in time order, merged.
export function ballWindows(swings, pad = LOST_S + 0.1) {
  const ts = swings.flat().sort((a, b) => a - b);
  const spans = ts.map((t) => [t - pad, t + pad]);
  for (let i = 1; i < ts.length; i++) if (ts[i] - ts[i - 1] <= RALLY_S) spans.push([ts[i - 1], ts[i]]);
  spans.sort((a, b) => a[0] - b[0]);
  const out = [];
  for (const [a, b] of spans) {
    if (out.length && a <= out[out.length - 1][1]) out[out.length - 1][1] = Math.max(out[out.length - 1][1], b);
    else out.push([Math.max(0, a), b]);
  }
  return out;
}
