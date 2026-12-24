// Where the ball is, and who hit it: a port of src/tennis_ai/ball.py (see
// there for how it works). Keep the two in step: tests/test_phone.py runs both
// on the same pictures, ball frames and poses.
//
// A picture is { data: RGBA bytes, width, height }, as getImageData gives.
// Ball frames are [{ t, blobs: [{ x, y, area, score }] }] (frame pixels).
// People are pose sequences as analysis.js makes them ({ fps, n, width,
// height, joints: { name: { x, y } } }).

import { NET } from './ball-net.js';
import { DOUBLES_HALF_WIDTH, HALF_LENGTH, invert, project } from './court.js';

export const ANALYSIS_FPS = 30;

// Candidates (in the picture scaled so its long side is at most WORK_PX).
export const WORK_PX = 1280;
const GAP = 3;
const SHIFT_PX = 8;
const RISE = 22;
const MAX_AREA = 1 / 1500;
const MAX_CANDIDATES = 300;
const COURT_EVERY = 30;
const COURT_FROM = 0.4;
export const MIN_SCORE = -5.0;

// Tracks (frame pixels; speeds per 1/30 s).
const MAX_STEP = 0.06;
const MIN_STEP_PX = 0.75;
export const SEED_SCORE = -2.0;
const MAX_GAP_S = 0.1;
const MIN_TRACK = 5;
const SEED_TOL = [1.5, 0.15];
const GATE = [2.0, 0.35];

// Hits (torso lengths).
const REACH = 2.5;
const AWAY = 0.8;
const LOOK = 8;
const BACK_S = 0.25;
const MIN_TRAVEL = 0.8;
const MIN_TRAVEL_PX = 10.0;
const SMOOTH = [1.2, 0.15];
const EDGE = 0.03;
const SAME_PERSON_S = 0.3;
// Nobody hits twice this soon: a hit of one person this soon after another, its
// ball starting where that one's was last seen (CAUGHT_S, CAUGHT_REACH), is the
// same ball's path seen in two pieces.
const AGAIN_S = 0.6;
export const ONE_AT_A_TIME_S = 0.35;
const TOSS_S = 1.6;
const TOSS_SLANT = 0.35;
// A ball seen last this soon before the same person's next hit, this many torso
// lengths from where that one starts, came back to them (a toss, seen going
// sideways when the camera turns).
const CAUGHT_S = 0.4;
const CAUGHT_REACH = 2.0;
const POSE_WITHIN_S = 0.2;
export const AWAY_SPEED = 2.0;
const SENT_SCORE = -1.0;
const SENT_FROM_S = [-0.3, 0.5];
const BACK_SCORE = -3.0;
const BACK_POINTS = 8;
const BACK_TRAVEL = 1.0;
const COME_BACK_S = 0.3;
const RALLY_S = 4.0;
// The ball goes over the net and comes back no sooner (both at the net).
export const OVER_AND_BACK_S = 0.8;

const LIMB_RADIUS = 0.2;
const HEAD_RADIUS = 0.45;

// The landmarks the poses have (pose.LANDMARKS); the rest are not known.
const LANDMARK_INDEX = {
  nose: 0, left_shoulder: 11, right_shoulder: 12, left_elbow: 13, right_elbow: 14,
  left_wrist: 15, right_wrist: 16, left_hip: 23, right_hip: 24, left_knee: 25,
  right_knee: 26, left_ankle: 27, right_ankle: 28,
};
const LEFT_WRIST = 15;
const RIGHT_WRIST = 16;
const LIMBS = [
  [11, 13], [13, 15], [12, 14], [14, 16],
  [23, 25], [25, 27], [24, 26], [26, 28],
  [11, 12], [23, 24], [11, 23], [12, 24],
  [27, 31], [28, 32], [27, 29], [28, 30],
  [15, 19], [16, 20], [15, 17], [16, 18],
];

// Python's round(): halves to even.
function pyRound(x) {
  if (Math.abs(x % 1) === 0.5) return 2 * Math.round(x / 2);
  return Math.round(x);
}

const clip = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);

// --- The net -----------------------------------------------------------------

function layer(name) {
  const { shape, w, b } = NET[name];
  return { shape, w: Float64Array.from(w), b: Float64Array.from(b) };
}
const LAYERS = ['conv1', 'conv2', 'conv3', 'fc1', 'fc2'].map(layer);

// 3 x 3 convolution, no padding, then ReLU: x (c, h, w) -> (o, h - 2, w - 2).
function conv(x, c, h, w, { shape, w: k, b }) {
  const o = shape[0];
  const oh = h - 2; const ow = w - 2;
  const out = new Float64Array(o * oh * ow);
  for (let m = 0; m < o; m++) {
    for (let y = 0; y < oh; y++) {
      for (let xx = 0; xx < ow; xx++) {
        let s = b[m];
        for (let ch = 0; ch < c; ch++) {
          const kb = (m * c + ch) * 9;
          const xb = ch * h * w + y * w + xx;
          s += k[kb] * x[xb] + k[kb + 1] * x[xb + 1] + k[kb + 2] * x[xb + 2]
            + k[kb + 3] * x[xb + w] + k[kb + 4] * x[xb + w + 1] + k[kb + 5] * x[xb + w + 2]
            + k[kb + 6] * x[xb + 2 * w] + k[kb + 7] * x[xb + 2 * w + 1] + k[kb + 8] * x[xb + 2 * w + 2];
        }
        out[m * oh * ow + y * ow + xx] = s > 0 ? s : 0;
      }
    }
  }
  return out;
}

// ball.scores: the net's log odds that a patch (9 x P x P: current, previous
// and next frame RGB, minus the court colour, / 64) is centred on the ball.
export function score(patch) {
  const [c1, c2, c3, f1, f2] = LAYERS;
  const size = NET.patch;
  let x = conv(patch, 9, size, size, c1);
  let s = size - 2;
  x = conv(x, c1.shape[0], s, s, c2);
  s -= 2;
  const c = c2.shape[0];
  const half = Math.floor(s / 2);
  const pooled = new Float64Array(c * half * half);
  for (let ch = 0; ch < c; ch++) {
    for (let y = 0; y < half; y++) {
      for (let xx = 0; xx < half; xx++) {
        const i = ch * s * s + 2 * y * s + 2 * xx;
        pooled[ch * half * half + y * half + xx] = Math.max(x[i], x[i + 1], x[i + s], x[i + s + 1]);
      }
    }
  }
  x = conv(pooled, c, half, half, c3);
  const hidden = new Float64Array(f1.shape[0]);
  for (let m = 0; m < f1.shape[0]; m++) {
    let v = f1.b[m];
    for (let k = 0; k < f1.shape[1]; k++) v += f1.w[m * f1.shape[1] + k] * x[k];
    hidden[m] = v > 0 ? v : 0;
  }
  let out = f2.b[0];
  for (let k = 0; k < f2.shape[1]; k++) out += f2.w[k] * hidden[k];
  return out;
}

// --- Candidates in a frame ----------------------------------------------------

// ball.court_colour: RGB median of the lower part of a (scaled) frame, every
// other pixel.
export function courtColour(img) {
  const { data, width: w, height: h } = img;
  const hist = [new Uint32Array(256), new Uint32Array(256), new Uint32Array(256)];
  let n = 0;
  for (let y = Math.floor(COURT_FROM * h); y < h; y += 2) {
    for (let x = 0; x < w; x += 2) {
      const i = 4 * (y * w + x);
      hist[0][data[i]]++; hist[1][data[i + 1]]++; hist[2][data[i + 2]]++;
      n++;
    }
  }
  const k = Math.floor((n - 1) / 2);
  return hist.map((counts) => {
    let seen = 0;
    for (let v = 0; v < 256; v++) {
      seen += counts[v];
      if (seen > k) return v;
    }
    return 0;
  });
}

function lowerMedian(values) {
  const v = [...values].sort((a, b) => a - b);
  return v[Math.floor((v.length - 1) / 2)];
}

// ball.best_shift: s that makes a[i] most like b[i + s].
export function bestShift(a, b, most = SHIFT_PX) {
  const n = a.length;
  let best = null;
  for (let s = -most; s <= most; s++) {
    const lo = Math.max(0, -s); const hi = Math.min(n, n - s);
    let e = 0;
    for (let i = lo; i < hi; i++) e += Math.abs(a[i] - b[i + s]);
    e /= hi - lo;
    if (best === null || e < best[0] - 1e-12) best = [e, s];
  }
  return best[1];
}

// A frame made ready for comparing: the brightest of the 3 x 3 around each
// pixel (per channel), and its grey's column and row means.
export function prepare(img) {
  const { data, width: w, height: h } = img;
  const max3 = (a, b, c) => (a > b ? (a > c ? a : c) : (b > c ? b : c));
  const rows = new Uint8Array(4 * w * h);
  const cols = new Float64Array(w);
  const rowMeans = new Float64Array(h);
  for (let y = 0; y < h; y++) {
    const base = 4 * y * w;
    let sum = 0;
    for (let x = 0; x < w; x++) {
      const i = base + 4 * x;
      const l = x > 0 ? i - 4 : i; const r = x < w - 1 ? i + 4 : i;
      rows[i] = max3(data[l], data[i], data[r]);
      rows[i + 1] = max3(data[l + 1], data[i + 1], data[r + 1]);
      rows[i + 2] = max3(data[l + 2], data[i + 2], data[r + 2]);
      const g = (data[i] + 2 * data[i + 1] + data[i + 2]) >> 2;
      sum += g;
      cols[x] += g;
    }
    rowMeans[y] = sum / w;
  }
  for (let x = 0; x < w; x++) cols[x] /= h;
  const dil = new Uint8Array(4 * w * h);
  for (let y = 0; y < h; y++) {
    const base = 4 * y * w;
    const up = y > 0 ? base - 4 * w : base; const down = y < h - 1 ? base + 4 * w : base;
    for (let k = 0; k < 4 * w; k += 4) {
      dil[base + k] = max3(rows[up + k], rows[base + k], rows[down + k]);
      dil[base + k + 1] = max3(rows[up + k + 1], rows[base + k + 1], rows[down + k + 1]);
      dil[base + k + 2] = max3(rows[up + k + 2], rows[base + k + 2], rows[down + k + 2]);
    }
  }
  return { img, dil, cols, rows: rowMeans };
}

// ball.components (flood fill) with the brightest rise of each: [pixels,
// sum x, sum y, peak].
function regions(mask, lum, w, h) {
  const seen = new Uint8Array(w * h);
  const out = [];
  const stack = [];
  for (let start = 0; start < w * h; start++) {
    if (!mask[start] || seen[start]) continue;
    seen[start] = 1;
    stack.push(start);
    let n = 0; let sx = 0; let sy = 0; let peak = -Infinity;
    while (stack.length) {
      const i = stack.pop();
      const x = i % w; const y = (i - x) / w;
      n++; sx += x; sy += y;
      if (lum[i] > peak) peak = lum[i];
      for (let dy = -1; dy <= 1; dy++) {
        const yy = y + dy;
        if (yy < 0 || yy >= h) continue;
        for (let dx = -1; dx <= 1; dx++) {
          const xx = x + dx;
          if (xx < 0 || xx >= w) continue;
          const j = yy * w + xx;
          if (mask[j] && !seen[j]) { seen[j] = 1; stack.push(j); }
        }
      }
    }
    out.push([n, sx, sy, peak]);
  }
  return out;
}

// ball.candidates on prepared frames: [{ x, y, n, score }] in scaled pixels.
export function candidatesOf(cur, prev, next, court) {
  const { data: c, width: w, height: h } = cur.img;
  const shifts = [prev, next].map((o) => [bestShift(cur.cols, o.cols), bestShift(cur.rows, o.rows)]);
  const [[dx0, dy0], [dx1, dy1]] = shifts;
  const d0 = prev.dil; const d1 = next.dil;
  const lum = new Int32Array(w * h);
  const mask = new Uint8Array(w * h);
  const xs0 = new Int32Array(w); const xs1 = new Int32Array(w);
  for (let x = 0; x < w; x++) { xs0[x] = 4 * clip(x + dx0, 0, w - 1); xs1[x] = 4 * clip(x + dx1, 0, w - 1); }
  for (let y = 0; y < h; y++) {
    const r0 = 4 * clip(y + dy0, 0, h - 1) * w; const r1 = 4 * clip(y + dy1, 0, h - 1) * w;
    for (let x = 0; x < w; x++) {
      const i = 4 * (y * w + x);
      const a = r0 + xs0[x]; const b = r1 + xs1[x];
      const R = c[i] - (d0[a] > d1[b] ? d0[a] : d1[b]);
      const G = c[i + 1] - (d0[a + 1] > d1[b + 1] ? d0[a + 1] : d1[b + 1]);
      const B = c[i + 2] - (d0[a + 2] > d1[b + 2] ? d0[a + 2] : d1[b + 2]);
      const l = (R + 2 * G + B) >> 2; // floor, also below zero
      lum[y * w + x] = l;
      if (l >= RISE) mask[y * w + x] = 1;
    }
  }
  const found = [];
  for (const [n, sx, sy, peak] of regions(mask, lum, w, h)) {
    if (n > MAX_AREA * w * h) continue;
    found.push({ peak, y: sy / n, x: sx / n, n });
  }
  found.sort((p, q) => q.peak - p.peak || p.y - q.y || p.x - q.x || p.n - q.n);
  const kept = found.slice(0, MAX_CANDIDATES);
  const size = NET.patch; const r = Math.floor(size / 2); const scale = NET.scale;
  const frames = [[cur.img.data, 0, 0], [prev.img.data, dx0, dy0], [next.img.data, dx1, dy1]];
  const patch = new Float64Array(9 * size * size);
  return kept.map(({ x, y, n }) => {
    const cx = Math.floor(x + 0.5); const cy = Math.floor(y + 0.5);
    frames.forEach(([src, dx, dy], k) => {
      for (let i = 0; i < size; i++) {
        const yy = clip(clip(cy - r + i, 0, h - 1) + dy, 0, h - 1);
        for (let j = 0; j < size; j++) {
          const xx = clip(clip(cx - r + j, 0, w - 1) + dx, 0, w - 1);
          const p = 4 * (yy * w + xx);
          for (let ch = 0; ch < 3; ch++) {
            patch[(3 * k + ch) * size * size + i * size + j] = (src[p + ch] - court[ch]) / scale;
          }
        }
      }
    });
    return { x, y, n, score: score(patch) };
  });
}

// ball.candidates: of a (scaled) frame given the frames GAP before and after it.
export function candidates(cur, prev, next, court) {
  return candidatesOf(prepare(cur), prepare(prev), prepare(next), court);
}

// ball.BallFinder: ball candidates in about ANALYSIS_FPS frames a second of
// the whole picture, given one video frame at a time, scaled to size
// ([width, height]: the video's, long side at most WORK_PX).
export class BallFinder {
  constructor(width, height) {
    this.width = width; this.height = height;
    this.scale = Math.min(1, WORK_PX / Math.max(width, height));
    this.size = this.scale < 1 ? [pyRound(width * this.scale), pyRound(height * this.scale)] : [width, height];
    this.frames = [];
    this.held = [];
    this.courts = [];
    this.count = 0;
    this.lastT = -Infinity;
  }

  // The court's colour (RGB): the median of the samples so far.
  get court() {
    return [0, 1, 2].map((c) => lowerMedian(this.courts.map((s) => s[c])));
  }

  // A frame at t seconds (img: the frame scaled to this.size), or nothing
  // when it is too close to the last one.
  wants(t) {
    return t - this.lastT >= 0.9 / ANALYSIS_FPS;
  }

  add(t, img) {
    if (!this.wants(t)) return;
    this.lastT = t;
    if (this.count % COURT_EVERY === 0) this.courts.push(courtColour(img));
    this.count++;
    this.held = [...this.held.slice(-2 * GAP), { t, ...prepare(img) }];
    if (this.held.length === 2 * GAP + 1) this.look(GAP);
    else if (this.held.length <= GAP) this.frames.push({ t, blobs: [] });
  }

  // The frames so far; those in the last GAP frames have nothing after them.
  finish() {
    const done = new Set(this.frames.map((f) => f.t));
    for (const { t } of this.held.slice(-GAP)) if (!done.has(t)) this.frames.push({ t, blobs: [] });
    this.held = [];
    return this.frames;
  }

  look(k) {
    const cur = this.held[k];
    const s = this.scale;
    const found = candidatesOf(cur, this.held[k - GAP], this.held[k + GAP], this.court);
    const blobs = found.filter((f) => f.score >= MIN_SCORE)
      .map(({ x, y, n, score: v }) => ({ x: x / s, y: y / s, area: n / (s * s), score: v }));
    this.frames.push({ t: cur.t, blobs });
  }
}

// --- The people -----------------------------------------------------------------

// A frame's 33 landmarks (x/y interleaved; those not known NaN).
function keypoints(seq, f) {
  const kp = new Float64Array(66).fill(NaN);
  for (const [name, i] of Object.entries(LANDMARK_INDEX)) {
    const j = seq.joints[name];
    if (!j) continue;
    kp[2 * i] = j.x[f] ?? NaN;
    kp[2 * i + 1] = j.y[f] ?? NaN;
  }
  return kp;
}

const finitePoint = (kp, i) => Number.isFinite(kp[2 * i]) && Number.isFinite(kp[2 * i + 1]);

function torsoOf(kp) {
  const sx = (kp[22] + kp[24]) / 2; const sy = (kp[23] + kp[25]) / 2;
  const hx = (kp[46] + kp[48]) / 2; const hy = (kp[47] + kp[49]) / 2;
  return Math.hypot(sx - hx, sy - hy);
}

// ball._Poses: everyone's pose at a time, the nearest frame within
// POSE_WITHIN_S with a torso and a wrist (null if there is none).
export class Poses {
  constructor(people) {
    this.people = people;
    this.cache = new Map();
  }

  at(p, t) {
    const seq = this.people[p];
    const f0 = pyRound(t * seq.fps);
    const key = `${p},${f0}`;
    if (!this.cache.has(key)) this.cache.set(key, Poses.find(seq, f0));
    return this.cache.get(key);
  }

  static find(seq, f0) {
    const most = Math.trunc(POSE_WITHIN_S * seq.fps);
    for (let d = 0; d <= most; d++) {
      for (const f of d ? [f0 - d, f0 + d] : [f0]) {
        if (f < 0 || f >= seq.n) continue;
        const kp = keypoints(seq, f);
        const torso = torsoOf(kp);
        if (Number.isFinite(torso) && torso > 0 && (finitePoint(kp, LEFT_WRIST) || finitePoint(kp, RIGHT_WRIST))) {
          return [kp, torso];
        }
      }
    }
    return null;
  }

  // Torso lengths from (x, y) to person p's nearer wrist, and whether above the knees.
  hand(p, t, x, y) {
    const a = this.at(p, t);
    if (a === null) return null;
    const [kp, torso] = a;
    const ds = [LEFT_WRIST, RIGHT_WRIST].filter((w) => finitePoint(kp, w))
      .map((w) => Math.hypot(x - kp[2 * w], y - kp[2 * w + 1]));
    if (!ds.length) return null;
    const knees = [kp[51], kp[53]].filter(Number.isFinite);
    const knee = knees.length ? knees.reduce((u, v) => u + v, 0) / knees.length : Infinity;
    return [Math.min(...ds) / torso, y <= knee];
  }

  onBody(t, x, y) {
    for (let p = 0; p < this.people.length; p++) {
      const a = this.at(p, t);
      if (a !== null && onBody(x, y, a[0], a[1])) return true;
    }
    return false;
  }
}

function segmentDistance(px, py, ax, ay, bx, by) {
  const dx = bx - ax; const dy = by - ay;
  const n = dx * dx + dy * dy;
  const u = n === 0 ? 0 : Math.max(0, Math.min(1, ((px - ax) * dx + (py - ay) * dy) / n));
  return Math.hypot(px - (ax + u * dx), py - (ay + u * dy));
}

function onBody(x, y, kp, torso) {
  if (finitePoint(kp, 0) && Math.hypot(x - kp[0], y - kp[1]) <= HEAD_RADIUS * torso) return true;
  for (const [i, j] of LIMBS) {
    if (finitePoint(kp, i) && finitePoint(kp, j)
      && segmentDistance(x, y, kp[2 * i], kp[2 * i + 1], kp[2 * j], kp[2 * j + 1]) <= LIMB_RADIUS * torso) return true;
  }
  return false;
}

// --- Tracks -----------------------------------------------------------------------

class Grid {
  constructor(blobs, cell) {
    this.cell = cell;
    this.blobs = blobs;
    this.cells = new Map();
    blobs.forEach((b, k) => {
      const key = `${Math.floor(b.x / cell)},${Math.floor(b.y / cell)}`;
      if (!this.cells.has(key)) this.cells.set(key, []);
      this.cells.get(key).push(k);
    });
  }

  near(x, y, r) {
    const c = this.cell;
    const out = [];
    for (let gx = Math.floor((x - r) / c); gx <= Math.floor((x + r) / c); gx++) {
      for (let gy = Math.floor((y - r) / c); gy <= Math.floor((y + r) / c); gy++) {
        for (const k of this.cells.get(`${gx},${gy}`) || []) {
          const b = this.blobs[k];
          if ((b.x - x) * (b.x - x) + (b.y - y) * (b.y - y) <= r * r) out.push(k);
        }
      }
    }
    return out;
  }
}

// ball.tracks: the ball's paths ([[t, x, y, score, area]]) in frames [{ t, blobs }].
export function tracks(frames, width, height) {
  const step = MAX_STEP * Math.max(width, height);
  const times = frames.map((f) => f.t);
  const blobs = frames.map((f) => f.blobs);
  const grids = blobs.map((b) => new Grid(b, Math.max(8.0, step / 2)));
  const used = blobs.map(() => new Set());
  const out = [];
  for (let i = 1; i < blobs.length - 1; i++) {
    if (!blobs[i].length) continue;
    const d1 = times[i] - times[i - 1]; const d2 = times[i + 1] - times[i];
    if (d1 <= 0 || d2 <= 0 || d1 > MAX_GAP_S || d2 > MAX_GAP_S) continue;
    const order = blobs[i].map((_, k) => k).sort((p, q) => blobs[i][q].score - blobs[i][p].score);
    for (const k1 of order) {
      const b1 = blobs[i][k1];
      if (used[i].has(k1) || b1.score < SEED_SCORE) continue;
      let best = null;
      for (const k0 of grids[i - 1].near(b1.x, b1.y, step * d1 * ANALYSIS_FPS)) {
        if (used[i - 1].has(k0)) continue;
        const b0 = blobs[i - 1][k0];
        const vx = (b1.x - b0.x) / d1; const vy = (b1.y - b0.y) / d1;
        if (Math.hypot(vx, vy) / ANALYSIS_FPS < MIN_STEP_PX) continue;
        const px = b1.x + vx * d2; const py = b1.y + vy * d2;
        const tol = SEED_TOL[0] + SEED_TOL[1] * Math.hypot(px - b0.x, py - b0.y);
        for (const k2 of grids[i + 1].near(px, py, tol)) {
          if (used[i + 1].has(k2)) continue;
          const b2 = blobs[i + 1][k2];
          const err = Math.hypot(b2.x - px, b2.y - py) / 2 - 0.5 * (b0.score + b2.score);
          if (best === null || err < best[0]) best = [err, k0, k2];
        }
      }
      if (best === null) continue;
      const path = new Map([[i - 1, best[1]], [i, k1], [i + 1, best[2]]]);
      for (const direction of [1, -1]) extend(path, direction, times, blobs, grids, used);
      if (path.size >= MIN_TRACK) {
        for (const [j, k] of path) used[j].add(k);
        out.push([...path.keys()].sort((p, q) => p - q).map((j) => {
          const b = blobs[j][path.get(j)];
          return [times[j], b.x, b.y, b.score, b.area];
        }));
      }
    }
  }
  return out;
}

function extend(path, direction, times, blobs, grids, used) {
  const keys = [...path.keys()].sort((p, q) => p - q);
  let [last, prev] = direction === 1 ? [keys[keys.length - 1], keys[keys.length - 2]] : [keys[0], keys[1]];
  let j = last;
  while (j + direction >= 0 && j + direction < blobs.length
    && Math.abs(times[j + direction] - times[last]) <= MAX_GAP_S + 1e-9) {
    j += direction;
    const pl = blobs[last][path.get(last)]; const pp = blobs[prev][path.get(prev)];
    const vx = (pl.x - pp.x) / (times[last] - times[prev]);
    const vy = (pl.y - pp.y) / (times[last] - times[prev]);
    const dt = times[j] - times[last];
    const px = pl.x + vx * dt; const py = pl.y + vy * dt;
    const r = GATE[0] + GATE[1] * Math.hypot(vx, vy) * Math.abs(dt);
    let best = null;
    for (const q of grids[j].near(px, py, r)) {
      if (used[j].has(q)) continue;
      const b = blobs[j][q];
      const d = Math.hypot(b.x - px, b.y - py) - 0.5 * b.score;
      if (best === null || d < best[0]) best = [d, q];
    }
    if (best === null) continue;
    path.set(j, best[1]);
    prev = last; last = j;
  }
}

// a x = b for 3 x 3 a (partial pivoting).
function solve3(a, b) {
  const m = a.map((row, i) => [...row, b[i]]);
  for (let c = 0; c < 3; c++) {
    let p = c;
    for (let r = c + 1; r < 3; r++) if (Math.abs(m[r][c]) > Math.abs(m[p][c])) p = r;
    [m[c], m[p]] = [m[p], m[c]];
    for (let r = c + 1; r < 3; r++) {
      const f = m[r][c] / m[c][c];
      for (let k = c; k < 4; k++) m[r][k] -= f * m[c][k];
    }
  }
  const x = [0, 0, 0];
  for (let r = 2; r >= 0; r--) {
    let s = m[r][3];
    for (let k = r + 1; k < 3; k++) s -= m[r][k] * x[k];
    x[r] = s / m[r][r];
  }
  return x;
}

// ball._smooth: whether the points lie on a parabola in time (each of x and y).
function smooth(head) {
  const t = head.map((p) => p[0] - head[0][0]);
  const rows = t.map((v) => [1, v, v * v]);
  const ata = [0, 1, 2].map((i) => [0, 1, 2].map((j) => rows.reduce((s, r) => s + r[i] * r[j], 0)));
  let res = 0;
  for (const k of [1, 2]) {
    const v = head.map((p) => p[k]);
    const atb = [0, 1, 2].map((i) => rows.reduce((s, r, n) => s + r[i] * v[n], 0));
    const c = solve3(ata, atb);
    rows.forEach((r, n) => { const e = v[n] - (r[0] * c[0] + r[1] * c[1] + r[2] * c[2]); res += e * e; });
  }
  let step = 0;
  for (let n = 1; n < head.length; n++) step += Math.hypot(head[n][1] - head[n - 1][1], head[n][2] - head[n - 1][2]);
  step /= head.length - 1;
  return Math.sqrt(res / head.length) <= SMOOTH[0] + SMOOTH[1] * step;
}

// --- Hits ---------------------------------------------------------------------------

// ball.hits: who sent the ball away, and when, over everyone on court (people,
// pose sequences as filmed), in time order: [{ t, person, reach, track:
// [[t, x, y]], size }] (size: the ball's pixels over the torso length squared).
export function hits(frames, people) {
  return new Rally(frames, people).hits();
}

// ball.Rally: the ball's paths among the people on court, who hit it, and
// when it came back from someone not followed.
export class Rally {
  constructor(frames, people) {
    this.people = people;
    this.poses = new Poses(people);
    this.paths = people.length ? paths(frames, people, this.poses) : [];
  }

  hits() {
    let events = [];
    for (const tr of this.paths) {
      const e = leaving(tr, this.poses);
      if (e !== null) events.push(e);
    }
    events.sort((a, b) => a.t - b.t || a.person - b.person);
    events = notContinued(notDown(onePerPerson(events)), this.poses);
    events = notTosses(events, this.poses, this.paths);
    const kept = [];
    for (const e of [...events].sort((a, b) => a.reach - b.reach)) {
      if (!kept.some((k) => Math.abs(e.t - k.t) <= ONE_AT_A_TIME_S)) kept.push(e);
    }
    kept.sort((a, b) => a.t - b.t || a.person - b.person);
    return kept.map((e) => ({
      t: e.t, person: e.person, reach: e.reach, track: e.track.map((p) => [p[0], p[1], p[2]]), size: e.size,
    }));
  }

  // How fast the ball gets farther from person p's hips along the track
  // (torso lengths a second, negative: nearer), null when p is seen at too few
  // of its points.
  going(track, p) {
    const seen = this.seen(track, p);
    return seen.length >= 4 ? slope(seen.map((s) => s[0]), seen.map((s) => s[1])) : null;
  }

  // [t, torso lengths from person p's hips, their torso length] along the
  // track, where p is seen.
  seen(track, p) {
    const out = [];
    for (const q of track) {
      const a = this.poses.at(p, q[0]);
      if (a === null) continue;
      const kp = a[0]; const torso = torsoOf(kp);
      const hx = (kp[46] + kp[48]) / 2; const hy = (kp[47] + kp[49]) / 2;
      out.push([q[0], Math.hypot(q[1] - hx, q[2] - hy) / torso, torso]);
    }
    return out;
  }

  // Whether the track is the ball coming back to person p: likely the ball,
  // long enough, moving, and getting nearer to them fast enough.
  coming(track, p) {
    if (track.length < BACK_POINTS || median(track.map((q) => q[3])) < BACK_SCORE) return false;
    const seen = this.seen(track, p);
    if (seen.length < 4) return false;
    const last = track[track.length - 1];
    const moved = Math.hypot(last[1] - track[0][1], last[2] - track[0][2]);
    if (moved < BACK_TRAVEL * median(seen.map((s) => s[2]))) return false;
    return slope(seen.map((s) => s[0]), seen.map((s) => s[1])) <= -AWAY_SPEED;
  }

  // The ball sent away by person p swinging at t, when the swing gave no hit:
  // a likely track of it that starts by their hand about then and goes away
  // from them (the first, null if there is none).
  sent(p, t) {
    for (const tr of this.paths) {
      const [t0, x0, y0] = tr[0];
      if (!(t + SENT_FROM_S[0] <= t0 && t0 <= t + SENT_FROM_S[1])) continue;
      if (median(tr.map((q) => q[3])) < SENT_SCORE) continue;
      const h = this.poses.hand(p, t0, x0, y0);
      if (h === null || h[0] > REACH) continue;
      const v = this.going(tr, p);
      if (v !== null && v >= AWAY_SPEED) return tr;
    }
    return null;
  }

  // When someone not followed sent the ball back to person p's side: side are
  // the times p's side hit it, other those someone followed on the other side
  // did. Between two hits of p's side at most RALLY_S apart the ball went over
  // and back once: when no one followed hit it then and a track of it is seen
  // coming back to p (from COME_BACK_S after the first), the start of the
  // first such track.
  cameBack(p, side, other) {
    const sorted = [...side].sort((a, b) => a - b);
    const back = this.paths.filter((tr) => this.coming(tr, p)).map((tr) => tr[0][0]).sort((a, b) => a - b);
    const out = [];
    for (let k = 0; k + 1 < sorted.length; k++) {
      const a = sorted[k]; const b = sorted[k + 1];
      if (b - a > RALLY_S || other.some((t) => a < t && t < b)) continue;
      const first = back.find((t) => a + COME_BACK_S <= t && t < b);
      if (first !== undefined) out.push(first);
    }
    return out;
  }
}

// ball._slope: the least-squares line's slope.
function slope(ts, ys) {
  const n = ts.length;
  let mt = 0; let my = 0;
  for (let k = 0; k < n; k++) { mt += ts[k]; my += ys[k]; }
  mt /= n; my /= n;
  let num = 0; let den = 0;
  for (let k = 0; k < n; k++) {
    num += (ts[k] - mt) * (ys[k] - my);
    den += (ts[k] - mt) * (ts[k] - mt);
  }
  return den > 0 ? num / den : 0;
}

// The tracks hits looks at: of the candidates not on anyone's body, those
// away from the picture's edges ([[t, x, y, score, area]]).
export function paths(frames, people, poses = new Poses(people)) {
  if (!people.length) return [];
  const { width, height } = people[0];
  const seen = frames.map((f) => ({ t: f.t, blobs: f.blobs.filter((b) => !poses.onBody(f.t, b.x, b.y)) }));
  return tracks(seen, width, height).filter((tr) => inside(tr, width, height));
}

function inside(track, width, height) {
  const mx = EDGE * width; const my = EDGE * height;
  const ok = (p) => mx <= p[1] && p[1] <= width - mx && my <= p[2] && p[2] <= height - my;
  return ok(track[0]) && track.filter(ok).length >= 0.8 * track.length;
}

function leaving(track, poses) {
  const [t0, x0, y0] = track[0];
  const travel = Math.max(...track.map((p) => Math.hypot(p[1] - x0, p[2] - y0)));
  const head = track.slice(0, 8);
  if (track.length < MIN_TRACK || travel < MIN_TRAVEL_PX || !smooth(head)) return null;
  const [t1, x1, y1] = head[Math.min(3, head.length - 1)];
  const vx = (x1 - x0) / (t1 - t0); const vy = (y1 - y0) / (t1 - t0);
  let best = null;
  for (let p = 0; p < poses.people.length; p++) {
    let back = null;
    for (let k = 0; k <= Math.floor(BACK_S * ANALYSIS_FPS + 1e-9); k++) {
      const s = k / ANALYSIS_FPS;
      const h = poses.hand(p, t0 - s, x0 - vx * s, y0 - vy * s);
      if (h !== null && h[1] && (back === null || h[0] < back[0] || (h[0] === back[0] && t0 - s < back[1]))) {
        back = [h[0], t0 - s];
      }
    }
    if (back === null) continue;
    const [d0, tc] = back;
    const a = poses.at(p, tc);
    if (d0 > REACH || a === null || travel < MIN_TRAVEL * a[1]) continue;
    let away = 0;
    for (const [t, x, y] of track.slice(1, LOOK + 1)) {
      const h = poses.hand(p, t, x, y);
      if (h !== null) away = Math.max(away, h[0] - d0);
    }
    if (away < AWAY) continue;
    if (best === null || d0 < best.reach) {
      best = { t: tc, person: p, reach: d0, track, size: median(head.map((q) => q[4])) / (a[1] * a[1]) };
    }
  }
  if (best !== null) {
    const start = poses.hand(best.person, t0, x0, y0);
    if (start === null || !start[1]) return null; // the ball starts below the knees: off the ground
  }
  return best;
}

function median(values) {
  const v = [...values].sort((a, b) => a - b);
  const m = Math.floor(v.length / 2);
  return v.length % 2 ? v[m] : (v[m - 1] + v[m]) / 2;
}

// Without the hits that are the rest of an earlier hit's ball: the same person
// within AGAIN_S, starting where it was last seen (caught).
function notContinued(events, poses) {
  const out = [];
  const last = []; // the last piece of each kept hit's ball
  for (const e of events) {
    const k = out.findIndex((f, i) => f.person === e.person && e.t - f.t > 0 && e.t - f.t <= AGAIN_S
      && caught(last[i], e, poses));
    if (k < 0) { out.push(e); last.push(e); } else last[k] = e;
  }
  return out;
}

function onePerPerson(events) {
  const out = [];
  for (const e of events) {
    if (!out.some((f) => f.person === e.person && Math.abs(e.t - f.t) <= SAME_PERSON_S)) out.push(e);
  }
  return out;
}

function upright(e, up) {
  const tr = e.track;
  const k = Math.min(3, tr.length - 1);
  const dx = tr[k][1] - tr[0][1]; const dy = tr[k][2] - tr[0][2];
  return (up ? dy < 0 : dy > 0) && Math.abs(dx) <= TOSS_SLANT * Math.abs(dy);
}

// ball._not_tosses: without the toss of a serve: the ball sent straight up,
// or seen coming back to the same person, then sent away by them within
// TOSS_S (seen in pieces: only when that hit starts above their head).
function notTosses(events, poses, tracks) {
  return events.filter((e, i) => {
    const after = events.slice(i + 1).filter((f) => f.t - e.t > 0 && f.t - e.t <= TOSS_S);
    if (!after.length || after[0].person !== e.person) return true;
    const f = after[0];
    if (upright(e, true) || caught(e, f, poses)) return false;
    return !(aboveHead(f, poses) && sameBall(lastSeen(e, tracks, poses, f.track[0][0]), f.track[0], f.person, poses));
  });
}

// ball._above_head: whether f's ball starts above the hitter's head.
function aboveHead(f, poses) {
  const [t, , y] = f.track[0];
  const a = poses.at(f.person, t);
  return a !== null && finitePoint(a[0], 0) && y < a[0][1];
}

// Whether e's ball was last seen where f's starts, just before: the same ball,
// back with the person who sent it away.
function caught(e, f, poses) {
  return sameBall(e.track[e.track.length - 1], f.track[0], f.person, poses);
}

// ball._same_ball: whether a ball last seen at end is the one seen from start.
function sameBall(end, start, person, poses) {
  const [t0, x0, y0] = end;
  const [t1, x1, y1] = start;
  const a = poses.at(person, t1);
  if (a === null || !(t1 - t0 >= 0 && t1 - t0 <= CAUGHT_S)) return false;
  return Math.hypot(x1 - x0, y1 - y0) <= CAUGHT_REACH * a[1];
}

// ball._last_seen: where e's ball was last seen before the time `before`,
// followed on over the moments it was lost.
function lastSeen(e, tracks, poses, before) {
  let end = e.track[e.track.length - 1];
  for (;;) {
    const more = tracks.find((tr) => end[0] < tr[0][0] && tr[0][0] < before && sameBall(end, tr[0], e.person, poses));
    if (!more) return end;
    end = more[more.length - 1];
  }
}

// Without the ball sent straight down: bounced before a serve, dropped.
function notDown(events) {
  return events.filter((e) => !upright(e, false));
}

// --- Bounces ------------------------------------------------------------------------

export const BOUNCE_FIT_S = 0.2;
const BOUNCE_POINTS = 4;
const BOUNCE_JOIN_S = 0.2;
const BOUNCE_JOIN_M = 0.6;
const MIN_TURN_MS = 2.5;
const BOUNCE_CLEAR_S = 0.15;
const BOUNCE_MARGIN_M = 2.0;
const SAME_BOUNCE_S = 0.3;

// ball._fit: least-squares polynomial (degree 1 or 2) of coordinate k
// against time from t0: its coefficients, lowest first (null if they cannot
// be found).
function fit(points, t0, k, degree) {
  const m = degree + 1;
  const a = Array.from({ length: m }, () => new Array(m + 1).fill(0));
  for (const p of points) {
    const s = p[0] - t0;
    const pw = [1, s, s * s].slice(0, m);
    for (let i = 0; i < m; i++) {
      for (let j = 0; j < m; j++) a[i][j] += pw[i] * pw[j];
      a[i][m] += pw[i] * p[k];
    }
  }
  for (let c = 0; c < m; c++) {
    let piv = c;
    for (let r = c + 1; r < m; r++) if (Math.abs(a[r][c]) > Math.abs(a[piv][c])) piv = r;
    if (Math.abs(a[piv][c]) < 1e-12) return null;
    [a[c], a[piv]] = [a[piv], a[c]];
    for (let r = c + 1; r < m; r++) {
      const f = a[r][c] / a[c][c];
      for (let j = c; j <= m; j++) a[r][j] -= f * a[c][j];
    }
  }
  const x = new Array(m).fill(0);
  for (let r = m - 1; r >= 0; r--) {
    let v = a[r][m];
    for (let j = r + 1; j < m; j++) v -= a[r][j] * x[j];
    x[r] = v / a[r][r];
  }
  return x;
}

// ball._ground_scale: where a picture point is on the ground (metres), and
// how many pixels a metre across the court is there.
function groundScale(G, H, x, y) {
  const [gx, gy] = project(G, x, y);
  const a = project(H, gx - 0.5, gy);
  const b = project(H, gx + 0.5, gy);
  return [[gx, gy], Math.hypot(b[0] - a[0], b[1] - a[1])];
}

// ball._bounce_at: the bounce where the path `before` turns into `after`
// (parabolas in time fitted to each), if the two meet between lo and hi and
// it turns up enough there.
function bounceAt(before, after, t0, H, G, lo, hi, join) {
  if (before.length < BOUNCE_POINTS || after.length < BOUNCE_POINTS) return null;
  const fa = fit(before, t0, 2, 2); const fb = fit(after, t0, 2, 2);
  if (!fa || !fb) return null;
  const qa = fb[2] - fa[2]; const qb = fb[1] - fa[1]; const qc = fb[0] - fa[0];
  let roots;
  if (Math.abs(qa) < 1e-9) {
    if (qb === 0) return null;
    roots = [-qc / qb];
  } else {
    const disc = qb * qb - 4 * qa * qc;
    if (disc < 0) return null;
    const r = Math.sqrt(disc);
    roots = [(-qb - r) / (2 * qa), (-qb + r) / (2 * qa)];
  }
  roots = roots.filter((v) => lo - t0 <= v && v <= hi - t0);
  if (!roots.length) return null;
  const dt = roots.reduce((a, b) => (Math.abs(b) < Math.abs(a) ? b : a));
  const va = fa[1] + 2 * fa[2] * dt; const vb = fb[1] + 2 * fb[2] * dt;
  if (va <= vb) return null;
  const xa = fit(before, t0, 1, 1); const xb = fit(after, t0, 1, 1);
  if (!xa || !xb) return null;
  const xA = xa[0] + xa[1] * dt; const xB = xb[0] + xb[1] * dt;
  const x = (xA + xB) / 2; const y = fa[0] + fa[1] * dt + fa[2] * dt * dt;
  const [court, scale] = groundScale(G, H, x, y);
  if (!(scale > 0) || !Number.isFinite(scale)) return null;
  if (join && Math.abs(xA - xB) > BOUNCE_JOIN_M * scale + 3) return null;
  const turn = (va - vb) / scale;
  if (turn < MIN_TURN_MS) return null;
  return { t: t0 + dt, x, y, court, turn };
}

// ball.bounces: where and when the ball bounced on the court ({ t, x, y
// (picture pixels), court: [x, y] (metres), turn (m/s) }; H: the court's
// homography, court.js), not near the times of hits; in time order.
export function bounces(tracks, H, hits) {
  const G = invert(H);
  let found = [];
  // Kinks in a track.
  for (const tr of tracks) {
    for (let i = 0; i < tr.length; i++) {
      const t = tr[i][0];
      const before = tr.filter((p) => t - BOUNCE_FIT_S - 1e-9 <= p[0] && p[0] <= t);
      const after = tr.filter((p) => t <= p[0] && p[0] <= t + BOUNCE_FIT_S + 1e-9);
      const lo = tr[Math.max(0, i - 1)][0];
      const hi = tr[Math.min(tr.length - 1, i + 1)][0];
      const b = bounceAt(before, after, t, H, G, lo, hi, false);
      if (b) found.push(b);
    }
  }
  // One track ending where the next starts.
  for (const a of tracks) {
    for (const c of tracks) {
      const gap = c[0][0] - a[a.length - 1][0];
      if (!(gap > 0 && gap <= BOUNCE_JOIN_S)) continue;
      const end = a[a.length - 1][0];
      const before = a.filter((p) => p[0] >= end - BOUNCE_FIT_S - 1e-9);
      const after = c.filter((p) => p[0] <= c[0][0] + BOUNCE_FIT_S + 1e-9);
      const b = bounceAt(before, after, end, H, G, end - 0.05, c[0][0] + 0.05, true);
      if (b) found.push(b);
    }
  }
  const mx = DOUBLES_HALF_WIDTH + BOUNCE_MARGIN_M; const my = HALF_LENGTH + BOUNCE_MARGIN_M;
  found = found.filter((b) => Math.abs(b.court[0]) <= mx && Math.abs(b.court[1]) <= my
    && hits.every((h) => Math.abs(b.t - h) >= BOUNCE_CLEAR_S));
  // One a moment: the sharpest turn.
  found.sort((a, b) => b.turn - a.turn || a.t - b.t);
  const kept = [];
  for (const b of found) if (kept.every((k) => Math.abs(b.t - k.t) >= SAME_BOUNCE_S)) kept.push(b);
  return kept.sort((a, b) => a.t - b.t);
}
