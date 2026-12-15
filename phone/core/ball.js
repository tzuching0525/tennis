// The ball near the player, and whether a swing sent it away: a port of
// src/tennis_ai/ball.py (see there for how it works). Keep the two in step:
// tests/test_phone.py runs both on the same regions and ball frames.
//
// Poses here are 33 landmarks, x/y interleaved (66 numbers, image pixels).
// A region is { data: RGBA bytes, width, height }, as getImageData gives.
// Ball frames are [{ t, blobs: [{ x, y, size, aspect }] }].

export const ANALYSIS_FPS = 30;
export const TORSO_PX = 50;
const REGION = [5.0, 7.0, 4.0];

const YELLOW_MIN = 45;
const GREEN_MIN = 90;
const RED_PER_GREEN = [55, 125];
const MOVED_YELLOW_MIN = 30;
const MOVED_GREEN_MIN = 25;

const SIZE_RANGE = [0.07, 0.45];
const MAX_ASPECT = 5.0;
const LIMB_RADIUS = 0.2;
const HEAD_RADIUS = 0.45;
const STILL_S = 0.1;

const SEED_SPAN = [0.2, 6.0];
const SEED_BEND = [0.1, 0.15];
const SEED_SIZES = 3.0;
const GATE = [0.3, 0.3];
const MAX_STEP_S = 2.5 / ANALYSIS_FPS;

const WINDOW_S = [-0.35, 0.45];
const CONTACT_S = [-0.2, 0.3];
const REACH = 2.5;
const AWAY = 0.5;
const AWAY_FRAMES = 3;
const LEAVE_SPEED = 12.0;
const TURN_OFF = 1.2;
const TURN_JUMP = 3.0;
const TURN_SIZES = 2.0;
const TURN_ASPECT = 3.0;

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

const num = (v) => (v === null || v === undefined ? NaN : v);
const point = (kp, i) => [num(kp[2 * i]), num(kp[2 * i + 1])];
const isFinitePoint = (p) => Number.isFinite(p[0]) && Number.isFinite(p[1]);

function hipAndTorso(kp) {
  const sx = (num(kp[22]) + num(kp[24])) / 2;
  const sy = (num(kp[23]) + num(kp[25])) / 2;
  const hx = (num(kp[46]) + num(kp[48])) / 2;
  const hy = (num(kp[47]) + num(kp[49])) / 2;
  return [hx, hy, Math.hypot(sx - hx, sy - hy)];
}

// ball.ball_box: the region to look for the ball in, or null.
export function ballBox(kp, width, height, current = null) {
  const [hx, hy, torso] = hipAndTorso(kp);
  if (!(Number.isFinite(hx) && Number.isFinite(hy) && Number.isFinite(torso)) || torso < 8) return null;
  if (current
    && Math.hypot(hx - current.hipX, hy - current.hipY) <= 0.75 * current.torso
    && torso / current.torso >= 0.8 && torso / current.torso <= 1.25) return current;
  const [side, up, down] = REGION;
  const x0 = Math.max(0, Math.floor(hx - side * torso));
  const x1 = Math.min(width, Math.ceil(hx + side * torso));
  const y0 = Math.max(0, Math.floor(hy - up * torso));
  const y1 = Math.min(height, Math.ceil(hy + down * torso));
  if (x1 - x0 < 8 || y1 - y0 < 8) return null;
  const box = { x0, y0, width: x1 - x0, height: y1 - y0, scale: Math.min(1, TORSO_PX / torso), hipX: hx, hipY: hy, torso };
  box.w = Math.max(1, pyRound(box.width * box.scale));
  box.h = Math.max(1, pyRound(box.height * box.scale));
  return box;
}

// ball.ball_pixels: 1 where the scaled region looks like the ball.
export function ballPixels(cur, prev = null, next = null) {
  const n = cur.width * cur.height;
  const mask = new Uint8Array(n);
  const c = cur.data;
  const [lo, hi] = RED_PER_GREEN;
  for (let i = 0; i < n; i++) {
    const r = c[4 * i]; const g = c[4 * i + 1]; const b = c[4 * i + 2];
    if (Math.min(r, g) - b >= YELLOW_MIN && g >= GREEN_MIN && 100 * r >= lo * g && 100 * r <= hi * g) {
      mask[i] = 1;
      continue;
    }
    if (!prev || !next) continue;
    let turned = true;
    for (const o of [prev.data, next.data]) {
      const dr = r - o[4 * i]; const dg = g - o[4 * i + 1]; const db = b - o[4 * i + 2];
      if (Math.min(dr, dg) - Math.max(db, 0) < MOVED_YELLOW_MIN || dg < MOVED_GREEN_MIN) { turned = false; break; }
    }
    if (turned) mask[i] = 1;
  }
  return mask;
}

// ball.components: 8-connected regions as [pixels, sum x, sum y, left, right, top, bottom].
export function components(mask, w, h) {
  const seen = new Uint8Array(w * h);
  const out = [];
  const stack = [];
  for (let start = 0; start < w * h; start++) {
    if (!mask[start] || seen[start]) continue;
    seen[start] = 1;
    stack.push(start);
    let n = 0; let sx = 0; let sy = 0;
    let left = start % w; let right = left; let top = Math.floor(start / w); let bottom = top;
    while (stack.length) {
      const i = stack.pop();
      const x = i % w; const y = (i - x) / w;
      n++; sx += x; sy += y;
      if (x < left) left = x; if (x > right) right = x; if (y < top) top = y; if (y > bottom) bottom = y;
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
    out.push([n, sx, sy, left, right, top, bottom]);
  }
  return out;
}

function segmentDistance(px, py, a, b) {
  const dx = b[0] - a[0]; const dy = b[1] - a[1];
  const n = dx * dx + dy * dy;
  const u = n === 0 ? 0 : Math.max(0, Math.min(1, ((px - a[0]) * dx + (py - a[1]) * dy) / n));
  return Math.hypot(px - (a[0] + u * dx), py - (a[1] + u * dy));
}

function onBody(x, y, kp, torso) {
  const nose = point(kp, 0);
  if (isFinitePoint(nose) && Math.hypot(x - nose[0], y - nose[1]) <= HEAD_RADIUS * torso) return true;
  for (const [i, j] of LIMBS) {
    const a = point(kp, i); const b = point(kp, j);
    if (isFinitePoint(a) && isFinitePoint(b) && segmentDistance(x, y, a, b) <= LIMB_RADIUS * torso) return true;
  }
  return false;
}

// ball.find_blobs: ball-like blobs in a frame's scaled region, in frame pixels.
export function findBlobs(cur, box, kp, prev = null, next = null) {
  const mask = ballPixels(cur, prev, next);
  let torso = hipAndTorso(kp)[2];
  if (!Number.isFinite(torso) || torso <= 0) torso = box.torso;
  const blobs = [];
  for (const [n, sx, sy, left, right, top, bottom] of components(mask, cur.width, cur.height)) {
    const size = 2 * Math.sqrt(n / Math.PI) / (box.scale * torso);
    const bw = right - left + 1; const bh = bottom - top + 1;
    const aspect = Math.max(bw, bh) / Math.min(bw, bh);
    if (!(size >= SIZE_RANGE[0] && size <= SIZE_RANGE[1]) || aspect > MAX_ASPECT) continue;
    const x = box.x0 + (sx / n + 0.5) / box.scale;
    const y = box.y0 + (sy / n + 0.5) / box.scale;
    if (!onBody(x, y, kp, torso)) blobs.push({ x, y, size, aspect });
  }
  return blobs.sort((a, b) => a.y - b.y || a.x - b.x);
}

// ball.BallFinder: fed the analysed video frames in order. The region comes
// from the previous frame's pose; read(box) returns its pixels scaled to
// box.w x box.h (getImageData of the video drawn on a canvas).
export class BallFinder {
  constructor(width, height, read) {
    this.width = width; this.height = height; this.read = read;
    this.frames = [];
    this.box = null; this.lastKp = null; this.lastT = -Infinity;
    this.held = [];
  }

  // A frame at t seconds and the player's pose in it (null: not found).
  add(t, kp) {
    if (t - this.lastT < 0.9 / ANALYSIS_FPS) return;
    this.lastT = t;
    const last = this.lastKp;
    if (!kp) kp = new Float64Array(66).fill(NaN);
    let ok = 0;
    for (let i = 0; i < 33; i++) if (Number.isFinite(kp[2 * i]) && Number.isFinite(kp[2 * i + 1])) ok++;
    if (ok >= 4) this.lastKp = kp;
    this.box = last ? ballBox(last, this.width, this.height, this.box) : null;
    if (!this.box) { this.finish(); return; }
    const item = { t, box: this.box, kp, region: this.read(this.box) };
    if (this.held.length) this.flush(item);
    this.held = [...this.held.slice(-1), item];
  }

  finish() {
    if (this.held.length) { this.flush(null); this.held = []; }
    return this.frames;
  }

  flush(after) {
    const { t, box, kp, region } = this.held[this.held.length - 1];
    const before = this.held.length > 1 ? this.held[this.held.length - 2] : null;
    const prev = before && before.box === box ? before.region : null;
    const next = after && after.box === box ? after.region : null;
    this.frames.push({ t, blobs: findBlobs(region, box, kp, prev, next) });
  }
}

// --- Was a ball hit? (ball.hit) -------------------------------------------

function body(seq, t) {
  const f = Math.min(Math.max(pyRound(t * seq.fps), 0), seq.n - 1);
  const j = seq.joints;
  const sx = (j.left_shoulder.x[f] + j.right_shoulder.x[f]) / 2;
  const sy = (j.left_shoulder.y[f] + j.right_shoulder.y[f]) / 2;
  const hx = (j.left_hip.x[f] + j.right_hip.x[f]) / 2;
  const hy = (j.left_hip.y[f] + j.right_hip.y[f]) / 2;
  const knees = [j.left_knee.y[f], j.right_knee.y[f]].filter(Number.isFinite);
  return {
    wrists: [[j.left_wrist.x[f], j.left_wrist.y[f]], [j.right_wrist.x[f], j.right_wrist.y[f]]],
    torso: Math.hypot(sx - hx, sy - hy),
    kneeY: knees.length ? knees.reduce((a, b) => a + b, 0) / knees.length : NaN,
  };
}

function windowAround(frames, seq, contact) {
  const w = { t: [], blobs: [], wrists: [], torso: [], kneeY: [] };
  for (const fr of frames) {
    if (contact + WINDOW_S[0] <= fr.t && fr.t <= contact + WINDOW_S[1]) {
      const b = body(seq, fr.t);
      w.t.push(fr.t); w.blobs.push(fr.blobs); w.wrists.push(b.wrists); w.torso.push(b.torso); w.kneeY.push(b.kneeY);
    }
  }
  return w;
}

function moving(w) {
  return w.blobs.map((blobs, k) => {
    const torso = Number.isFinite(w.torso[k]) ? w.torso[k] : 50.0;
    const near = [];
    for (const j of [k - 2, k - 1, k + 1, k + 2]) if (j >= 0 && j < w.blobs.length) near.push(...w.blobs[j]);
    const still = STILL_S * torso;
    return blobs.filter((b) => near.every((o) => Math.hypot(b.x - o.x, b.y - o.y) > still));
  });
}

function seed(blobs, times, k, a, torso) {
  const u = (times[k + 1] - times[k]) / (times[k + 2] - times[k]);
  const frames = ((times[k + 2] - times[k]) * ANALYSIS_FPS) / 2;
  for (const [ic, c] of blobs[k + 2].entries()) {
    const span = Math.hypot(c.x - a.x, c.y - a.y) / torso;
    if (!(span / frames >= SEED_SPAN[0] && span / frames <= SEED_SPAN[1])) continue;
    const mx = a.x + u * (c.x - a.x); const my = a.y + u * (c.y - a.y);
    for (const [ib, b] of blobs[k + 1].entries()) {
      if (Math.hypot(b.x - mx, b.y - my) / torso > SEED_BEND[0] + SEED_BEND[1] * span) continue;
      const sizes = [a.size, b.size, c.size].sort((p, q) => p - q);
      if (sizes[2] > SEED_SIZES * sizes[0]) continue;
      return [[ib, b], [ic, c]];
    }
  }
  return null;
}

function extend(track, blobs, times, direction, torso, used) {
  for (;;) {
    const keys = [...track.keys()].sort((p, q) => p - q);
    const [k1, k2] = direction === 1 ? [keys[keys.length - 2], keys[keys.length - 1]] : [keys[1], keys[0]];
    const p1 = track.get(k1)[1]; const p2 = track.get(k2)[1];
    const nk = k2 + direction;
    if (nk < 0 || nk >= blobs.length || Math.abs(times[nk] - times[k2]) > MAX_STEP_S) return;
    const f = (times[nk] - times[k2]) / (times[k2] - times[k1]);
    const px = p2.x + f * (p2.x - p1.x); const py = p2.y + f * (p2.y - p1.y);
    const gate = GATE[0] * torso + GATE[1] * f * Math.hypot(p2.x - p1.x, p2.y - p1.y);
    let best = null;
    for (const [iq, q] of blobs[nk].entries()) {
      if (used.has(`${nk},${iq}`)) continue;
      const d = Math.hypot(q.x - px, q.y - py);
      if (d <= gate && (best === null || d < best[0])) best = [d, iq, q];
    }
    if (best === null) return;
    track.set(nk, [best[1], best[2]]);
  }
}

function tracks(blobs, torsos, times) {
  const out = [];
  const used = new Set();
  for (let k = 0; k < blobs.length - 2; k++) {
    const torso = torsos[k + 1];
    if (!Number.isFinite(torso)) continue;
    if (times[k + 1] - times[k] > MAX_STEP_S || times[k + 2] - times[k + 1] > MAX_STEP_S) continue;
    for (const [ia, a] of blobs[k].entries()) {
      if (used.has(`${k},${ia}`)) continue;
      const s = seed(blobs, times, k, a, torso);
      if (!s) continue;
      const track = new Map([[k, [ia, a]], [k + 1, s[0]], [k + 2, s[1]]]);
      for (const direction of [1, -1]) extend(track, blobs, times, direction, torso, used);
      for (const [kk, [ii]] of track) used.add(`${kk},${ii}`);
      out.push([...track.keys()].sort((p, q) => p - q).map((kk) => [kk, track.get(kk)[1]]));
    }
  }
  return out;
}

function handDistance(w, k, b) {
  const torso = w.torso[k];
  const ds = w.wrists[k].filter(isFinitePoint).map((p) => Math.hypot(b.x - p[0], b.y - p[1]));
  if (!ds.length || !Number.isFinite(torso) || torso <= 0) return null;
  return Math.min(...ds) / torso;
}

function atRacket(w, k, b) {
  if (Number.isFinite(w.kneeY[k]) && b.y > w.kneeY[k]) return null;
  const d = handDistance(w, k, b);
  return d !== null && d <= REACH ? d : null;
}

// ball.hit: whether the ball is seen leaving the racket around contact (s).
// seq is the cleaned pose as filmed (analysis.js sequences).
export function ballHit(frames, seq, contact) {
  const w = windowAround(frames, seq, contact);
  const blobs = moving(w);
  const [lo, hi] = CONTACT_S;
  for (const track of tracks(blobs, w.torso, w.t)) {
    const [k0, a] = track[0];
    const [k1, b] = track[Math.min(2, track.length - 1)];
    if (lo <= w.t[k0] - contact && w.t[k0] - contact <= hi) {
      const d0 = atRacket(w, k0, a);
      const [kf, f] = track[Math.min(AWAY_FRAMES, track.length - 1)];
      const d1 = handDistance(w, kf, f);
      if (d0 !== null && d1 !== null && d1 - d0 > AWAY) {
        const speed = Math.hypot(b.x - a.x, b.y - a.y) / w.torso[k0] / (w.t[k1] - w.t[k0]);
        if (speed >= LEAVE_SPEED) return true;
      }
    }
    const [ke, e] = track[track.length - 1];
    const [kp, p] = track[track.length - 2];
    if (!(lo <= w.t[ke] - contact && w.t[ke] - contact <= hi) || atRacket(w, ke, e) === null) continue;
    const torso = w.torso[ke];
    const vx = (e.x - p.x) / (w.t[ke] - w.t[kp]); const vy = (e.y - p.y) / (w.t[ke] - w.t[kp]);
    for (const gap of [1, 2]) {
      const kn = ke + gap;
      if (kn >= blobs.length) break;
      const dt = w.t[kn] - w.t[ke];
      const px = e.x + vx * dt; const py = e.y + vy * dt;
      for (const q of blobs[kn]) {
        const off = Math.hypot(q.x - px, q.y - py) / torso;
        const jump = Math.hypot(q.x - e.x, q.y - e.y) / torso;
        const sizes = Math.max(q.size, e.size) / Math.min(q.size, e.size);
        const speed = jump / dt;
        if (off >= TURN_OFF && jump <= TURN_JUMP * dt * ANALYSIS_FPS && sizes <= TURN_SIZES && q.aspect <= TURN_ASPECT
          && speed >= LEAVE_SPEED) return true;
      }
    }
  }
  return false;
}
