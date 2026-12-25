// Stroke analysis from a pose sequence: a port of the Python package
// (src/tennis_ai: pose.clean_pose, swing.*, classify.*, learned.*, pipeline.analyze;
// sound.py is in sound.js, ball.py in ball.js, ball_path.py in ball-path.js).
// Keep the two in step: tests/test_phone.py runs both on the same poses and
// compares the shots.
//
// A sequence here is { fps, width, height, n, joints, world } where joints
// maps a landmark name to { x: Float64Array(n), y: Float64Array(n) } in image
// pixels (y down), NaN where the player was not found. world is null or maps
// the same names to { x, y, z }: MediaPipe's 3D estimate in metres, hips at
// the origin, axes as the camera's (x right, y down, z away from the camera).

import { MODEL } from './learned-model.js';
import { AWAY_SPEED, ONE_AT_A_TIME_S, OVER_AND_BACK_S, Rally } from './ball.js';
import { ballX, shots as ballPathShots } from './ball-path.js';
import { atContact, soundDelay } from './sound.js';

export const LANDMARKS = {
  nose: 0,
  left_shoulder: 11,
  right_shoulder: 12,
  left_elbow: 13,
  right_elbow: 14,
  left_wrist: 15,
  right_wrist: 16,
  left_hip: 23,
  right_hip: 24,
  left_knee: 25,
  right_knee: 26,
  left_ankle: 27,
  right_ankle: 28,
};
export const JOINT_NAMES = Object.keys(LANDMARKS); // in landmark order
export const SKELETON_EDGES = [
  ['left_shoulder', 'right_shoulder'], ['left_shoulder', 'left_elbow'], ['left_elbow', 'left_wrist'],
  ['right_shoulder', 'right_elbow'], ['right_elbow', 'right_wrist'], ['left_shoulder', 'left_hip'],
  ['right_shoulder', 'right_hip'], ['left_hip', 'right_hip'], ['left_hip', 'left_knee'],
  ['left_knee', 'left_ankle'], ['right_hip', 'right_knee'], ['right_knee', 'right_ankle'],
];

// Same values as AnalysisConfig in src/tennis_ai/config.py.
export const DEFAULT_CONFIG = Object.freeze({
  handedness: 'auto', // 'auto' | 'right' | 'left' (as the pose model labels the arms)
  camera_view: 'auto', // 'auto' | 'behind' | 'front'
  view_correction: 'off', // 'auto' | 'on' | 'off' (view.py; config.py says why off)
  view_min_side_on_deg: 20.0,
  view_min_elev_deg: 15.0,
  max_gap_s: 0.25,
  smoothing_window_s: 0.15,
  min_peak_speed: 3.0,
  min_swing_interval_s: 0.8,
  dominance_window_s: 1.3,
  dominance_ratio: 0.6,
  preparation_window_s: 1.2,
  recovery_window_s: 1.0,
  preparation_speed_ratio: 1.25,
  min_swing_path: 0.35,
  min_wrist_ms: 1.5,
  wrist_dominance_window_s: 1.0,
  wrist_dominance_ratio: 1.5,
  serve_preparation_s: 2.0,
  serve_routine_s: 8.0,
  serve_routine_ratio: 0.5,
  max_off_frame: 0.2,
  use_sound: false,
  sound_min_heard: 0.7,
  serve_bounce_s: 5.0,
  bounce_quieter_db: 8.0,
  use_ball: true,
  ball_min_seen: 0.25,
  ball_swing_s: 0.45,
  ball_alone_size: 0.0008,
  ball_min_with_swing: 0.15,
  reversal_speed_ratio: 0.2,
  max_backswing_s: 0.8,
  max_followthrough_s: 0.8,
  contact_window_s: 0.1,
  overhead_lookback_s: 0.25,
  classifier: 'learned', // 'learned' | 'rules'
  overhead_min_height: 0.95,
  side_threshold: -0.3,
  volley_max_path: 1.5,
  slice_finish_weight: 60.0,
  slice_max_lift: 29.0,
  topspin_min_angle: 45.0,
  lob_min_angle: 65.0,
  lob_min_finish_height: 1.2,
  serve_min_gap_s: 4.0,
  serve_after_serve_s: 2.5,
  serve_pause_ratio: 0.7,
  one_hit_s: 0.3,
});
export const ARM_TRAVEL_WINDOW_S = 0.1; // swing.ARM_TRAVEL_WINDOW_S

// ------------------------------------------------------------------ numerics
// Python's round(): halves go to the even neighbour (round(4.5) == 4).
export function pyRound(x) {
  if (Math.abs(x % 1) === 0.5) return 2 * Math.round(x / 2);
  return Math.round(x);
}

// min()/max() with Python's NaN behaviour: the first argument wins unless the
// second compares strictly smaller/larger.
const pyMin = (a, b) => (b < a ? b : a);

const finite = (v) => Number.isFinite(v);

// numpy.nanpercentile with linear interpolation.
export function nanPercentile(values, q) {
  const v = [];
  for (const x of values) if (finite(x)) v.push(x);
  if (!v.length) return NaN;
  v.sort((a, b) => a - b);
  const rank = (q / 100) * (v.length - 1);
  const lo = Math.floor(rank);
  const hi = Math.ceil(rank);
  return v[lo] + (v[hi] - v[lo]) * (rank - lo);
}
export const nanMedian = (values) => nanPercentile(values, 50);

function nanMax(values) {
  let m = NaN;
  for (const x of values) if (finite(x) && !(m >= x)) m = x;
  return m;
}

// Least-squares fit of a polynomial in t, evaluated at the given points.
function polyFitEval(ts, ys, order, at) {
  const k = order + 1;
  const ata = Array.from({ length: k }, () => new Float64Array(k));
  const aty = new Float64Array(k);
  ts.forEach((t, i) => {
    const pw = [1];
    for (let p = 1; p < k; p++) pw.push(pw[p - 1] * t);
    for (let r = 0; r < k; r++) {
      aty[r] += pw[r] * ys[i];
      for (let c = 0; c < k; c++) ata[r][c] += pw[r] * pw[c];
    }
  });
  const coef = solve(ata, aty);
  return at.map((t) => coef.reduce((sum, c, p) => sum + c * t ** p, 0));
}

function solve(a, b) {
  // Gaussian elimination with partial pivoting (tiny systems only).
  const n = b.length;
  const m = a.map((row, i) => [...row, b[i]]);
  for (let col = 0; col < n; col++) {
    let piv = col;
    for (let r = col + 1; r < n; r++) if (Math.abs(m[r][col]) > Math.abs(m[piv][col])) piv = r;
    [m[col], m[piv]] = [m[piv], m[col]];
    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const f = m[r][col] / m[col][col];
      for (let c = col; c <= n; c++) m[r][c] -= f * m[col][c];
    }
  }
  return m.map((row, i) => row[n] / row[i]);
}

const savgolCache = new Map();
function savgolCoeffs(window, order) {
  const key = `${window}:${order}`;
  if (!savgolCache.has(key)) {
    const half = (window - 1) / 2;
    const ts = Array.from({ length: window }, (_, i) => i - half);
    // Weight of each sample in the fitted value at the centre.
    const coeffs = ts.map((_, j) => {
      const unit = ts.map((__, i) => (i === j ? 1 : 0));
      return polyFitEval(ts, unit, order, [0])[0];
    });
    savgolCache.set(key, coeffs);
  }
  return savgolCache.get(key);
}

// scipy.signal.savgol_filter(x, window, order) with its default mode="interp".
export function savgol(x, window, order) {
  const n = x.length;
  const half = (window - 1) / 2;
  const c = savgolCoeffs(window, order);
  const out = new Float64Array(n);
  for (let i = half; i < n - half; i++) {
    let s = 0;
    for (let j = 0; j < window; j++) s += c[j] * x[i - half + j];
    out[i] = s;
  }
  const local = Array.from({ length: window }, (_, i) => i);
  const head = polyFitEval(local, Array.from(x.slice(0, window)), order, local.slice(0, half));
  const tail = polyFitEval(local, Array.from(x.slice(n - window)), order, local.slice(window - half));
  head.forEach((v, i) => { out[i] = v; });
  tail.forEach((v, i) => { out[n - half + i] = v; });
  return out;
}

// [start, stop) runs of consecutive true values.
function trueRuns(mask) {
  const runs = [];
  let start = -1;
  for (let i = 0; i <= mask.length; i++) {
    const on = i < mask.length && mask[i];
    if (on && start < 0) start = i;
    if (!on && start >= 0) { runs.push([start, i]); start = -1; }
  }
  return runs;
}

// pose.fill_gaps: interpolate interior NaN runs of at most maxGap samples.
export function fillGaps(x, maxGap) {
  const out = Float64Array.from(x);
  const n = out.length;
  for (const [start, stop] of trueRuns(Array.from(out, Number.isNaN))) {
    if (start === 0 || stop === n || stop - start > maxGap) continue;
    const a = out[start - 1];
    const b = out[stop];
    for (let i = start; i < stop; i++) out[i] = a + ((b - a) * (i - start + 1)) / (stop - start + 1);
  }
  return out;
}

// pose.smooth_valid_runs: Savitzky-Golay over each run without NaNs.
export function smoothValidRuns(x, window, order = 2) {
  const out = Float64Array.from(x);
  for (const [start, stop] of trueRuns(Array.from(x, (v) => !Number.isNaN(v)))) {
    const length = stop - start;
    const w = Math.min(window, length % 2 === 1 ? length : length - 1);
    if (w > order + 1) out.set(savgol(x.subarray(start, stop), w, order), start);
  }
  return out;
}

// numpy.gradient along time, then the norm, times fps.
function speedOf(p, fps) {
  const n = p.x.length;
  const out = new Float64Array(n);
  if (n < 2) return out;
  for (let i = 0; i < n; i++) {
    const lo = i === 0 ? 0 : i - 1;
    const hi = i === n - 1 ? n - 1 : i + 1;
    const div = hi - lo;
    const dx = (p.x[hi] - p.x[lo]) / div;
    const dy = (p.y[hi] - p.y[lo]) / div;
    out[i] = Math.hypot(dx, dy) * fps;
  }
  return out;
}

function rollingNanMedian(x, window) {
  let w = Math.max(1, Math.min(window, x.length));
  if (w % 2 === 0) w -= 1;
  if (w <= 1) return Float64Array.from(x);
  const half = (w - 1) / 2;
  const n = x.length;
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const win = [];
    for (let j = i - half; j <= i + half; j++) win.push(x[Math.min(n - 1, Math.max(0, j))]);
    out[i] = nanMedian(win);
  }
  return out;
}

// ------------------------------------------------------------- sequences
export function emptySequence(n, fps, width, height, withWorld = false) {
  const joints = {};
  const world = withWorld ? {} : null;
  for (const name of JOINT_NAMES) {
    joints[name] = { x: new Float64Array(n).fill(NaN), y: new Float64Array(n).fill(NaN) };
    if (world) {
      world[name] = {
        x: new Float64Array(n).fill(NaN), y: new Float64Array(n).fill(NaN), z: new Float64Array(n).fill(NaN),
      };
    }
  }
  return { fps, width, height, n, joints, world };
}

// pose.clean_pose
export function cleanPose(seq, cfg = DEFAULT_CONFIG) {
  const maxGap = Math.max(1, pyRound(cfg.max_gap_s * seq.fps));
  let window = Math.max(3, pyRound(cfg.smoothing_window_s * seq.fps));
  if (window % 2 === 0) window += 1;
  const clean = (v) => smoothValidRuns(fillGaps(v, maxGap), window);
  const joints = {};
  for (const [name, p] of Object.entries(seq.joints)) joints[name] = { x: clean(p.x), y: clean(p.y) };
  let world = null;
  if (seq.world) {
    world = {};
    for (const [name, p] of Object.entries(seq.world)) world[name] = { x: clean(p.x), y: clean(p.y), z: clean(p.z) };
  }
  return { ...seq, joints, world };
}

// ------------------------------------------------------------------- view.py
const DEG = 180 / Math.PI;

function trunkOf(j, i) {
  const { left_shoulder: ls, right_shoulder: rs, left_hip: lh, right_hip: rh } = j;
  const t = [(ls.x[i] + rs.x[i]) / 2 - (lh.x[i] + rh.x[i]) / 2, (ls.y[i] + rs.y[i]) / 2 - (lh.y[i] + rh.y[i]) / 2];
  if (ls.z) t.push((ls.z[i] + rs.z[i]) / 2 - (lh.z[i] + rh.z[i]) / 2);
  return t;
}

// view.level then view.turn of one point.
function levelTurn(x, y, z, view) {
  const e = view.elev_deg / DEG;
  const a = view.yaw_deg / DEG;
  const y1 = y * Math.cos(e) + z * Math.sin(e);
  const z1 = -y * Math.sin(e) + z * Math.cos(e);
  return [x * Math.cos(a) + z1 * Math.sin(a), y1, -x * Math.sin(a) + z1 * Math.cos(a)];
}

// view.estimate_view: { yaw_deg, elev_deg, side_on_deg } or null.
export function estimateView(seq) {
  const w = seq.world;
  if (!w) return null;
  const ux = []; const uy = []; const uz = [];
  for (let i = 0; i < seq.n; i++) {
    const [x, y, z] = trunkOf(w, i);
    if (!finite(x) || !finite(y) || !finite(z)) continue;
    const norm = Math.hypot(x, y, z);
    ux.push(x / norm); uy.push(y / norm); uz.push(z / norm);
  }
  if (ux.length < 3) return null;
  const elev = -Math.atan2(nanMedian(uz), -nanMedian(uy)) * DEG;
  const level = { yaw_deg: 0, elev_deg: elev };
  let sin = 0; let cos = 0; let count = 0;
  for (const [l, r] of [['left_hip', 'right_hip'], ['left_shoulder', 'right_shoulder']]) {
    for (let i = 0; i < seq.n; i++) {
      const pl = levelTurn(w[l].x[i], w[l].y[i], w[l].z[i], level);
      const pr = levelTurn(w[r].x[i], w[r].y[i], w[r].z[i], level);
      const a = Math.atan2(pr[2] - pl[2], pr[0] - pl[0]);
      if (!finite(a)) continue;
      sin += Math.sin(2 * a); cos += Math.cos(2 * a); count++;
    }
  }
  const yaw = count ? (Math.atan2(sin / count, cos / count) / 2) * DEG : NaN;
  return { yaw_deg: yaw, elev_deg: elev, side_on_deg: Math.abs(yaw) };
}

export const needsCorrection = (view, cfg) => view.side_on_deg >= cfg.view_min_side_on_deg
  || Math.abs(view.elev_deg) >= cfg.view_min_elev_deg;

// view.standard_view: as a level camera square to the player's stance would see it.
export function standardView(seq, view) {
  if (!seq.world) return seq;
  const px = []; const m = [];
  for (let i = 0; i < seq.n; i++) {
    px.push(Math.hypot(...trunkOf(seq.joints, i)));
    m.push(Math.hypot(...trunkOf(seq.world, i)));
  }
  const torsoPx = nanMedian(px); const torsoM = nanMedian(m);
  if (!finite(torsoPx) || !finite(torsoM) || torsoM <= 0) return seq;
  const s = torsoPx / torsoM;
  const { left_hip: lh, right_hip: rh } = seq.joints;
  const out = emptySequence(seq.n, seq.fps, seq.width, seq.height);
  out.world = seq.world;
  for (const name of JOINT_NAMES) {
    const w = seq.world[name];
    for (let i = 0; i < seq.n; i++) {
      const [x, y] = levelTurn(w.x[i], w.y[i], w.z[i], view);
      out.joints[name].x[i] = s * x + (lh.x[i] + rh.x[i]) / 2;
      out.joints[name].y[i] = s * y + (lh.y[i] + rh.y[i]) / 2;
    }
  }
  return out;
}

// ------------------------------------------------------------ swing_speed.py
export const BALL_PER_WRIST = Object.freeze({ groundstroke: 3.3, serve: 4.9, overhead: 4.5, volley: 2.5 });
export const TORSO_M = 0.49;
export const MAX_WRIST_MS = 14.0;

// Peak 3D speed (m/s) of a landmark within k frames of frame c (NaN if unknown).
function worldPeakSpeed(pose, name, c, k) {
  const p = pose.world[name];
  const near = [];
  for (let i = Math.max(0, c - k); i <= Math.min(pose.n - 1, c + k); i++) {
    const lo = i === 0 ? 0 : i - 1;
    const hi = i === pose.n - 1 ? pose.n - 1 : i + 1;
    const d = hi - lo;
    near.push(Math.hypot((p.x[hi] - p.x[lo]) / d, (p.y[hi] - p.y[lo]) / d, (p.z[hi] - p.z[lo]) / d) * pose.fps);
  }
  const peak = nanMax(near);
  return finite(peak) ? peak : NaN;
}

export function wristSpeedMs(pose, orientation, features, cfg = DEFAULT_CONFIG) {
  let arm = orientation.racket_arm;
  if (features.hitting_wrist === 'other') arm = arm === 'right' ? 'left' : 'right';
  if (pose.world && pose.n > 1) {
    const k = Math.max(1, pyRound(cfg.contact_window_s * pose.fps));
    const peak = worldPeakSpeed(pose, `${arm}_wrist`, features.contact_frame, k);
    if (finite(peak)) return peak;
  }
  return features.peak_speed * TORSO_M;
}

export function ballSpeedKmh(stroke, wristMs, scale = 1) {
  const factor = BALL_PER_WRIST[stroke];
  if (factor === undefined || !finite(wristMs) || wristMs > MAX_WRIST_MS) return null;
  return wristMs * factor * 3.6 * scale;
}

function torsoFrame(seq) {
  const { left_shoulder: ls, right_shoulder: rs, left_hip: lh, right_hip: rh } = seq.joints;
  const n = seq.n;
  const cx = new Float64Array(n);
  const cy = new Float64Array(n);
  const torso = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    cx[i] = (ls.x[i] + rs.x[i] + lh.x[i] + rh.x[i]) / 4;
    cy[i] = (ls.y[i] + rs.y[i] + lh.y[i] + rh.y[i]) / 4;
    torso[i] = Math.hypot((ls.x[i] + rs.x[i]) / 2 - (lh.x[i] + rh.x[i]) / 2,
      (ls.y[i] + rs.y[i]) / 2 - (lh.y[i] + rh.y[i]) / 2);
  }
  return { cx, cy, scale: rollingNanMedian(torso, pyRound(seq.fps)) };
}

function relative(seq, name, frame, flipX = 1, flipY = 1) {
  const p = seq.joints[name];
  const n = seq.n;
  const x = new Float64Array(n);
  const y = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    x[i] = ((p.x[i] - frame.cx[i]) / frame.scale[i]) * flipX;
    y[i] = ((p.y[i] - frame.cy[i]) / frame.scale[i]) * flipY;
  }
  return { x, y };
}

// swing.detect_orientation
export function detectOrientation(seq, cfg = DEFAULT_CONFIG) {
  const frame = torsoFrame(seq);
  let arm = cfg.handedness;
  if (arm === 'auto') {
    const w = Math.max(1, pyRound(ARM_TRAVEL_WINDOW_S * seq.fps));
    const effort = {};
    for (const side of ['right', 'left']) {
      const rel = relative(seq, `${side}_wrist`, frame);
      let travel;
      if (seq.n > 2 * w) {
        travel = new Float64Array(seq.n - 2 * w);
        for (let i = 0; i < travel.length; i++) {
          travel[i] = Math.hypot(rel.x[i + 2 * w] - rel.x[i], rel.y[i + 2 * w] - rel.y[i]);
        }
      } else {
        travel = speedOf(rel, seq.fps);
      }
      const e = nanPercentile(travel, 95);
      effort[side] = finite(e) ? e : 0;
    }
    arm = effort.left > effort.right ? 'left' : 'right';
  }
  const other = arm === 'right' ? 'left' : 'right';
  let sign;
  if (cfg.camera_view === 'auto') {
    const a = seq.joints[`${arm}_shoulder`].x;
    const b = seq.joints[`${other}_shoulder`].x;
    const median = nanMedian(Array.from(a, (v, i) => v - b[i]));
    sign = finite(median) && median < 0 ? -1 : 1;
  } else {
    sign = (arm === 'right' ? 1 : -1) * (cfg.camera_view === 'behind' ? 1 : -1);
  }
  return { racket_arm: arm, forehand_sign: sign };
}

// swing.compute_body_motion (orientation can be given, e.g. from a longer history)
export function computeBodyMotion(seq, cfg = DEFAULT_CONFIG, orientation = null) {
  const frame = torsoFrame(seq);
  const orient = orientation || detectOrientation(seq, cfg);
  const other = orient.racket_arm === 'right' ? 'left' : 'right';
  const dominant = relative(seq, `${orient.racket_arm}_wrist`, frame, orient.forehand_sign, -1);
  const otherWrist = relative(seq, `${other}_wrist`, frame, orient.forehand_sign, -1);
  return {
    fps: seq.fps,
    n: seq.n,
    orientation: orient,
    dominant,
    other: otherWrist,
    dominantSpeed: speedOf(dominant, seq.fps),
    otherSpeed: speedOf(otherWrist, seq.fps),
  };
}

const nanToNum = (v) => (Number.isNaN(v) ? 0 : v);

function directionAt(motion, p) {
  const useOther = nanToNum(motion.otherSpeed[p]) > nanToNum(motion.dominantSpeed[p]);
  const w = useOther ? motion.other : motion.dominant;
  const lo = Math.max(0, p - 1);
  const hi = Math.min(motion.n - 1, p + 1);
  const vx = w.x[hi] - w.x[lo];
  const vy = w.y[hi] - w.y[lo];
  const norm = Math.hypot(vx, vy);
  if (!finite(norm) || norm === 0) return [NaN, NaN];
  return [vx / norm, vy / norm];
}

// scipy.signal.find_peaks(x, height=height, distance=distance)
export function findPeaks(x, height, distance) {
  const n = x.length;
  let peaks = [];
  let i = 1;
  while (i < n - 1) {
    if (x[i - 1] < x[i]) {
      let ahead = i + 1;
      while (ahead < n - 1 && x[ahead] === x[i]) ahead++;
      if (x[ahead] < x[i]) {
        peaks.push(Math.floor((i + ahead - 1) / 2));
        i = ahead;
      }
    }
    i++;
  }
  peaks = peaks.filter((p) => x[p] >= height);
  if (distance > 1 && peaks.length > 1) {
    const keep = peaks.map(() => true);
    const order = peaks.map((_, j) => j).sort((a, b) => x[peaks[a]] - x[peaks[b]] || a - b);
    for (let r = order.length - 1; r >= 0; r--) {
      const j = order[r];
      if (!keep[j]) continue;
      for (let k = j - 1; k >= 0 && peaks[j] - peaks[k] < distance; k--) keep[k] = false;
      for (let k = j + 1; k < peaks.length && peaks[k] - peaks[j] < distance; k++) keep[k] = false;
    }
    peaks = peaks.filter((_, j) => keep[j]);
  }
  return peaks;
}

// swing.detect_swings
export function detectSwings(motion, cfg = DEFAULT_CONFIG) {
  const fps = motion.fps;
  const combined = new Float64Array(motion.n);
  for (let i = 0; i < motion.n; i++) {
    const a = motion.dominantSpeed[i];
    const b = motion.otherSpeed[i];
    // numpy.fmax ignores a NaN when the other value is a number.
    combined[i] = nanToNum(Number.isNaN(a) ? b : Number.isNaN(b) ? a : Math.max(a, b));
  }
  const distance = Math.max(1, pyRound(cfg.min_swing_interval_s * fps));
  const peaks = findPeaks(combined, cfg.min_peak_speed, distance);
  if (!peaks.length) return [];
  const heights = peaks.map((p) => combined[p]);
  const directions = peaks.map((p) => directionAt(motion, p));
  const prepWindow = pyRound(cfg.preparation_window_s * fps);
  const recoveryWindow = pyRound(cfg.recovery_window_s * fps);
  const fasterReverse = (i, j) =>
    directions[i][0] * directions[j][0] < 0 && heights[j] >= cfg.preparation_speed_ratio * heights[i];
  const preparation = (i) => {
    for (let j = i + 1; j < peaks.length; j++) {
      if (peaks[j] - peaks[i] <= prepWindow && fasterReverse(i, j)) return true;
    }
    return false;
  };
  const recovery = (i) => {
    for (let j = 0; j < i; j++) {
      if (peaks[i] - peaks[j] <= recoveryWindow && fasterReverse(i, j)) return true;
    }
    return false;
  };
  const candidates = peaks.map((_, i) => i).filter((i) => !(preparation(i) || recovery(i)));
  const keptPeaks = candidates.map((i) => peaks[i]);
  const keptHeights = candidates.map((i) => heights[i]);
  const window = pyRound(cfg.dominance_window_s * fps);
  return keptPeaks.filter((p, i) => {
    let near = -Infinity;
    keptPeaks.forEach((q, j) => { if (Math.abs(q - p) <= window) near = Math.max(near, keptHeights[j]); });
    return keptHeights[i] >= cfg.dominance_ratio * near;
  });
}

const angle = (dy, dx) => (Math.atan2(dy, Math.abs(dx)) * 180) / Math.PI;

// swing.extract_features
export function extractFeatures(motion, contact, cfg = DEFAULT_CONFIG) {
  const fps = motion.fps;
  const n = motion.n;
  const domPeak = nanToNum(motion.dominantSpeed[contact]);
  const othPeak = nanToNum(motion.otherSpeed[contact]);
  const useOther = othPeak > 1.3 * domPeak;
  const wrist = useOther ? motion.other : motion.dominant;
  const speed = Array.from(useOther ? motion.otherSpeed : motion.dominantSpeed, nanToNum);
  const peak = speed[contact];

  const threshold = cfg.reversal_speed_ratio * peak;
  const lo = Math.max(0, contact - pyRound(cfg.max_backswing_s * fps));
  const hi = Math.min(n - 1, contact + pyRound(cfg.max_followthrough_s * fps));
  let start = lo;
  for (let i = contact - 1; i >= lo; i--) if (speed[i] < threshold) { start = i; break; }
  let end = hi;
  for (let i = contact + 1; i <= hi; i++) if (speed[i] < threshold) { end = i; break; }

  const xs = wrist.x;
  const ys = wrist.y;
  let pathLength = 0;
  for (let i = start; i < end; i++) {
    const step = Math.hypot(xs[i + 1] - xs[i], ys[i + 1] - ys[i]);
    if (finite(step)) pathLength += step;
  }

  const k = Math.max(1, pyRound(cfg.contact_window_s * fps));
  const a = Math.max(start, contact - k);
  const b = Math.min(end, contact + k);
  const lookback = Math.max(k, pyRound(cfg.overhead_lookback_s * fps));
  const windowYs = ys.slice(Math.max(0, contact - lookback), Math.min(n, contact + k + 1));

  let lowIdx = contact;
  let lowest = Infinity;
  for (let i = start; i <= contact; i++) {
    if (finite(ys[i]) && ys[i] < lowest) { lowest = ys[i]; lowIdx = i; }
  }
  const contactAngle = angle(ys[b] - ys[a], xs[b] - xs[a]);
  const followAngle = angle(ys[end] - ys[lowIdx], xs[end] - xs[lowIdx]);
  return {
    contact_frame: contact,
    start_frame: start,
    end_frame: end,
    contact_time_s: contact / fps,
    hitting_wrist: useOther ? 'other' : 'dominant',
    peak_speed: peak,
    duration_s: (end - start) / fps,
    path_length: pathLength,
    x_start: xs[start],
    x_contact: xs[contact],
    x_end: xs[end],
    y_start: ys[start],
    y_contact: ys[contact],
    y_end: ys[end],
    y_low_before: ys[lowIdx],
    contact_height_max: nanMax(windowYs),
    path_angle_deg: (contactAngle + followAngle) / 2,
    contact_angle_deg: contactAngle,
    follow_angle_deg: followAngle,
  };
}

// ------------------------------------------------------------ classification
const ZH = {
  serve: '發球', overhead: '高壓', volley: '截擊', forehand: '正拍', backhand: '反拍',
  topspin: '上旋', flat: '平擊', slice: '切削', lob: '高吊球',
};

export function shotLabel(stroke, side, spin, lang = 'zh') {
  if (lang === 'zh') {
    if (stroke === 'serve' || stroke === 'overhead') return ZH[stroke];
    const sideTxt = ZH[side] || '';
    if (stroke === 'volley') return `${sideTxt}截擊`;
    return `${sideTxt}${ZH[spin] || ''}`;
  }
  if (stroke === 'serve' || stroke === 'overhead') return stroke[0].toUpperCase() + stroke.slice(1);
  const sideTxt = side ? side[0].toUpperCase() + side.slice(1) : '';
  if (stroke === 'volley') return `${sideTxt} volley`;
  return `${sideTxt} ${spin || ''}`.trim();
}

export const labelKey = (stroke, side, spin) => [stroke, side || '', spin || ''].join('|');

export function labelOptions() {
  const combos = [];
  for (const side of ['forehand', 'backhand']) {
    for (const spin of ['topspin', 'flat', 'slice', 'lob']) combos.push(['groundstroke', side, spin]);
    combos.push(['volley', side, null]);
  }
  combos.push(['serve', null, null], ['overhead', null, null]);
  return combos.map(([stroke, side, spin]) => ({
    key: labelKey(stroke, side, spin), stroke, side, spin, label: shotLabel(stroke, side, spin),
  }));
}

const confidence = (margin, softness) => 1 / (1 + Math.exp(-Math.abs(margin) / softness));
export const sideScore = (f) => f.x_start - f.x_end + f.x_contact;
export const liftScore = (f, cfg = DEFAULT_CONFIG) => f.path_angle_deg + cfg.slice_finish_weight * f.y_end;

function classifySpin(f, cfg) {
  const lift = liftScore(f, cfg) - cfg.slice_max_lift;
  if (lift < 0) return ['slice', confidence(lift, 10)];
  const a = f.path_angle_deg;
  if (a >= cfg.lob_min_angle && f.y_end >= cfg.lob_min_finish_height) {
    const margin = pyMin(a - cfg.lob_min_angle, 10 * (f.y_end - cfg.lob_min_finish_height));
    return ['lob', confidence(margin, 5)];
  }
  if (a >= cfg.topspin_min_angle) {
    let margin = a - cfg.topspin_min_angle;
    margin = a >= cfg.lob_min_angle
      ? pyMin(margin, 10 * (cfg.lob_min_finish_height - f.y_end))
      : pyMin(margin, cfg.lob_min_angle - a);
    return ['topspin', pyMin(confidence(margin, 5), confidence(lift, 10))];
  }
  const margin = pyMin(cfg.topspin_min_angle - a, lift / 2);
  return ['flat', confidence(margin, 5)];
}

// classify.classify_swing
export function classifySwing(f, cfg = DEFAULT_CONFIG) {
  if (f.contact_height_max >= cfg.overhead_min_height) {
    return { stroke: 'overhead', side: null, spin: null,
      confidence: confidence(f.contact_height_max - cfg.overhead_min_height, 0.15) };
  }
  const s = sideScore(f) - cfg.side_threshold;
  const side = s >= 0 ? 'forehand' : 'backhand';
  const sideConf = confidence(s, 0.4);
  if (f.path_length <= cfg.volley_max_path) {
    return { stroke: 'volley', side, spin: null,
      confidence: pyMin(sideConf, confidence(cfg.volley_max_path - f.path_length, 0.2)) };
  }
  const [spin, spinConf] = classifySpin(f, cfg);
  return { stroke: 'groundstroke', side, spin, confidence: pyMin(sideConf, spinConf) };
}

const fmt = (v, digits) => (finite(v) ? v.toFixed(digits) : 'nan');
const signed = (v, digits) => (finite(v) && v >= 0 ? '+' : '') + fmt(v, digits);
const g = (v) => String(v); // like Python's {:g} for these config values

// classify.explain_swing
function serveRule(cfg) {
  return `（前面停頓 ${g(cfg.serve_min_gap_s)} 秒以上，或接在發球後 ${g(cfg.serve_after_serve_s)} 秒以上，`
    + '算發球；否則算高壓）';
}

export function explainSwing(f, cfg = DEFAULT_CONFIG) {
  const h = f.contact_height_max;
  if (h >= cfg.overhead_min_height) {
    return [`擊球時手腕高度 ${fmt(h, 2)} ≥ ${g(cfg.overhead_min_height)} → 過頭揮拍`
      + serveRule(cfg)];
  }
  const steps = [`擊球時手腕高度 ${fmt(h, 2)} < ${g(cfg.overhead_min_height)} → 不是過頭揮拍`];
  const s = sideScore(f);
  const side = s >= cfg.side_threshold ? '正拍' : '反拍';
  steps.push(`正反拍分數 ${signed(s, 2)}（≥ ${cfg.side_threshold} 是正拍）→ ${side}`);
  if (f.path_length <= cfg.volley_max_path) {
    steps.push(`揮拍長度 ${fmt(f.path_length, 2)} ≤ ${g(cfg.volley_max_path)} → 截擊（揮拍短）`);
    return steps;
  }
  steps.push(`揮拍長度 ${fmt(f.path_length, 2)} > ${g(cfg.volley_max_path)} → 落地球`);
  const lift = liftScore(f, cfg);
  steps.push(`抬升分數 ${fmt(lift, 0)} = 揮拍角度 ${signed(f.path_angle_deg, 0)}° `
    + `+ ${g(cfg.slice_finish_weight)} × 收拍高度 ${signed(f.y_end, 2)}`);
  if (lift < cfg.slice_max_lift) {
    steps.push(`抬升分數 < ${g(cfg.slice_max_lift)} → 切削（由上往下、收拍低）`);
    return steps;
  }
  steps.push(`抬升分數 ≥ ${g(cfg.slice_max_lift)} → 不是切削`);
  const [spin] = classifySpin(f, cfg);
  const a = f.path_angle_deg;
  if (spin === 'lob') {
    steps.push(`揮拍角度 ${fmt(a, 0)}° ≥ ${g(cfg.lob_min_angle)}° 且收拍高度 ${fmt(f.y_end, 2)} `
      + `≥ ${g(cfg.lob_min_finish_height)} → 高吊球（還沒用真實影片驗證）`);
  } else if (spin === 'topspin') {
    steps.push(`揮拍角度 ${fmt(a, 0)}° ≥ ${g(cfg.topspin_min_angle)}° → 上旋（還沒用真實影片驗證）`);
  } else {
    steps.push(`揮拍角度 ${fmt(a, 0)}° < ${g(cfg.topspin_min_angle)}° → 平擊（還沒用真實影片驗證）`);
  }
  return steps;
}

// --------------------------------------------------------------- learned.py
// Models learned on real play (see learned.py); the weights are in
// learned-model.js, generated from learned_model.json.
export const SWING_INPUTS = Object.freeze([
  'peak_speed', 'duration_s', 'path_length', 'x_start', 'x_contact', 'x_end', 'y_start',
  'y_contact', 'y_end', 'y_low_before', 'contact_height_max', 'path_angle_deg',
  'contact_angle_deg', 'follow_angle_deg',
]);
export const WRIST_INPUTS = Object.freeze([
  'wrist_ms', 'other_hand', 'racket_wrist_ms', 'other_wrist_ms', 'log_wrist_ratio', 'wrist_gap_m',
]);
// learned.HAND_INPUTS: where both wrists are at the swing's start, contact, end.
export const HAND_INPUTS = Object.freeze([
  'racket_x_start', 'racket_x_contact', 'racket_x_end', 'other_x_start', 'other_x_contact', 'other_x_end',
]);
// learned.CONTEXT_INPUTS: where the player is and when the opponent hit.
export const CONTEXT_INPUTS = Object.freeze(['net_up', 'net_smaller', 'since_opponent_s']);
export const LEARNED_INPUTS = Object.freeze([...SWING_INPUTS, ...WRIST_INPUTS, ...HAND_INPUTS, ...CONTEXT_INPUTS]);
const WRIST_CAP_MS = 14.0;
const USUAL_SHARE = 0.2;
const USUAL_MIN_FRAMES = 15;
const PLACE_WINDOW_S = 0.1;
const SINCE_MAX_S = 4.0;
const OWN_HIT_S = 0.8;
const FAR_SHARE = 0.5;
const NOWHERE = Object.freeze([NaN, NaN, NaN]);

// learned.hands_at
export function handsAt(motion, f) {
  const frames = [f.start_frame, f.contact_frame, f.end_frame];
  return [motion.dominant, motion.other].flatMap((w) => frames.map((i) => w.x[i]));
}

// learned._hips_and_torso: the hips' height and the torso length, frames lo..hi-1.
function hipsAndTorso(seq, lo = 0, hi = seq.n) {
  const j = seq.joints;
  const y = []; const torso = [];
  for (let i = lo; i < hi; i++) {
    const sx = (j.left_shoulder.x[i] + j.right_shoulder.x[i]) / 2;
    const sy = (j.left_shoulder.y[i] + j.right_shoulder.y[i]) / 2;
    const hx = (j.left_hip.x[i] + j.right_hip.x[i]) / 2;
    const hy = (j.left_hip.y[i] + j.right_hip.y[i]) / 2;
    const dx = sx - hx; const dy = sy - hy;
    y.push(hy);
    torso.push(Math.sqrt(dx * dx + dy * dy));
  }
  return [y, torso];
}

// The frames with both known (and a torso).
function placed(y, torso) {
  const out = [];
  y.forEach((v, i) => { if (finite(v) && finite(torso[i]) && torso[i] > 0) out.push(i); });
  return out;
}

// learned.usual_place: { hip_y, torso } where the person usually stands, or null.
export function usualPlace(seq) {
  const [y, torso] = hipsAndTorso(seq);
  const ok = placed(y, torso);
  if (ok.length < USUAL_MIN_FRAMES) return null;
  const cut = nanPercentile(ok.map((i) => y[i]), 100 * (1 - USUAL_SHARE));
  const low = ok.filter((i) => y[i] >= cut);
  return { hip_y: nanMedian(low.map((i) => y[i])), torso: nanMedian(low.map((i) => torso[i])) };
}

// learned.toward_net: [torso lengths up the picture, log of how much smaller].
export function towardNet(seq, frame, usual) {
  if (!usual) return [NaN, NaN];
  const k = Math.max(1, pyRound(PLACE_WINDOW_S * seq.fps));
  const [y, torso] = hipsAndTorso(seq, Math.max(0, frame - k), Math.min(seq.n, frame + k + 1));
  const ok = placed(y, torso);
  if (!ok.length) return [NaN, NaN];
  return [
    (usual.hip_y - nanMedian(ok.map((i) => y[i]))) / usual.torso,
    Math.log(usual.torso / nanMedian(ok.map((i) => torso[i]))),
  ];
}

// learned.since_opponent
export function sinceOpponent(t, mine, others) {
  const before = others.filter((o) => o < t);
  if (!before.length) return NaN;
  const last = Math.max(...before);
  if (t - last > SINCE_MAX_S || mine.some((h) => last < h && h < t - OWN_HIT_S)) return NaN;
  return t - last;
}

// learned.far_side: true for those on the far side of the court, from where
// each person usually stands (usualPlace, or null).
export function farSide(usual) {
  const top = nanMax(usual.map((u) => (u ? u.torso : NaN)));
  return usual.map((u) => !!u && u.torso < FAR_SHARE * top);
}

// learned.wrists_at_contact. pose: after cleanPose (and the view correction).
export function wristsAtContact(pose, orientation, features, hittingMs, cfg = DEFAULT_CONFIG) {
  if (!pose.world || pose.n < 2) return { hitting_ms: hittingMs, racket_ms: NaN, other_ms: NaN, gap_m: NaN };
  const arm = orientation.racket_arm;
  const other = arm === 'right' ? 'left' : 'right';
  const k = Math.max(1, pyRound(cfg.contact_window_s * pose.fps));
  const c = features.contact_frame;
  const a = pose.world[`${arm}_wrist`];
  const b = pose.world[`${other}_wrist`];
  return {
    hitting_ms: hittingMs,
    racket_ms: worldPeakSpeed(pose, `${arm}_wrist`, c, k),
    other_ms: worldPeakSpeed(pose, `${other}_wrist`, c, k),
    gap_m: Math.hypot(a.x[c] - b.x[c], a.y[c] - b.y[c], a.z[c] - b.z[c]),
  };
}

// learned.inputs: in LEARNED_INPUTS order, NaN where unknown; hands: handsAt;
// context: the CONTEXT_INPUTS (towardNet, sinceOpponent).
export function learnedInputs(f, w, hands = HAND_INPUTS.map(() => NaN), context = NOWHERE) {
  const x = SWING_INPUTS.map((name) => Number(f[name]));
  const hitting = finite(w.hitting_ms) ? pyMin(w.hitting_ms, WRIST_CAP_MS) : NaN;
  const ratio = finite(w.racket_ms) && finite(w.other_ms)
    ? Math.log(Math.max(w.racket_ms, 0.1) / Math.max(w.other_ms, 0.1)) : 0;
  x.push(hitting, f.hitting_wrist === 'other' ? 1 : 0, w.racket_ms, w.other_ms, ratio, w.gap_m, ...hands, ...context);
  return x;
}

// Standardised inputs for one model; an unknown input counts as average (0).
function standardised(m, x) {
  return m.use.map((i, k) => (finite(x[i]) ? (x[i] - m.mu[k]) / m.sd[k] : 0));
}

function dot(z, w) {
  let total = 0;
  for (let i = 0; i < z.length; i++) total += z[i] * w[i];
  return total;
}

function softmax(scores) {
  const top = Math.max(...scores);
  const e = scores.map((s) => Math.exp(s - top));
  let total = 0;
  for (const v of e) total += v;
  return e.map((v) => v / total);
}

const linear = (W, b, z) => W.map((row, i) => b[i] + dot(z, row));

// Class probabilities of one classifier ('kind', 'side' or 'slice'): the
// softmax of linear scores, or the mean of those of small networks.
export function learnedProbabilities(name, x) {
  const m = MODEL[name];
  const z = standardised(m, x);
  let p;
  if (m.nets) {
    p = m.classes.map(() => 0);
    for (const net of m.nets) {
      const hidden = linear(net.W1, net.b1, z).map(Math.tanh);
      softmax(linear(net.W2, net.b2, hidden)).forEach((v, k) => { p[k] += v / m.nets.length; });
    }
  } else {
    p = softmax(linear(m.W, m.b, z));
  }
  const out = {};
  m.classes.forEach((c, i) => { out[c] = p[i]; });
  return out;
}

// Typical ball speed (km/h) for this swing.
export function learnedBallSpeedKmh(x) {
  const m = MODEL.speed;
  const v = m.b + dot(standardised(m, x), m.w);
  return Math.min(Math.max(v, m.min), m.max);
}

function best(p) {
  let top = null;
  for (const [c, v] of Object.entries(p)) if (top === null || v > p[top]) top = c;
  return [top, p[top]];
}

// learned.classify
export function classifyLearned(x) {
  const p = learnedProbabilities('kind', x);
  const [kind, pKind] = p.volley >= MODEL.kind.volley_threshold ? ['volley', p.volley]
    : best({ groundstroke: p.groundstroke, overhead: p.overhead });
  if (kind === 'overhead') return { stroke: 'overhead', side: null, spin: null, confidence: pKind };
  const [side, pSide] = best(learnedProbabilities('side', x));
  if (kind === 'volley') return { stroke: 'volley', side, spin: null, confidence: pyMin(pKind, pSide) };
  const pSlice = learnedProbabilities('slice', x).slice;
  const [spin, pSpin] = pSlice >= MODEL.slice.threshold ? ['slice', pSlice] : ['topspin', 1 - pSlice];
  return { stroke: 'groundstroke', side, spin, confidence: pyMin(pyMin(pKind, pSide), pSpin) };
}

// learned.explain
export function explainLearned(x, cfg = DEFAULT_CONFIG) {
  const pct = (p, names) => Object.entries(p).sort((a, b) => b[1] - a[1])
    .map(([c, v]) => `${names[c]} ${(100 * v).toFixed(0)}%`).join('、');
  const cls = classifyLearned(x);
  const kinds = { groundstroke: '落地球', volley: '截擊', overhead: '過頭揮拍' };
  const lines = [`擊球類型：${pct(learnedProbabilities('kind', x), kinds)}`];
  if (cls.stroke === 'overhead') lines[0] += serveRule(cfg);
  if (cls.side !== null) {
    lines.push(`正反拍：${pct(learnedProbabilities('side', x), { forehand: '正拍', backhand: '反拍' })}`);
  }
  if (cls.stroke === 'groundstroke') {
    lines.push(`旋轉：${pct(learnedProbabilities('slice', x), { slice: '切削', drive: '上旋／平擊' })}`
      + '（平擊和上旋從動作分不出來，一律記上旋）');
  }
  lines.push('球速：從揮拍動作估計同類擊球的一般球速（平均差約 19 km/h），不是量到的球速');
  return lines;
}

// --------------------------------------------------------------- rating
const scale01 = (v, lo, hi) => Math.max(0, Math.min(100, ((v - lo) / (hi - lo)) * 100));

// rating.rate_shot with only the swing speed known (no ball data yet).
export function rateBySwing(ratio) {
  if (ratio == null || !finite(ratio)) return { score: null, outcome: 'unknown', components: {}, tips: [] };
  const value = scale01(ratio, 0.55, 1.3);
  const tips = ratio < 0.8 ? ['這拍揮得比平常慢，注意揮拍完整'] : [];
  return { score: value, outcome: 'unknown', components: { swing_speed: value }, tips };
}

const groupKey = (s) => (s.stroke === 'serve' || s.stroke === 'overhead' ? 'overhead' : `${s.stroke}:${s.side}:${s.spin}`);

// pipeline._rate_by_motion: each swing against the median of the same kind of shot.
export function rateByMotion(shots) {
  const groups = new Map();
  for (const s of shots) {
    const key = groupKey(s);
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(s.features.peak_speed);
  }
  for (const s of shots) {
    const norm = nanMedian(groups.get(groupKey(s)));
    s.rating = rateBySwing(norm > 0 ? s.features.peak_speed / norm : null);
  }
}

// ---------------------------------------------------------------- pipeline
export function makeShot(index, stroke, cls, features, cfg = DEFAULT_CONFIG) {
  return {
    index,
    time_s: features.contact_time_s,
    contact_frame: features.contact_frame,
    stroke,
    side: cls.side,
    spin: cls.spin,
    key: labelKey(stroke, cls.side, cls.spin),
    label_zh: shotLabel(stroke, cls.side, cls.spin, 'zh'),
    label_en: shotLabel(stroke, cls.side, cls.spin, 'en'),
    confidence: cls.confidence,
    features,
    reasons: explainSwing(features, cfg),
    rating: null,
    swing_speed_ms: null, // estimated from the swing, not measured on the ball
    ball_speed_kmh: null,
    model_inputs: null, // learned.inputs, when the learned models classified it
    ball_seen: null, // counted from the ball (null: the ball not used)
  };
}

// pipeline.by_sound: the candidates an impact sound confirms (given its
// loudness as impact_db), and a summary; all of them without impacts, with
// sound checking off, or unless most of the faster half of the swings come
// with an impact sound (else the ball is not heard and matches are chance).
// pipeline.in_picture: the player is in the picture at this frame (pose as
// filmed), unless the hips are more than cfg.max_off_frame outside it.
export function inPicture(pose, frame, cfg) {
  const { left_hip: lh, right_hip: rh } = pose.joints;
  const x = (lh.x[frame] + rh.x[frame]) / 2 / pose.width;
  const y = (lh.y[frame] + rh.y[frame]) / 2 / pose.height;
  if (!finite(x) || !finite(y)) return true;
  return Math.max(-x, x - 1, -y, y - 1) <= cfg.max_off_frame;
}

// pipeline.is_serve: an overhead at t (wrist speed wristMs) is a serve at the
// start, after a pause, or soon after another serve (serve practice);
// otherwise it is a smash. shots: the shots before it; those much slower than
// it (cfg.serve_pause_ratio) do not break the pause.
// pipeline.IN_PLAY_S: someone else sent the ball this soon before: in play, no serve.
export const IN_PLAY_S = 2.0;

// pipeline.BALL_SIDE_*: forehand or backhand from where the ball was when it
// was hit: on the player's right a forehand, everyone taken as right-handed
// unless set left-handed; not side-on, nor this near the middle of the hips.
export const BALL_SIDE_TORSOS = 0.3;
export const BALL_SIDE_MAX_SIDE_ON_DEG = 75.0;

// pipeline.ball_x_at: where the ball was across the picture at t when it was
// hit, its track after ([t, x, y, ...], ...) followed back from its first two points.
export function ballXAt(track, t) {
  if (!track || !track.length) return NaN;
  const [t0, x0] = track[0];
  if (track.length < 2 || track[1][0] <= t0) return x0;
  const [t1, x1] = track[1];
  return x0 + ((x1 - x0) / (t1 - t0)) * (t - t0);
}

// pipeline.ball_side: 'forehand' | 'backhand' from where the ball was across
// the player when hit (x: picture pixels at t; seq: the pose as filmed; far:
// seen from the front), or null when not known or too near the middle.
export function ballSide(seq, t, x, far, cfg) {
  if (!Number.isFinite(x) || seq.n === 0) return null;
  const i = Math.min(Math.max(pyRound(t * seq.fps), 0), seq.n - 1);
  const j = seq.joints;
  const hx = (j.left_hip.x[i] + j.right_hip.x[i]) / 2;
  const hy = (j.left_hip.y[i] + j.right_hip.y[i]) / 2;
  const dx = (j.left_shoulder.x[i] + j.right_shoulder.x[i]) / 2 - hx;
  const dy = (j.left_shoulder.y[i] + j.right_shoulder.y[i]) / 2 - hy;
  const torso = Math.sqrt(dx * dx + dy * dy);
  if (!(Number.isFinite(torso) && torso > 0 && Number.isFinite(hx))) return null;
  const across = ((x - hx) / torso) * (far ? -1 : 1); // the player's right positive
  if (Math.abs(across) < BALL_SIDE_TORSOS) return null;
  return (across > 0) === (cfg.handedness !== 'left') ? 'forehand' : 'backhand';
}

export function isServe(t, wristMs, shots, cfg) {
  const floor = finite(wristMs) ? cfg.serve_pause_ratio * pyMin(wristMs, MAX_WRIST_MS) : 0;
  let previous = null;
  for (let k = shots.length - 1; k >= 0; k--) {
    const v = shots[k].swing_speed_ms;
    if (v == null || !(v < floor)) { previous = shots[k]; break; }
  }
  if (!previous) return true;
  const gap = t - previous.time_s;
  return gap >= cfg.serve_min_gap_s || (previous.stroke === 'serve' && gap >= cfg.serve_after_serve_s);
}

export function bySound(candidates, impacts, cfg) {
  if (!impacts || !cfg.use_sound) return { candidates, check: null };
  const contacts = candidates.map((c) => c.features.contact_time_s);
  const delay = soundDelay(contacts, impacts.map((i) => i.t));
  const hits = contacts.map((t) => atContact(t, impacts, delay));
  const kept = [];
  candidates.forEach((c, k) => { if (hits[k]) kept.push({ ...c, impact_db: hits[k].db }); });
  const heard = fasterHalfShare(candidates, hits.map((h) => !!h));
  const used = kept.length > 0 && heard >= cfg.sound_min_heard;
  const check = {
    impacts: impacts.length,
    confirmed: kept.length,
    dropped: candidates.length - kept.length,
    delay_s: pyRound(delay * 100) / 100,
    heard: pyRound(heard * 100) / 100,
    used,
  };
  return { candidates: used ? kept : candidates, check };
}

// pipeline.from_ball: one stroke per time the ball was sent away (hits, s),
// at that time: the nearest swing within cfg.ball_swing_s, else one made at
// the fastest movement of the hands within that (or at that time if it is not
// known). seq: the cleaned pose the motion is of. A groundstroke's or
// volley's side is sideAt(t, x) where that says, x the ball's place across
// the picture then (hitX, in hits' order).
export function fromBall(candidates, hits, seq, motion, cfg, context = null, hitX = null, sideAt = null) {
  const out = [];
  const free = [...candidates];
  const frameAt = (t) => Math.min(Math.max(pyRound(t * seq.fps), 0), seq.n - 1);
  const pairs = hits.map((t, k) => [t, hitX ? hitX[k] : NaN]).sort((a, b) => a[0] - b[0]);
  for (const [t, ballX] of pairs) {
    let cand = null;
    for (const c of free) {
      const d = Math.abs(c.features.contact_time_s - t);
      if (d <= cfg.ball_swing_s && (cand === null || d < Math.abs(cand.features.contact_time_s - t))) cand = c;
    }
    if (cand !== null) {
      free.splice(free.indexOf(cand), 1);
    } else {
      const lo = Math.max(0, Math.ceil((t - cfg.ball_swing_s) * seq.fps));
      const hi = Math.min(motion.dominantSpeed.length, Math.floor((t + cfg.ball_swing_s) * seq.fps) + 1);
      let frame = frameAt(t);
      let top = 0;
      for (let i = lo; i < hi; i++) {
        const a = motion.dominantSpeed[i]; const b = motion.otherSpeed[i];
        let v = Number.isNaN(a) ? b : Number.isNaN(b) ? a : Math.max(a, b);
        if (Number.isNaN(v)) v = 0;
        if (v > top) { top = v; frame = i; }
      }
      cand = candidateAt(seq, motion, frame, cfg, context);
    }
    if (cand.inputs && context) {
      const x = [...cand.inputs.slice(0, -CONTEXT_INPUTS.length), ...context(cand.features.contact_frame, t)];
      cand = { ...cand, cls: classifyLearned(x), inputs: x };
    }
    const side = sideAt && cand.cls.side != null ? sideAt(t, ballX) : null;
    if (side !== null) cand = { ...cand, cls: { ...cand.cls, side } };
    out.push({ ...cand, features: { ...cand.features, contact_time_s: t, contact_frame: frameAt(t) }, ball_seen: true });
  }
  return out.sort((a, b) => a.features.contact_time_s - b.features.contact_time_s);
}

// pipeline._candidate: the swing with contact at frame contact, classified;
// context(frame, t): the learned CONTEXT_INPUTS there.
function candidateAt(seq, motion, contact, cfg, context = null) {
  const features = extractFeatures(motion, contact, cfg);
  const wrist = wristSpeedMs(seq, motion.orientation, features, cfg);
  if (cfg.classifier === 'learned') {
    const inputs = learnedInputs(
      features, wristsAtContact(seq, motion.orientation, features, wrist, cfg), handsAt(motion, features),
      context ? context(features.contact_frame, features.contact_time_s) : NOWHERE,
    );
    return { features, wrist, cls: classifyLearned(inputs), inputs };
  }
  return { features, wrist, cls: classifySwing(features, cfg), inputs: null };
}

// pipeline.faster_half_share: the share of the faster half of the candidates
// (by wrist speed) that are flagged.
export function fasterHalfShare(candidates, flags) {
  const speed = candidates.map((c) => (finite(c.wrist) ? c.wrist : 0));
  const middle = speed.length ? [...speed].sort((a, b) => a - b)[Math.floor(speed.length / 2)] : 0;
  const fast = flags.filter((f, k) => speed[k] >= middle);
  return fast.length ? fast.filter((f) => f).length / fast.length : 0;
}

// pipeline.real_strokes: the candidates ({ features, wrist, cls, inputs,
// impact_db }, in time order) that are strokes. Dropped: swings slower than
// minMs (m/s); those next to a much faster one (its preparation or recovery);
// slower ones shortly before an overhead swing (a serve's toss and take-back);
// by their sound, ones a little before an overhead swing that sound much
// quieter than it (bouncing the ball before a serve); then the serve's routine.
export function realStrokes(candidates, cfg, minMs) {
  const speed = candidates.map((c) => (finite(c.wrist) ? pyMin(c.wrist, MAX_WRIST_MS) : 0));
  const times = candidates.map((c) => c.features.contact_time_s);
  const outdone = (i, j) => {
    const dt = times[j] - times[i];
    if (Math.abs(dt) <= cfg.wrist_dominance_window_s && speed[j] >= cfg.wrist_dominance_ratio * speed[i]) {
      return true;
    }
    if (candidates[j].cls.stroke !== 'overhead' || candidates[i].cls.stroke === 'overhead') return false;
    if (dt > 0 && dt <= cfg.serve_preparation_s && speed[j] >= speed[i]) return true;
    const dbI = candidates[i].impact_db; const dbJ = candidates[j].impact_db;
    return dbI != null && dbJ != null && dt > 0 && dt <= cfg.serve_bounce_s
      && dbI <= dbJ - cfg.bounce_quieter_db;
  };
  const kept = [];
  candidates.forEach((c, i) => {
    if (speed[i] >= minMs && !candidates.some((_, j) => j !== i && outdone(i, j))) kept.push(i);
  });
  const routine = serveRoutine(kept.map((i) => candidates[i]), kept.map((i) => speed[i]), cfg);
  return kept.filter((_, n) => !routine.has(n)).map((i) => candidates[i]);
}

// pipeline.serve_routine: indices of the swings that lead up to an overhead
// swing (bouncing the ball, the toss, getting ready): going back over
// cfg.serve_routine_s, those at most cfg.serve_routine_ratio as fast as it,
// until one that is faster or itself overhead.
export function serveRoutine(candidates, speed, cfg) {
  const routine = new Set();
  if (!(cfg.serve_routine_ratio > 0)) return routine;
  candidates.forEach((c, j) => {
    if (c.cls.stroke !== 'overhead') return;
    const t = c.features.contact_time_s;
    for (let i = j - 1; i >= 0; i--) {
      if (t - candidates[i].features.contact_time_s > cfg.serve_routine_s) break;
      if (candidates[i].cls.stroke === 'overhead' || speed[i] > cfg.serve_routine_ratio * speed[j]) break;
      routine.add(i);
    }
  });
  return routine;
}

// pipeline.analyze. options.orientation fixes the orientation and
// options.view the camera angle (live analysis takes both from a longer
// stretch than the window it analyses; undefined = estimate here).
// options.impacts: the soundtrack's impact sounds ([{ t, db }], sound.js);
// options.hits: when the shots are counted from the ball (analyzePeople), the
// times this person sent it away: each is a shot, other swings are not;
// options.hitX: where the ball was across the picture then (ballXAt), for
// forehand or backhand (ballSide). options.far: the person is on the far side (where they are is not used);
// options.usual: where they usually stand (live analysis: from a longer
// stretch; undefined = from this pose).
export function analyze(seq, cfg = DEFAULT_CONFIG, options = {}) {
  const raw = seq;
  const usual = options.usual !== undefined ? options.usual : options.far ? null : usualPlace(seq);
  const context = (frame, t) => [
    ...towardNet(raw, frame, usual), sinceOpponent(t, options.hits || [], options.others || []),
  ];
  const view = options.view !== undefined ? options.view
    : cfg.view_correction !== 'off' ? estimateView(seq) : null;
  const corrected = !!view && cfg.view_correction !== 'off'
    && (cfg.view_correction === 'on' || needsCorrection(view, cfg));
  const shown = cleanPose(seq, cfg);
  const sideView = view || !seq.world || !(options.hitX && options.hitX.length) ? view : estimateView(seq);
  const byBallSide = !sideView || sideView.side_on_deg < BALL_SIDE_MAX_SIDE_ON_DEG;
  const sideAt = (t, x) => (byBallSide ? ballSide(shown, t, x, !!options.far, cfg) : null);
  const clean = corrected ? cleanPose(standardView(seq, view), cfg) : shown;
  const motion = computeBodyMotion(clean, cfg, options.orientation || null);
  const candidates = [];
  for (const contact of detectSwings(motion, cfg)) {
    const c = candidateAt(clean, motion, contact, cfg, context);
    if (c.features.path_length >= cfg.min_swing_path) candidates.push(c);
  }
  const swings = candidates.filter((c) => inPicture(shown, c.features.contact_frame, cfg));
  const heard = bySound(swings, options.impacts, cfg);
  // The speed floor is for 3D wrist speeds; without 3D landmarks the speed is
  // estimated from the 2D pose and reads low, so only the comparison applies.
  // Nor are an overhead's and a groundstroke's speeds comparable then: the
  // serve rules that compare them are left out.
  const minMs = clean.world ? cfg.min_wrist_ms : 0;
  if (!clean.world) cfg = { ...cfg, serve_routine_ratio: 0, serve_pause_ratio: 0 };
  const shots = [];
  const strokes = options.hits == null ? realStrokes(heard.candidates, cfg, minMs)
    : fromBall(heard.candidates, options.hits, clean, motion, cfg, context, options.hitX || null, sideAt);
  for (const { features, wrist, cls, inputs: x, ball_seen: ballSeen } of strokes) {
    let stroke = cls.stroke;
    const t = features.contact_time_s;
    if (stroke === 'overhead' && isServe(t, wrist, shots, cfg)
      && !(options.others || []).some((o) => t - o > 0 && t - o <= IN_PLAY_S)) stroke = 'serve';
    const shot = makeShot(shots.length, stroke, cls, features, cfg);
    shot.swing_speed_ms = wrist;
    shot.ball_seen = ballSeen ?? null;
    if (x) {
      shot.ball_speed_kmh = learnedBallSpeedKmh(x);
      shot.model_inputs = x;
      shot.reasons = explainLearned(x, cfg);
    } else {
      shot.ball_speed_kmh = ballSpeedKmh(stroke, wrist);
    }
    shots.push(shot);
  }
  rateByMotion(shots);
  return { shots, orientation: motion.orientation, pose: shown, view, view_corrected: corrected, sound: heard.check, ball: null };
}

// pipeline.analyze_people: everyone on court (people[k] is person k's pose as
// filmed): their analyses, the shots counted from the ball when it was found
// in the video (options.balls: the ball frames, ball.js), else from the
// motion, only one person hitting at a time. A hit counts when the hitter
// swung then, or when the ball looks next to them (cfg.ball_alone_size); the
// ball is used when there are enough hits and enough of them came with a
// swing. Returns { results, hits }: hits are who sent the ball away, when
// (those that count; null without the ball).
export function analyzePeople(people, cfg = DEFAULT_CONFIG, options = {}) {
  const { balls, ballNet, ...rest } = options;
  const far = farSide(people.map(usualPlace));
  const byMotion = people.map((seq, k) => analyze(seq, cfg, { ...rest, hits: null, far: far[k] }));
  if (!balls || !cfg.use_ball) return { results: oneHit(byMotion, cfg), hits: null };
  if (ballNet && people.length) return byBallPath(people, cfg, rest, far, byMotion, balls);
  const mine = byMotion.map((r) => r.shots.map((s) => s.time_s));
  const rally = new Rally(balls, people);
  const { hits: found, withSwing } = countedHits(rally.hits(), mine, cfg);
  const swings = together(mine.flat(), ONE_AT_A_TIME_S).length;
  // [time, person, the ball's track after] of every hit counted
  const counted = found.map((h) => [h.t, h.person, h.track]);
  mine.forEach((times, k) => {
    for (const t of times) {
      if (found.some((h) => h.person === k && Math.abs(h.t - t) <= cfg.ball_swing_s)) continue;
      if (counted.some((c) => Math.abs(c[0] - t) <= ONE_AT_A_TIME_S)) continue;
      if (counted.some((c) => c[1] === k && Math.abs(c[0] - t) <= OVER_AND_BACK_S)) continue;
      const track = rally.sent(k, t);
      if (track !== null) counted.push([t, k, track]);
    }
  });
  counted.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const used = found.length > 0 && counted.length >= cfg.ball_min_seen * swings && withSwing >= cfg.ball_min_with_swing;
  const check = { hits: found.length, swings, with_swing: pyRound(withSwing * 100) / 100, used };
  if (!used) return { results: oneHit(byMotion, cfg).map((r) => ({ ...r, ball: check })), hits: found };
  check.back = cameBack(rally, counted);
  const results = people.map((seq, k) => ({
    ...analyze(seq, cfg, {
      ...rest,
      hits: counted.filter((c) => c[1] === k).map((c) => c[0]),
      hitX: counted.filter((c) => c[1] === k).map((c) => ballXAt(c[2], c[0])),
      others: [...counted.filter((c) => c[1] !== k).map((c) => c[0]), ...check.back],
      far: far[k],
    }),
    ball: check,
  }));
  return { results, hits: found };
}

// pipeline._by_ball_path: analyzePeople with the ball net's frames (options.
// ballNet): the swings checked against the ball's path (ball-path.js); the
// other side's hits it adds are ball.back (only counted, like those of the
// opponent nobody followed). Also returns hits: [{ t, person, track (or
// null) }] of the shots kept, and tracks: the ball's path (its tracks), for showing.
function byBallPath(people, cfg, rest, far, byMotion, balls) {
  const swings = oneHit(byMotion, cfg).map((r) => r.shots.map((s) => s.time_s));
  const { width, height } = people[0];
  const { kept, added, pts, tracks } = ballPathShots(swings, far, balls, people, width, height);
  const times = pts.map((p) => p[0]);
  const seen = kept.filter((h) => h[2]).length;
  const check = {
    hits: seen,
    swings: together(swings.flat(), ONE_AT_A_TIME_S).length,
    with_swing: 1,
    used: true,
    finder: 'net',
    kept: kept.length,
    back: added.map((a) => a[0]),
  };
  const results = people.map((seq, k) => {
    const mine = kept.filter((h) => h[1] === k);
    return {
      ...analyze(seq, cfg, {
        ...rest,
        hits: mine.map((h) => h[0]),
        hitX: mine.map((h) => (h[2] ? ballX(pts, times, h[0]) : NaN)),
        others: [...kept.filter((h) => h[1] !== k).map((h) => h[0]), ...check.back],
        far: far[k],
      }),
      ball: check,
    };
  });
  // (A hit's track: the one the ball left on, when it was seen at the hand.)
  const leftOn = (t) => tracks.find((tr) => tr[tr.length - 1][0] >= t && tr[0][0] <= t + 0.3) || null;
  return { results, hits: kept.map((h) => ({ t: h[0], person: h[1], track: h[2] ? leftOn(h[0]) : null })), tracks };
}

// pipeline.came_back: when someone not followed sent the ball back, to the
// person who hit it most, whose side is theirs and everyone whose ball went
// away from them too; the others are on the other side.
function cameBack(rally, counted) {
  if (!counted.length) return [];
  const people = [...new Set(counted.map((c) => c[1]))].sort((a, b) => a - b);
  let main = people[0]; let most = -1;
  for (const p of people) {
    const n = counted.filter((c) => c[1] === p).length;
    if (n > most) { main = p; most = n; }
  }
  const side = []; const other = [];
  for (const [t, p, track] of counted) {
    const v = p === main ? null : rally.going(track, main);
    (p === main || (v !== null && v >= AWAY_SPEED) ? side : other).push(t);
  }
  return rally.cameBack(main, side, other);
}

// pipeline.counted_hits: the hits that count (with a swing of the hitter
// within cfg.ball_swing_s, or a ball that looks next to them), and the share
// of all hits that came with a swing. swings[k]: the times person k swung.
export function countedHits(hits, swings, cfg) {
  const swung = hits.map((h) => swings[h.person].some((t) => Math.abs(t - h.t) <= cfg.ball_swing_s));
  return {
    hits: hits.filter((h, k) => swung[k] || h.size >= cfg.ball_alone_size),
    withSwing: hits.length ? swung.filter(Boolean).length / hits.length : 0,
  };
}

function oneHit(results, cfg) {
  const kept = oneHitAtATime(results.map((r) => r.shots), cfg);
  return results.map((r, k) => ({ ...r, shots: kept[k] }));
}

// pipeline._together: the times, those within `within` of the one kept before
// them left out.
function together(times, within) {
  const out = [];
  for (const t of [...times].sort((a, b) => a - b)) {
    if (!out.length || t - out[out.length - 1] > within) out.push(t);
  }
  return out;
}

// ---------------------------------------------------------------- resampling
// Frames from a camera or a decoded video arrive at uneven times. They are
// put on an even time grid, interpolating only across short gaps.
// frames: [{ t: seconds, pts: Float32Array(2 * 13) | null,
//            world: Float32Array(3 * 13) | null (optional) }] in time order.
export function resample(frames, fps, width, height, t0 = null, t1 = null, maxGapS = 0.25) {
  const start = t0 ?? (frames.length ? frames[0].t : 0);
  const stop = t1 ?? (frames.length ? frames[frames.length - 1].t : 0);
  const n = Math.max(0, Math.floor((stop - start) * fps + 1e-9) + 1);
  const valid = frames.filter((f) => f.pts);
  const seq = emptySequence(n, fps, width, height, valid.some((f) => f.world));
  let j = 0;
  for (let i = 0; i < n; i++) {
    const t = start + i / fps;
    while (j + 1 < valid.length && valid[j + 1].t <= t) j++;
    const a = valid[j];
    const b = valid[j + 1];
    if (!a) continue;
    let w = null;
    if (Math.abs(a.t - t) < 1e-6) w = 0;
    else if (b && a.t <= t && t <= b.t && b.t - a.t <= maxGapS) w = (t - a.t) / (b.t - a.t);
    if (w === null) continue;
    JOINT_NAMES.forEach((name, k) => {
      const ax = a.pts[2 * k];
      const ay = a.pts[2 * k + 1];
      const x = w === 0 ? ax : ax + (b.pts[2 * k] - ax) * w;
      const y = w === 0 ? ay : ay + (b.pts[2 * k + 1] - ay) * w;
      seq.joints[name].x[i] = x;
      seq.joints[name].y[i] = y;
      if (seq.world && a.world && (w === 0 || b.world)) {
        for (const [c, axis] of ['x', 'y', 'z'].entries()) {
          const av = a.world[3 * k + c];
          seq.world[name][axis][i] = w === 0 ? av : av + (b.world[3 * k + c] - av) * w;
        }
      }
    });
  }
  return seq;
}

// pipeline.one_hit_at_a_time: shots[k] is person k's shots; returns them
// without the swings someone else's, this close, was seen hitting the ball
// and they were not.
export function oneHitAtATime(shots, cfg) {
  const hits = shots.flatMap((list, k) => list.filter((s) => s.ball_seen === true).map((s) => [k, s.features.contact_time_s]));
  return shots.map((list, k) => list.filter((s) => s.ball_seen === true
    || !hits.some(([j, t]) => j !== k && Math.abs(t - s.features.contact_time_s) < cfg.one_hit_s)));
}
