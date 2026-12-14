// Finds the player's pose in camera or video frames with MediaPipe's pose
// landmarker, as src/tennis_ai/video.py does: a player who looks small is
// followed on a zoomed-in square crop, and found in the first place by
// searching overlapping tiles. The pure helpers (cropAround, searchTiles,
// pickPlayer) are compared with the Python ones by tests/test_phone.py.

import { JOINT_NAMES, LANDMARKS, pyRound } from './analysis.js';

export const VISION_VERSION = '1.4.0';
export const VISION_BASE = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${VISION_VERSION}`;
export const MODEL_URLS = {
  lite: 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task',
  full: 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task',
};

// Same values as video.py.
export const CROP_SCALE = 2.2;
export const CROP_LIFT = 0.1;
export const CROP_MARGIN = 0.12;
export const FULL_FRAME_SHARE = 0.75;
export const TILE_SHARE = 0.6;
export const SEARCH_EVERY_S = 0.5;
export const FORGET_AFTER_S = 0.5;
const CROP_PIXELS = 512; // crops are scaled to at most this size; the model works at 256

const TORSO = [11, 12, 23, 24];
const JOINT_INDEX = JOINT_NAMES.map((n) => LANDMARKS[n]);

// points: Float32Array(66), x/y of the 33 landmarks.
export function extent(points) {
  let x0 = Infinity; let y0 = Infinity; let x1 = -Infinity; let y1 = -Infinity; let count = 0;
  for (let i = 0; i < points.length / 2; i++) {
    const x = points[2 * i]; const y = points[2 * i + 1];
    if (!Number.isFinite(x) || !Number.isFinite(y)) continue;
    count++;
    x0 = Math.min(x0, x); y0 = Math.min(y0, y); x1 = Math.max(x1, x); y1 = Math.max(y1, y);
  }
  return count < 4 ? null : [x0, y0, x1, y1];
}

// video._crop_around: [x0, y0, side] or null when the full frame does as well.
export function cropAround(points, width, height, current = null) {
  const ext = extent(points);
  if (!ext) return null;
  const [x0, y0, x1, y1] = ext;
  let side = Math.max(x1 - x0, y1 - y0, 1) * CROP_SCALE;
  if (side >= FULL_FRAME_SHARE * Math.min(width, height)) return null;
  side = Math.max(side, 64);
  if (current) {
    const [cx, cy, cs] = current;
    const m = CROP_MARGIN * cs;
    const inside = cx + m <= x0 && x1 <= cx + cs - m && cy + m <= y0 && y1 <= cy + cs - m;
    if (inside && side / cs > 0.75 && side / cs < 1.33) return current;
  }
  const centreY = (y0 + y1) / 2 - CROP_LIFT * side;
  return [pyRound((x0 + x1 - side) / 2), pyRound(centreY - side / 2), pyRound(side)];
}

// video._search_tiles
export function searchTiles(width, height) {
  const side = pyRound(TILE_SHARE * Math.min(width, height));
  const starts = (length) => {
    const out = [];
    const step = Math.max(Math.floor(side / 2), 1);
    for (let s = 0; s <= Math.max(length - side, 0); s += step) out.push(s);
    if (out[out.length - 1] < length - side) out.push(length - side);
    return out;
  };
  const tiles = [];
  for (const y of starts(height)) for (const x of starts(width)) tiles.push([x, y, side]);
  return tiles;
}

function torsoCentre(p) {
  let x = 0; let y = 0;
  for (const i of TORSO) { x += p[2 * i]; y += p[2 * i + 1]; }
  return [x / 4, y / 4];
}

function torsoSize(p) {
  const sx = (p[22] + p[24]) / 2; const sy = (p[23] + p[25]) / 2; // shoulders 11, 12
  const hx = (p[46] + p[48]) / 2; const hy = (p[47] + p[49]) / 2; // hips 23, 24
  return Math.hypot(sx - hx, sy - hy);
}

// video._pick_player: the person nearest the last position (or nobody if all
// are far away), else the largest one.
export function pickPlayer(candidates, previous) {
  if (!candidates.length) return null;
  if (!previous) {
    return candidates.reduce((a, b) => (torsoSize(b.points) > torsoSize(a.points) ? b : a));
  }
  const [px, py] = torsoCentre(previous);
  let best = null; let bestDist = Infinity;
  for (const c of candidates) {
    const [x, y] = torsoCentre(c.points);
    const d = Math.hypot(x - px, y - py);
    if (d < bestDist) { best = c; bestDist = d; }
  }
  return bestDist <= 3 * Math.max(torsoSize(previous), 1) ? best : null;
}

function people(result, x0, y0, sx, sy) {
  return (result.landmarks || []).map((person, k) => {
    const points = new Float32Array(66);
    const visibility = new Float32Array(33);
    person.forEach((lm, i) => {
      points[2 * i] = x0 + lm.x * sx;
      points[2 * i + 1] = y0 + lm.y * sy;
      visibility[i] = lm.visibility ?? 0;
    });
    const w = result.worldLandmarks && result.worldLandmarks[k];
    let world = null;
    if (w) {
      world = new Float32Array(3 * JOINT_INDEX.length);
      JOINT_INDEX.forEach((i, j) => { world[3 * j] = w[i].x; world[3 * j + 1] = w[i].y; world[3 * j + 2] = w[i].z; });
    }
    return { points, visibility, world };
  });
}

// The 13 analysed joints, x/y interleaved, in JOINT_NAMES order.
export function jointsOf(points) {
  const out = new Float32Array(2 * JOINT_INDEX.length);
  JOINT_INDEX.forEach((i, j) => { out[2 * j] = points[2 * i]; out[2 * j + 1] = points[2 * i + 1]; });
  return out;
}

export class PoseEngine {
  // model: 'lite' (faster) or 'full' (more accurate, the Python default).
  static async create({ model = 'full', maxPeople = 2, onStatus = () => {} } = {}) {
    onStatus('載入姿勢模型…');
    const { FilesetResolver, PoseLandmarker } = await import(`${VISION_BASE}/vision_bundle.mjs`);
    const fileset = await FilesetResolver.forVisionTasks(`${VISION_BASE}/wasm`);
    let delegate = 'GPU';
    const make = async (runningMode) => {
      const options = (d) => ({
        baseOptions: { modelAssetPath: MODEL_URLS[model], delegate: d },
        runningMode, numPoses: maxPeople,
      });
      try {
        return await PoseLandmarker.createFromOptions(fileset, options(delegate));
      } catch (err) {
        if (delegate !== 'GPU') throw err;
        delegate = 'CPU'; // no WebGL: slower, but it works
        return PoseLandmarker.createFromOptions(fileset, options(delegate));
      }
    };
    const tracker = await make('VIDEO');
    const cropTracker = await make('VIDEO');
    const finder = await make('IMAGE');
    onStatus('');
    return new PoseEngine(tracker, cropTracker, finder, delegate, model);
  }

  constructor(tracker, cropTracker, finder, delegate, model) {
    Object.assign(this, { tracker, cropTracker, finder, delegate, model });
    this.canvas = document.createElement('canvas');
    this.ctx = this.canvas.getContext('2d', { willReadFrequently: false });
    this.stamp = 0; // VIDEO mode wants strictly increasing timestamps, also across sessions
    this.reset();
  }

  // Forget the player (a new video or a new camera session).
  reset() {
    this.previous = null;
    this.crop = null;
    this.lastFound = -Infinity;
    this.lastSearch = -Infinity;
    this.lastT = null;
  }

  cut(source, box) {
    const [x0, y0, side] = box;
    const size = Math.min(side, CROP_PIXELS);
    const k = size / side;
    if (this.canvas.width !== size) { this.canvas.width = size; this.canvas.height = size; }
    const ctx = this.ctx;
    ctx.fillStyle = '#000';
    ctx.fillRect(0, 0, size, size);
    const w = this.width; const h = this.height;
    const ax0 = Math.max(x0, 0); const ay0 = Math.max(y0, 0);
    const ax1 = Math.min(x0 + side, w); const ay1 = Math.min(y0 + side, h);
    if (ax1 > ax0 && ay1 > ay0) {
      ctx.drawImage(source, ax0, ay0, ax1 - ax0, ay1 - ay0, (ax0 - x0) * k, (ay0 - y0) * k, (ax1 - ax0) * k, (ay1 - ay0) * k);
    }
    return this.canvas;
  }

  // One frame. source: a <video>, <canvas> or ImageBitmap of width x height
  // pixels; t: its time in seconds. Returns null when no player was found,
  // else { joints: Float32Array(26) pixels, points, visibility, world, crop }.
  detect(source, width, height, t) {
    this.width = width; this.height = height;
    const step = this.lastT === null ? 33 : Math.max(1, Math.round((t - this.lastT) * 1000));
    this.stamp += step;
    this.lastT = t;
    if (this.previous && t - this.lastFound > FORGET_AFTER_S) { this.previous = null; this.crop = null; }

    this.crop = this.previous ? cropAround(this.previous, width, height, this.crop) : null;
    let found = [];
    if (this.crop) {
      const [x0, y0, side] = this.crop;
      found = people(this.cropTracker.detectForVideo(this.cut(source, this.crop), this.stamp), x0, y0, side, side);
    }
    if (!found.length) found = people(this.tracker.detectForVideo(source, this.stamp), 0, 0, width, height);
    if (!found.length && !this.previous && t - this.lastSearch >= SEARCH_EVERY_S) {
      this.lastSearch = t;
      for (const tile of searchTiles(width, height)) {
        const [x0, y0, side] = tile;
        found.push(...people(this.finder.detect(this.cut(source, tile)), x0, y0, side, side));
      }
    }
    const picked = pickPlayer(found, this.previous);
    if (!picked) return null;
    this.previous = picked.points;
    this.lastFound = t;
    return { ...picked, joints: jointsOf(picked.points), crop: this.crop };
  }

  close() {
    for (const m of [this.tracker, this.cropTracker, this.finder]) m.close();
  }
}
