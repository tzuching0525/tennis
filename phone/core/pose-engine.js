// Finds everyone on court (up to MAX_PEOPLE) in camera or video frames with
// MediaPipe's pose landmarker, as src/tennis_ai/video.py does: each person is
// followed on a square crop around them (the pose model shrinks the whole
// frame before looking, so a player on the far side of the court is found
// badly or not at all there), and people are found in the first place by
// searching the whole frame and overlapping tiles of two sizes: all of them
// at the start, then a few each frame. PeopleTracker and its helpers are
// pure and compared with the Python ones by tests/test_phone.py.

import { JOINT_NAMES, LANDMARKS, pyRound } from './analysis.js';

export const VISION_VERSION = '1.4.0';
export const VISION_BASE = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${VISION_VERSION}`;
export const MODEL_URLS = {
  lite: 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task',
  full: 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task',
};

// Same values as video.py.
export const MAX_PEOPLE = 4;
export const CROP_SCALE = 2.2;
export const CROP_LIFT = 0.1;
export const CROP_MARGIN = 0.12;
export const FULL_FRAME_SHARE = 0.75;
export const SCAN_SHARES = [0.6, 0.3];
export const SCAN_EVERY = 2;
export const SCAN_PER_FRAME_IDLE = 4;
export const FORGET_AFTER_S = 0.5;
export const RUN_SPEED = 10.0;
export const REFIND_S = 3.0;
export const CONFIRM_FRAMES = 3;
export const SAME_PERSON = 0.5;
export const MAX_JUMP = 3.0;
export const MAX_GROWTH = 2.0;
export const REFIND_SCALE = 2.0;
export const SEARCH_TORSO_MAX = 0.4;
export const FOLLOW_POSES = 2;
const CROP_PIXELS = 512; // crops are scaled to at most this size; the model works at 256

const JOINT_INDEX = JOINT_NAMES.map((n) => LANDMARKS[n]);

// points: 66 numbers, x/y of the 33 landmarks.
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

// video._crop_around: [x0, y0, side], or null when the whole frame does as well.
export function cropAround(points, width, height, current = null) {
  const ext = extent(points);
  if (!ext) return null;
  const [x0, y0, x1, y1] = ext;
  let side = Math.max(x1 - x0, y1 - y0, 1) * CROP_SCALE;
  if (side >= FULL_FRAME_SHARE * Math.max(width, height)) return null;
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
export function searchTiles(width, height, share = SCAN_SHARES[0]) {
  const side = pyRound(share * Math.min(width, height));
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

// People found for less time than this (in all), or for less than this
// share of the time the most seen one was, are left out (video.py).
export const MIN_PERSON_S = 1.0;
export const MIN_PRESENCE = 0.25;

// video._people_on_court: people [{ number, frames, sizes (torso lengths) }],
// dt: seconds a frame. Returns the numbers of those on court, the most seen
// and largest first (the time counts more than the size).
export function peopleOnCourt(people, dt) {
  const most = Math.max(0, ...people.map((q) => q.frames));
  const median = (xs) => xs.slice().sort((a, b) => a - b)[Math.floor(xs.length / 2)];
  return people.filter((q) => q.frames * dt >= MIN_PERSON_S && q.frames >= MIN_PRESENCE * most)
    .map((q) => [q.number, q.frames * Math.sqrt(median(q.sizes))])
    .sort((a, b) => b[1] - a[1] || a[0] - b[0]).map(([number]) => number);
}

// video._joined: the numbers of people the tracker lost and then took for
// someone new: Map later number -> the earlier one's. people: [{ number,
// seen: [[t, torso centre x, y, torso length]] in time order }] of everyone
// it counted. The two were seen together for at most JOIN_OVERLAP_S, the later
// one was first found within JOIN_S of the earlier one's last time, where they
// could have run to, about their size.
export const JOIN_S = REFIND_S;
export const JOIN_OVERLAP_S = 0.2;
export const JOIN_FRAMES = 15;

export function joinedPeople(people) {
  const middle = (xs) => xs.slice().sort((a, b) => a - b)[Math.floor(xs.length / 2)];
  const joined = new Map();
  const groups = []; // [number, last t, x, y, torso lengths]
  const order = people.filter((q) => q.seen.length)
    .sort((a, b) => a.seen[0][0] - b.seen[0][0] || a.number - b.number);
  for (const { number, seen } of order) {
    const [t, x, y] = seen[0];
    const head = Math.max(middle(seen.slice(0, JOIN_FRAMES).map((s) => s[3])), 1);
    let best = null;
    for (const g of groups) {
      const gap = t - g[1];
      if (gap < -JOIN_OVERLAP_S || gap > JOIN_S) continue;
      const tail = Math.max(middle(g[4].slice(-JOIN_FRAMES)), 1);
      const d = Math.hypot(x - g[2], y - g[3]);
      if (!(1 / MAX_GROWTH <= head / tail && head / tail <= MAX_GROWTH)) continue;
      if (d > (MAX_JUMP + RUN_SPEED * Math.max(gap, 0)) * tail) continue;
      if (best === null || d < best[0]) best = [d, g];
    }
    const last = seen[seen.length - 1];
    if (best === null) {
      groups.push([number, last[0], last[1], last[2], seen.map((s) => s[3])]);
      continue;
    }
    const g = best[1];
    joined.set(number, g[0]);
    g[1] = last[0]; g[2] = last[1]; g[3] = last[2];
    g[4].push(...seen.map((s) => s[3]));
  }
  return joined;
}

// The same arithmetic, in the same order, as video.py.
export function torsoSize(p) {
  const dx = (p[22] + p[24]) / 2 - (p[46] + p[48]) / 2; // shoulders 11, 12; hips 23, 24
  const dy = (p[23] + p[25]) / 2 - (p[47] + p[49]) / 2;
  return Math.sqrt(dx * dx + dy * dy);
}

export function torsoCentre(p) {
  return [(p[22] + p[24] + p[46] + p[48]) / 4, (p[23] + p[25] + p[47] + p[49]) / 4];
}

function distance(a, b) {
  const [ax, ay] = torsoCentre(a); const [bx, by] = torsoCentre(b);
  return Math.sqrt((ax - bx) * (ax - bx) + (ay - by) * (ay - by));
}

const samePerson = (a, b, torsos) => distance(a, b) < torsos * Math.max(torsoSize(a), torsoSize(b), 1);
const torsoSeen = (person) => (person.visibility[11] + person.visibility[12] + person.visibility[23] + person.visibility[24]) / 4;

// video._near: could be the same person elapsed seconds later.
function near(points, previous, elapsed = 0) {
  const size = Math.max(torsoSize(points), 1); const prevSize = Math.max(torsoSize(previous), 1);
  return distance(points, previous) <= (MAX_JUMP + RUN_SPEED * elapsed) * prevSize
    && 1 / MAX_GROWTH <= size / prevSize && size / prevSize <= MAX_GROWTH;
}

// video._whole_person
export function wholePerson(person, region) {
  const p = person.points;
  for (const i of [11, 12, 23, 24]) if (!Number.isFinite(p[2 * i]) || !Number.isFinite(p[2 * i + 1])) return false;
  if (torsoSeen(person) < 0.5) return false;
  const shouldersY = (p[23] + p[25]) / 2;
  const hipsY = (p[47] + p[49]) / 2;
  if (hipsY - shouldersY < 0.5 * torsoSize(p)) return false;
  if (!region) return true;
  const [x0, y0, side] = region;
  const [cx, cy] = torsoCentre(p);
  const inside = x0 <= cx && cx <= x0 + side && y0 <= cy && cy <= y0 + side;
  return inside && torsoSize(p) <= SEARCH_TORSO_MAX * side;
}

// video._by_support
function bySupport(people) {
  const groups = [];
  const bySize = people.map((p) => [p, torsoSize(p.points)]).sort((a, b) => b[1] - a[1]).map(([p]) => p);
  for (const person of bySize) {
    const group = groups.find((g) => samePerson(person.points, g[0].points, SAME_PERSON));
    if (group) group.push(person); else groups.push([person]);
  }
  groups.sort((a, b) => (b.length - a.length) || (torsoSize(b[0].points) - torsoSize(a[0].points)));
  return groups.map((g) => g.reduce((best, p) => (torsoSeen(p) > torsoSeen(best) ? p : best)));
}

// video.PeopleTracker: who is on court, frame by frame. A person is
// { points (66), visibility (33), world }; plan() says where to look,
// update() takes what was found there.
export class PeopleTracker {
  constructor(width, height, maxPeople = MAX_PEOPLE) {
    Object.assign(this, { width, height, maxPeople });
    this.regions = [null];
    for (const share of SCAN_SHARES) this.regions.push(...searchTiles(width, height, share));
    this.nextRegion = 0;
    this.frames = 0;
    this.tracks = []; // { number, points, slot, box, lastFound, hits }
    this.numbers = 0;
  }

  followed() { return this.tracks.filter((tr) => tr.slot !== null); }

  confirmed() { return this.tracks.filter((tr) => tr.hits >= CONFIRM_FRAMES).map((tr) => tr.number); }

  // { follow: [[slot, box]], search: [box] }, a box null for the whole frame.
  plan(t, everywhere = false) {
    this.frames++;
    const follow = [];
    for (const tr of this.followed()) {
      tr.box = cropAround(tr.points, this.width, this.height, tr.box);
      follow.push([tr.slot, tr.box]);
    }
    if (everywhere) return { follow, search: [...this.regions] };
    if (follow.length >= this.maxPeople) return { follow, search: [] };
    const search = [];
    for (const tr of this.tracks) {
      if (tr.slot === null && t - tr.lastFound <= REFIND_S) {
        const box = cropAround(tr.points, this.width, this.height);
        if (!box) {
          search.push(null);
        } else {
          const [x0, y0, side] = box;
          const wide = pyRound(REFIND_SCALE * side);
          search.push([x0 + Math.floor((side - wide) / 2), y0 + Math.floor((side - wide) / 2), wide]);
        }
      }
    }
    const n = Math.min(!follow.length ? SCAN_PER_FRAME_IDLE : this.frames % SCAN_EVERY === 0 ? 1 : 0, this.regions.length);
    for (let k = 0; k < n; k++) search.push(this.regions[(this.nextRegion + k) % this.regions.length]);
    this.nextRegion = (this.nextRegion + n) % this.regions.length;
    return { follow, search };
  }

  // followed: Map slot -> people its crop gave; found: [{ region, person }]
  // from the search. Returns [[number, person]] of everyone in this frame.
  update(t, followed, found) {
    const out = new Map();
    // video.py: the nearest pairs of a person followed and someone in their crop first.
    const pairs = [];
    for (const tr of this.followed()) {
      for (const person of followed.get(tr.slot) || []) {
        if (near(person.points, tr.points)) pairs.push([distance(person.points, tr.points), tr.number, tr, person]);
      }
    }
    pairs.sort((a, b) => (a[0] - b[0]) || (a[1] - b[1]));
    const taken = [];
    for (const [, number, tr, person] of pairs) {
      if (out.has(number) || taken.some((q) => samePerson(person.points, q, SAME_PERSON))) continue;
      taken.push(person.points);
      tr.points = person.points; tr.lastFound = t; tr.hits++;
      out.set(number, person);
    }
    for (const person of bySupport(found.filter((f) => wholePerson(f.person, f.region)).map((f) => f.person))) {
      const points = person.points;
      if (this.followed().some((tr) => samePerson(points, tr.points, SAME_PERSON))) continue;
      const used = new Set(this.followed().map((tr) => tr.slot));
      const free = [];
      for (let s = 0; s < this.maxPeople; s++) if (!used.has(s)) free.push(s);
      if (!free.length) break;
      let tr = null; let best = Infinity;
      for (const lost of this.tracks) {
        if (lost.slot !== null || lost.hits < CONFIRM_FRAMES || !near(points, lost.points, t - lost.lastFound)) continue;
        const d = distance(points, lost.points);
        if (d < best) { tr = lost; best = d; }
      }
      if (tr) {
        Object.assign(tr, { slot: free[0], points, lastFound: t, box: null });
      } else {
        this.numbers++;
        tr = { number: this.numbers, points, slot: free[0], box: null, lastFound: t, hits: 1 };
        this.tracks.push(tr);
      }
      out.set(tr.number, person);
    }
    for (const tr of this.followed()) if (t - tr.lastFound > FORGET_AFTER_S) tr.slot = null;
    this.tracks = this.tracks.filter((tr) => tr.slot !== null || tr.hits >= CONFIRM_FRAMES);
    return [...out.entries()].sort((a, b) => a[0] - b[0]);
  }

  // Follow these people from time t on: [{ number, points }] (where they
  // were just before a jump in the video). Numbers are kept.
  seed(people, t) {
    const known = new Map(this.tracks.map((tr) => [tr.number, tr]));
    for (const tr of this.tracks) tr.slot = null;
    people.slice(0, this.maxPeople).forEach((p, slot) => {
      const tr = known.get(p.number);
      if (tr) Object.assign(tr, { slot, points: p.points, lastFound: t, box: null });
    });
  }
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
  static async create({ model = 'full', onStatus = () => {} } = {}) {
    onStatus('載入姿勢模型…');
    const { FilesetResolver, PoseLandmarker } = await import(`${VISION_BASE}/vision_bundle.mjs`);
    const fileset = await FilesetResolver.forVisionTasks(`${VISION_BASE}/wasm`);
    let delegate = 'GPU';
    const make = async (runningMode, numPoses) => {
      const options = (d) => ({
        baseOptions: { modelAssetPath: MODEL_URLS[model], delegate: d },
        runningMode, numPoses,
      });
      try {
        return await PoseLandmarker.createFromOptions(fileset, options(delegate));
      } catch (err) {
        if (delegate !== 'GPU') throw err;
        delegate = 'CPU'; // no WebGL: slower, but it works
        return PoseLandmarker.createFromOptions(fileset, options(delegate));
      }
    };
    // One follower per person (VIDEO mode smooths over time, so each keeps
    // to one crop), and one finder for the search.
    const followers = [];
    for (let k = 0; k < MAX_PEOPLE; k++) followers.push(await make('VIDEO', FOLLOW_POSES));
    const finder = await make('IMAGE', MAX_PEOPLE);
    onStatus('');
    return new PoseEngine(followers, finder, delegate, model);
  }

  constructor(followers, finder, delegate, model) {
    Object.assign(this, { followers, finder, delegate, model });
    this.canvas = document.createElement('canvas');
    this.ctx = this.canvas.getContext('2d', { willReadFrequently: false });
    this.stamp = 0; // VIDEO mode wants strictly increasing timestamps, also across sessions
    this.reset();
  }

  // Forget everyone (a new video or a new camera session): the next frame is
  // searched all over.
  reset() {
    this.tracker = null;
    this.lastT = null;
    this.stats = { frames: 0, follow: 0, followMs: 0, search: 0, searchMs: 0 };
  }

  // How many people are followed now.
  get count() { return this.tracker ? this.tracker.followed().length : 0; }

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

  // Runs every model once on the frame: the first run on the GPU compiles
  // its shaders and can take seconds.
  warmUp(source, width, height) {
    this.width = width; this.height = height;
    const box = [0, 0, Math.min(width, height)];
    for (const f of this.followers) { this.stamp += 33; f.detectForVideo(this.cut(source, box), this.stamp); }
    this.finder.detect(this.cut(source, box));
  }

  // One frame. source: a <video>, <canvas> or ImageBitmap of width x height
  // pixels; t: its time in seconds. Returns everyone found in it:
  // [{ number, joints: Float32Array(26) pixels, points, visibility, world, crop }].
  // search: false to only follow those followed already (no one new).
  detect(source, width, height, t, { search: searching = true } = {}) {
    this.width = width; this.height = height;
    const step = this.lastT === null ? 33 : Math.max(1, Math.round((t - this.lastT) * 1000));
    this.stamp += step;
    this.lastT = t;
    const first = !this.tracker || this.tracker.width !== width || this.tracker.height !== height;
    if (first) this.tracker = new PeopleTracker(width, height);
    const plan = this.tracker.plan(t, first);
    const follow = plan.follow;
    const search = searching || first ? plan.search : [];
    const followed = new Map();
    const crops = new Map();
    const st = this.stats;
    let clock = performance.now();
    for (const [slot, box] of follow) {
      const result = this.followers[slot].detectForVideo(box ? this.cut(source, box) : source, this.stamp);
      followed.set(slot, box ? people(result, box[0], box[1], box[2], box[2]) : people(result, 0, 0, width, height));
      crops.set(slot, box);
    }
    st.frames++; st.follow += follow.length; st.followMs += performance.now() - clock;
    clock = performance.now();
    const found = [];
    for (const region of search) {
      const got = region
        ? people(this.finder.detect(this.cut(source, region)), region[0], region[1], region[2], region[2])
        : people(this.finder.detect(source), 0, 0, width, height);
      for (const person of got) found.push({ region, person });
    }
    st.search += search.length; st.searchMs += performance.now() - clock;
    const slotOf = new Map(this.tracker.followed().map((tr) => [tr.number, tr.slot]));
    return this.tracker.update(t, followed, found).map(([number, p]) => ({
      number, ...p, joints: jointsOf(p.points), crop: crops.get(slotOf.get(number)) || null,
    }));
  }

  // After a jump in the video: follow these people ([{ number, points }],
  // where they were in the frame before) instead of searching all over.
  seed(people, t) {
    if (!this.tracker) return;
    this.tracker.seed(people, t);
    this.lastT = null;
  }

  close() {
    for (const m of [...this.followers, this.finder]) m.close();
  }
}
