// The tennis court in a picture: a port of find_court in
// src/tennis_ai/court.py (see there for how it works). Keep the two in step:
// tests/test_phone.py runs both on the same pictures.
//
// A picture is { data: RGBA bytes, width, height }, as getImageData gives.
// Court coordinates are metres: the origin at the centre of the net, x across
// (positive to the right as seen from the near baseline), y along the court,
// negative on the near (camera) side. A homography is 9 numbers, row by row,
// from court metres to picture pixels.

export const HALF_LENGTH = 11.885;
export const SINGLES_HALF_WIDTH = 4.115;
export const DOUBLES_HALF_WIDTH = 5.485;
export const SERVICE_LINE = 6.40;

const L = HALF_LENGTH;
const S = SINGLES_HALF_WIDTH;
const D = DOUBLES_HALF_WIDTH;
const V = SERVICE_LINE;

// The lines across the court, from the top of the picture: far baseline, far
// service line, near service line, near baseline ([x from, x to, y]).
const ACROSS = [[-D, D, L], [-S, S, V], [-S, S, -V], [-D, D, -L]];
// The lines along it, from the left: doubles and singles sidelines, the centre
// service line, singles and doubles sidelines ([x, y from, y to]).
const ALONG = [[-D, L, -L], [-S, L, -L], [0, V, -V], [S, L, -L], [D, L, -L]];
// All nine, as [[x, y], [x, y]].
export const LINES = [
  ...ACROSS.map(([x0, x1, y]) => [[x0, y], [x1, y]]),
  ...ALONG.map(([x, y0, y1]) => [[x, y0], [x, y1]]),
];
const CORNERS = [[-D, L], [D, L], [D, -L], [-D, -L]];
// The top of the net (metres, z up): from a post (0.914 m outside the doubles
// sidelines, 1.07 m high) to the centre (0.914 m) and on to the other.
const POST = D + 0.914;
const NET = [[[-POST, 0, 1.07], [0, 0, 0.914]], [[0, 0, 0.914], [POST, 0, 1.07]]];

export const WORK_PX = 960; // the picture's long side, at most
const COLOURS_FROM = 0.4; // the court's colours: counted below this share of the height
const COLOUR_SHARE = 0.08; // of the pixels there, at least
const GRID = 160; // cells along the long side, for the court's region
const MIN_RISE = 10; // a line pixel: each channel brighter than both sides by this
const HOUGH_THETAS = 360;
const HOUGH_PEAKS = 40;
const MIN_VOTES = 0.05; // of the long side
const NEAR_PX = 2.0; // pixels of a line, around it
const RUN_GAP = 8; // pixels missing in a line's run, at most
const MIN_RUN = 0.08; // of the long side
const SAME_SIN = Math.sin((2.5 * Math.PI) / 180);
const SAME_PX = 5;
const MAX_LINES = 16;
const MAX_FAMILY = 10; // lines tried as the lines across, and as those along
const FLAT_DEG = 30;
const PAIR_DEG = 20;
const STEEPER_DEG = 4;
const SAMPLE_PX = 3.0;
// A line in front of the near baseline (metres beyond it, within the doubles
// sidelines and this much more): the court is further down the picture.
const BEYOND_M = 1.0;
const MIN_AREA = 0.05; // of the picture: the court's, at least
// The camera the court implies: its focal length (share of the long side),
// how far from square its directions may be.
const FOCAL = [0.25, 4];
const MAX_COS = 0.25;
const MAX_RATIO = 1.25;
// A court found: its score (supported minus unsupported pixels of its lines)
// at least this share of the long side, and at least MIN_ACROSS of its lines
// across and MIN_ALONG of those along seen (SEEN_SHARE of their pixels in the
// picture on lines, at least SEEN_PX of them).
export const MIN_SCORE = 0.5;
const MIN_ACROSS = 2;
const MIN_ALONG = 3;
const SEEN_SHARE = 0.6;
const SEEN_PX = 8;

const floorHalf = (x) => Math.floor(x + 0.5);

// --- The picture ---------------------------------------------------------------

// court._shrink: the picture's colour planes, its long side at most WORK_PX
// (each pixel the rounded mean of the pixels it covers).
export function shrink(img, most = WORK_PX) {
  const { data, width, height } = img;
  const k = Math.min(1, most / Math.max(width, height));
  const w = k < 1 ? Math.max(1, floorHalf(width * k)) : width;
  const h = k < 1 ? Math.max(1, floorHalf(height * k)) : height;
  const planes = [new Uint8Array(w * h), new Uint8Array(w * h), new Uint8Array(w * h)];
  if (w === width && h === height) {
    for (let i = 0; i < w * h; i++) {
      planes[0][i] = data[4 * i]; planes[1][i] = data[4 * i + 1]; planes[2][i] = data[4 * i + 2];
    }
    return { planes, w, h, sx: 1, sy: 1 };
  }
  const col = new Int32Array(width);
  const xs = new Int32Array(w + 1);
  for (let j = 0; j <= w; j++) xs[j] = Math.floor((j * width) / w);
  for (let j = 0; j < w; j++) for (let x = xs[j]; x < xs[j + 1]; x++) col[x] = j;
  const sums = [new Float64Array(w), new Float64Array(w), new Float64Array(w)];
  for (let i = 0; i < h; i++) {
    const y0 = Math.floor((i * height) / h);
    const y1 = Math.floor(((i + 1) * height) / h);
    for (const s of sums) s.fill(0);
    for (let y = y0; y < y1; y++) {
      let p = 4 * y * width;
      for (let x = 0; x < width; x++, p += 4) {
        const j = col[x];
        sums[0][j] += data[p]; sums[1][j] += data[p + 1]; sums[2][j] += data[p + 2];
      }
    }
    for (let j = 0; j < w; j++) {
      const n = (xs[j + 1] - xs[j]) * (y1 - y0);
      for (let c = 0; c < 3; c++) planes[c][i * w + j] = Math.floor((2 * sums[c][j] + n) / (2 * n));
    }
  }
  return { planes, w, h, sx: w / width, sy: h / height };
}

// --- Where the court is ---------------------------------------------------------

// court._court_region: where the court is: the convex hull of the largest patch
// of the court's colours (the two commonest colours of the lower part of the
// picture, not dark ones), on a coarse grid; as a mask of the picture.
export function courtRegion(planes, w, h) {
  const n = w * h;
  const [R, G, B] = planes;
  const code = new Uint16Array(n);
  for (let i = 0; i < n; i++) code[i] = ((R[i] >> 5) << 6) | ((G[i] >> 5) << 3) | (B[i] >> 5);
  const from = Math.floor(COLOURS_FROM * h) * w;
  const counts = new Float64Array(512);
  for (let i = from; i < n; i++) counts[code[i]]++;
  for (let b = 0; b < 512; b++) if (Math.max(b >> 6, (b >> 3) & 7, b & 7) < 2) counts[b] = 0;
  const order = [...counts.keys()].sort((a, b) => counts[b] - counts[a] || a - b);
  const top = order.slice(0, 2).filter((b) => counts[b] >= COLOUR_SHARE * (n - from));
  const near = new Uint8Array(n);
  for (const b of top) {
    const cr = b >> 6; const cg = (b >> 3) & 7; const cb = b & 7;
    for (let i = 0; i < n; i++) {
      const c = code[i];
      if (Math.abs((c >> 6) - cr) <= 1 && Math.abs(((c >> 3) & 7) - cg) <= 1 && Math.abs((c & 7) - cb) <= 1) near[i] = 1;
    }
  }
  // The grid: cells mostly of the court's colours, closed.
  const cell = Math.max(4, floorHalf(Math.max(w, h) / GRID));
  const gw = Math.floor(w / cell); const gh = Math.floor(h / cell);
  let g = new Uint8Array(gw * gh);
  for (let ci = 0; ci < gh; ci++) {
    for (let cj = 0; cj < gw; cj++) {
      let k = 0;
      for (let y = ci * cell; y < (ci + 1) * cell; y++) for (let x = cj * cell; x < (cj + 1) * cell; x++) k += near[y * w + x];
      g[ci * gw + cj] = 2 * k > cell * cell ? 1 : 0;
    }
  }
  g = morph(morph(g, gw, gh, true), gw, gh, false);
  // Its largest patch (4-connected; the first one found of the largest).
  const label = new Int32Array(gw * gh).fill(-1);
  let best = [];
  for (let s = 0; s < gw * gh; s++) {
    if (!g[s] || label[s] >= 0) continue;
    const patch = [s];
    label[s] = s;
    for (let k = 0; k < patch.length; k++) {
      const p = patch[k]; const pi = Math.floor(p / gw); const pj = p % gw;
      for (const [di, dj] of [[-1, 0], [1, 0], [0, -1], [0, 1]]) {
        const qi = pi + di; const qj = pj + dj;
        if (qi < 0 || qi >= gh || qj < 0 || qj >= gw) continue;
        const q = qi * gw + qj;
        if (g[q] && label[q] < 0) { label[q] = s; patch.push(q); }
      }
    }
    if (patch.length > best.length) best = patch;
  }
  const region = new Uint8Array(n);
  if (!best.length) return region.fill(1);
  let inGrid = new Uint8Array(gw * gh);
  const hull = convexHull(best.map((p) => [p % gw, Math.floor(p / gw)]));
  if (hull.length < 3) {
    for (const p of best) inGrid[p] = 1;
  } else {
    for (let ci = 0; ci < gh; ci++) for (let cj = 0; cj < gw; cj++) if (inside(hull, cj, ci)) inGrid[ci * gw + cj] = 1;
  }
  inGrid = morph(inGrid, gw, gh, true);
  for (let y = 0; y < h; y++) {
    const ci = Math.min(gh - 1, Math.floor(y / cell));
    for (let x = 0; x < w; x++) region[y * w + x] = inGrid[ci * gw + Math.min(gw - 1, Math.floor(x / cell))];
  }
  return region;
}

// 3 x 3 dilation (grow) or erosion of a 0/1 grid (outside it ignored).
function morph(g, gw, gh, grow) {
  const out = new Uint8Array(gw * gh);
  for (let i = 0; i < gh; i++) {
    for (let j = 0; j < gw; j++) {
      let v = grow ? 0 : 1;
      for (let di = -1; di <= 1; di++) {
        for (let dj = -1; dj <= 1; dj++) {
          const a = i + di; const b = j + dj;
          if (a < 0 || a >= gh || b < 0 || b >= gw) continue;
          if (grow) v |= g[a * gw + b]; else v &= g[a * gw + b];
        }
      }
      out[i * gw + j] = v;
    }
  }
  return out;
}

// The convex hull of integer points (monotone chain, without collinear points).
function convexHull(points) {
  const pts = points.slice().sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  if (pts.length < 3) return pts;
  const cross = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const lower = [];
  for (const p of pts) {
    while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], p) <= 0) lower.pop();
    lower.push(p);
  }
  const upper = [];
  for (let k = pts.length - 1; k >= 0; k--) {
    const p = pts[k];
    while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], p) <= 0) upper.pop();
    upper.push(p);
  }
  return lower.slice(0, -1).concat(upper.slice(0, -1));
}

function inside(hull, x, y) {
  for (let k = 0; k < hull.length; k++) {
    const a = hull[k]; const b = hull[(k + 1) % hull.length];
    if ((b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0]) < 0) return false;
  }
  return true;
}

// --- The lines ---------------------------------------------------------------------

// court.line_pixels: the pixels of thin white lines on the court: each colour
// channel brighter than the pixels TAU away on both sides (across or down), by
// about as much (white, not a coloured thing), the two sides alike.
export function linePixels(planes, w, h, region) {
  const tau = Math.min(6, Math.max(2, floorHalf(Math.max(w, h) / 240)));
  const [R, G, B] = planes;
  const lum = (i) => (2 * R[i] + 5 * G[i] + B[i]) >> 3;
  const mask = new Uint8Array(w * h);
  const white = (i, a, b) => {
    const r = R[i] - Math.max(R[a], R[b]);
    const g = G[i] - Math.max(G[a], G[b]);
    const bl = B[i] - Math.max(B[a], B[b]);
    const lo = Math.min(r, g, bl); const hi = Math.max(r, g, bl);
    if (lo < MIN_RISE || 20 * lo < 9 * hi) return false;
    const la = lum(a); const lb = lum(b);
    const lr = lum(i) - Math.max(la, lb);
    return 5 * Math.abs(la - lb) < 3 * lr + 20;
  };
  for (let y = 0; y < h; y++) {
    const up = Math.max(0, y - tau) * w; const down = Math.min(h - 1, y + tau) * w;
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      if (!region[i]) continue;
      if (white(i, y * w + Math.max(0, x - tau), y * w + Math.min(w - 1, x + tau)) || white(i, up + x, down + x)) mask[i] = 1;
    }
  }
  return mask;
}

// court._hough: the strongest lines of the mask, [theta, rho, votes]
// (x cos theta + y sin theta = rho), each with its neighbours put out.
function hough(xs, ys, w, h) {
  const diag = Math.ceil(Math.hypot(w, h));
  const nr = 2 * diag + 1;
  const cos = new Float64Array(HOUGH_THETAS); const sin = new Float64Array(HOUGH_THETAS);
  for (let k = 0; k < HOUGH_THETAS; k++) { cos[k] = Math.cos((k * Math.PI) / HOUGH_THETAS); sin[k] = Math.sin((k * Math.PI) / HOUGH_THETAS); }
  const acc = new Int32Array(HOUGH_THETAS * nr);
  for (let p = 0; p < xs.length; p++) {
    const x = xs[p]; const y = ys[p];
    for (let k = 0; k < HOUGH_THETAS; k++) acc[k * nr + floorHalf(x * cos[k] + y * sin[k]) + diag]++;
  }
  const work = new Int32Array(HOUGH_THETAS * nr);
  for (let k = 0; k < HOUGH_THETAS; k++) {
    const o = k * nr;
    for (let r = 0; r < nr; r++) work[o + r] = acc[o + r] + (r > 0 ? acc[o + r - 1] : 0) + (r < nr - 1 ? acc[o + r + 1] : 0);
  }
  const out = [];
  for (let n = 0; n < HOUGH_PEAKS; n++) {
    let at = 0;
    for (let i = 1; i < work.length; i++) if (work[i] > work[at]) at = i;
    const v = work[at];
    if (v < MIN_VOTES * Math.max(w, h)) break;
    const k = Math.floor(at / nr); const r = at % nr;
    out.push([(k * Math.PI) / HOUGH_THETAS, r - diag, v]);
    for (let kk = k - 4; kk <= k + 4; kk++) {
      const rr = kk >= 0 && kk < HOUGH_THETAS ? r : 2 * diag - r;
      const row = ((kk % HOUGH_THETAS) + HOUGH_THETAS) % HOUGH_THETAS;
      for (let q = Math.max(0, rr - 6); q <= Math.min(nr - 1, rr + 6); q++) work[row * nr + q] = 0;
    }
  }
  return out;
}

// court._refit: the line through the mask pixels within NEAR_PX of (theta,
// rho) (least squares, across the line), and its longest run of pixels (gaps
// of at most RUN_GAP) as [length, from, to] along it; null if too few.
function refit(xs, ys, theta, rho) {
  const c = Math.cos(theta); const s = Math.sin(theta);
  const px = []; const py = [];
  for (let p = 0; p < xs.length; p++) {
    if (Math.abs(xs[p] * c + ys[p] * s - rho) <= NEAR_PX) { px.push(xs[p]); py.push(ys[p]); }
  }
  const n = px.length;
  if (n < 10) return null;
  let mx = 0; let my = 0;
  for (let i = 0; i < n; i++) { mx += px[i]; my += py[i]; }
  mx /= n; my /= n;
  let sxx = 0; let sxy = 0; let syy = 0;
  for (let i = 0; i < n; i++) {
    const dx = px[i] - mx; const dy = py[i] - my;
    sxx += dx * dx; sxy += dx * dy; syy += dy * dy;
  }
  const phi = 0.5 * Math.atan2(2 * sxy, sxx - syy);
  let nx = -Math.sin(phi); let ny = Math.cos(phi);
  if (ny < 0 || (ny === 0 && nx < 0)) { nx = -nx; ny = -ny; }
  const t2 = Math.atan2(ny, nx) % Math.PI;
  const c2 = Math.cos(t2); const s2 = Math.sin(t2);
  const r2 = mx * c2 + my * s2;
  const along = [...new Set(px.map((x, i) => floorHalf(-x * s2 + py[i] * c2)))].sort((a, b) => a - b);
  let run = [0, 0, 0]; let start = along[0];
  for (let i = 0; i + 1 < along.length; i++) {
    if (along[i + 1] - along[i] > RUN_GAP) {
      if (along[i] - start > run[0]) run = [along[i] - start, start, along[i]];
      start = along[i + 1];
    }
  }
  const last = along[along.length - 1];
  if (last - start > run[0]) run = [last - start, start, last];
  return { theta: t2, rho: r2, run };
}

// court._lines: the court's line candidates in the mask, longest first, each
// once: { theta, rho, run }.
function linesOf(mask, w, h) {
  const xs = []; const ys = [];
  for (let i = 0; i < w * h; i++) if (mask[i]) { xs.push(i % w); ys.push(Math.floor(i / w)); }
  const found = [];
  for (const [theta, rho] of hough(xs, ys, w, h)) {
    let f = refit(xs, ys, theta, rho);
    if (!f) continue;
    for (let k = 0; k < 2; k++) f = refit(xs, ys, f.theta, f.rho) || f;
    const [run, lo, hi] = f.run;
    if (run < MIN_RUN * Math.max(w, h)) continue;
    const mid = (lo + hi) / 2;
    found.push({
      theta: f.theta, rho: f.rho, run,
      mx: f.rho * Math.cos(f.theta) - mid * Math.sin(f.theta),
      my: f.rho * Math.sin(f.theta) + mid * Math.cos(f.theta),
    });
  }
  found.sort((a, b) => b.run - a.run);
  const kept = [];
  for (const l of found) {
    const same = kept.some((m) => Math.abs(Math.sin(l.theta - m.theta)) < SAME_SIN
      && Math.abs(l.mx * Math.cos(m.theta) + l.my * Math.sin(m.theta) - m.rho) < SAME_PX);
    if (!same) kept.push(l);
  }
  return kept.slice(0, MAX_LINES);
}

// --- The court's homography -------------------------------------------------------

// Where two lines cross ([x, y]), or null if (nearly) parallel.
function cross(a, b) {
  const c1 = Math.cos(a.theta); const s1 = Math.sin(a.theta);
  const c2 = Math.cos(b.theta); const s2 = Math.sin(b.theta);
  const det = c1 * s2 - s1 * c2;
  if (Math.abs(det) < 1e-3) return null;
  return [(a.rho * s2 - s1 * b.rho) / det, (c1 * b.rho - a.rho * c2) / det];
}

// The homography taking four points to four (h33 = 1), or null.
export function homography(src, dst) {
  const a = [];
  for (let k = 0; k < 4; k++) {
    const [x, y] = src[k]; const [u, v] = dst[k];
    a.push([x, y, 1, 0, 0, 0, -u * x, -u * y, u]);
    a.push([0, 0, 0, x, y, 1, -v * x, -v * y, v]);
  }
  for (let c = 0; c < 8; c++) {
    let p = c;
    for (let r = c + 1; r < 8; r++) if (Math.abs(a[r][c]) > Math.abs(a[p][c])) p = r;
    if (Math.abs(a[p][c]) < 1e-12) return null;
    [a[c], a[p]] = [a[p], a[c]];
    for (let r = c + 1; r < 8; r++) {
      const f = a[r][c] / a[c][c];
      for (let k = c; k < 9; k++) a[r][k] -= f * a[c][k];
    }
  }
  const x = new Array(8);
  for (let r = 7; r >= 0; r--) {
    let s = a[r][8];
    for (let k = r + 1; k < 8; k++) s -= a[r][k] * x[k];
    x[r] = s / a[r][r];
  }
  return [...x, 1];
}

// A point through a homography ([x, y]).
export function project(H, x, y) {
  const d = H[6] * x + H[7] * y + H[8];
  return [(H[0] * x + H[1] * y + H[2]) / d, (H[3] * x + H[4] * y + H[5]) / d];
}

// The inverse homography (picture to court).
export function invert(H) {
  const [a, b, c, d, e, f, g, h, i] = H;
  const A = e * i - f * h; const B = -(d * i - f * g); const C = d * h - e * g;
  const det = a * A + b * B + c * C;
  return [A / det, -(b * i - c * h) / det, (b * f - c * e) / det,
    B / det, (a * i - c * g) / det, -(a * f - c * d) / det,
    C / det, -(a * h - b * g) / det, (a * e - b * d) / det];
}

// court._plausible: the camera (camera's) if it is above the court and
// upright: all of the court on the near side of its horizon, the far baseline
// higher and shorter than the near one, the court a sensible size, and a
// camera could see it so; else null.
function plausible(H, w, h) {
  const den = CORNERS.map(([x, y]) => H[6] * x + H[7] * y + H[8]);
  if (!(den.every((d) => d > 0) || den.every((d) => d < 0))) return null;
  const c = CORNERS.map(([x, y]) => project(H, x, y));
  const most = 20 * Math.max(w, h);
  if (!c.every(([x, y]) => Number.isFinite(x) && Number.isFinite(y) && Math.abs(x) <= most && Math.abs(y) <= most)) return null;
  if ((c[0][1] + c[1][1]) / 2 >= (c[2][1] + c[3][1]) / 2) return null;
  const farW = c[1][0] - c[0][0]; const nearW = c[2][0] - c[3][0];
  if (farW <= 0 || nearW <= 0 || farW > nearW * 1.02) return null;
  let area = 0;
  for (let k = 0; k < 4; k++) area += c[k][0] * c[(k + 1) % 4][1] - c[(k + 1) % 4][0] * c[k][1];
  area = Math.abs(area) / 2;
  if (!(area > MIN_AREA * w * h && area < 40 * w * h)) return null;
  const cam = camera(H, w, h);
  return cam && cam.f >= FOCAL[0] * Math.max(w, h) && cam.f <= FOCAL[1] * Math.max(w, h)
    && Math.abs(cam.cos) <= MAX_COS && cam.ratio >= 1 / MAX_RATIO && cam.ratio <= MAX_RATIO ? cam : null;
}

// court.camera: the camera a homography implies, if it is one (a camera with
// square pixels, its axis through the picture's centre): its focal length f
// (pixels; the least-squares fit), and how far from a camera's the court's two
// directions are: cos (of the angle between them, 0 for a camera) and ratio
// (of their lengths, 1 for a camera); null if no focal length fits.
export function camera(H, w, h) {
  const cx = w / 2; const cy = h / 2;
  const a1 = H[0] - cx * H[6]; const b1 = H[3] - cy * H[6]; const c1 = H[6];
  const a2 = H[1] - cx * H[7]; const b2 = H[4] - cy * H[7]; const c2 = H[7];
  const A0 = c1 * c2; const A1 = c1 * c1 - c2 * c2;
  const B0 = a1 * a2 + b1 * b2; const B1 = a1 * a1 + b1 * b1 - a2 * a2 - b2 * b2;
  const AA = A0 * A0 + A1 * A1;
  if (!(AA > 0)) return null;
  const u = -(A0 * B0 + A1 * B1) / AA;
  if (!(u > 0)) return null;
  const f = Math.sqrt(u);
  const v1 = [a1 / f, b1 / f, c1]; const v2 = [a2 / f, b2 / f, c2];
  const n1 = norm(v1); const n2 = norm(v2);
  return { f, cos: (v1[0] * v2[0] + v1[1] * v2[1] + v1[2] * v2[2]) / (n1 * n2), ratio: n1 / n2 };
}

const norm = (v) => Math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);

// court.lift: where points above the court (x, y, z metres; z up) are in the
// picture, through the camera the homography implies (cam: camera's).
export function lift(H, cam, w, h) {
  const cx = w / 2; const cy = h / 2; const { f } = cam;
  const col = (k) => [(H[k] - cx * H[6 + k]) / f, (H[3 + k] - cy * H[6 + k]) / f, H[6 + k]];
  let s = 2 / (norm(col(0)) + norm(col(1)));
  if (col(2)[2] < 0) s = -s;
  const [r1, r2, t] = [0, 1, 2].map((k) => col(k).map((v) => v * s));
  let r3 = [r1[1] * r2[2] - r1[2] * r2[1], r1[2] * r2[0] - r1[0] * r2[2], r1[0] * r2[1] - r1[1] * r2[0]];
  const n3 = norm(r3);
  r3 = r3.map((v) => v / n3);
  // Up: above the court's centre is higher in the picture.
  if ((t[1] + r3[1]) / (t[2] + r3[2]) > t[1] / t[2]) r3 = r3.map((v) => -v);
  return (x, y, z) => {
    const v0 = x * r1[0] + y * r2[0] + z * r3[0] + t[0];
    const v1 = x * r1[1] + y * r2[1] + z * r3[1] + t[1];
    const v2 = x * r1[2] + y * r2[2] + z * r3[2] + t[2];
    return [(f * v0) / v2 + cx, (f * v1) / v2 + cy];
  };
}

// court._score: the court's lines' pixels on the mask (grown by a pixel)
// minus those off it, and per line [on, in the picture]: the nine on the
// ground, then the net's top (each half; through the camera cam).
function score(H, cam, grown, w, h) {
  let total = 0;
  const per = [];
  const add = (p, q) => {
    const len = Math.hypot(q[0] - p[0], q[1] - p[1]);
    const n = Math.floor(Math.min(2000, Math.max(2, len / SAMPLE_PX)));
    const step = 1 / (n - 1);
    let on = 0; let seen = 0;
    for (let i = 0; i < n; i++) {
      const u = i === n - 1 ? 1 : i * step;
      const x = (1 - u) * p[0] + u * q[0]; const y = (1 - u) * p[1] + u * q[1];
      if (!(x >= 0 && x < w - 0.5 && y >= 0 && y < h - 0.5)) continue;
      seen++;
      on += grown[floorHalf(y) * w + floorHalf(x)];
    }
    if (seen < 2) { per.push([0, 0]); return; }
    total += (len / (n - 1)) * (on - (seen - on));
    per.push([on, seen]);
  };
  for (const [[x0, y0], [x1, y1]] of LINES) add(project(H, x0, y0), project(H, x1, y1));
  const up = lift(H, cam, w, h);
  for (const [a, b] of NET) add(up(...a), up(...b));
  return { total, per };
}

// court._beyond: the pixels of the lines seen in front of the court's near
// baseline (its lines there are not the court's lines it took them for).
function beyond(H, lines) {
  const G = invert(H);
  let total = 0;
  for (const l of lines) {
    const [x, y] = project(G, l.mx, l.my);
    if (y < -L - BEYOND_M && Math.abs(x) < D + BEYOND_M) total += l.run;
  }
  return total;
}

function grow(mask, w, h) {
  const out = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      if (!mask[y * w + x]) continue;
      for (let yy = Math.max(0, y - 1); yy <= Math.min(h - 1, y + 1); yy++) {
        for (let xx = Math.max(0, x - 1); xx <= Math.min(w - 1, x + 1); xx++) out[yy * w + xx] = 1;
      }
    }
  }
  return out;
}

const tilt = (l) => Math.abs((l.theta * 180) / Math.PI - 90);

// court.find_court: the court in a picture: { found (whether it is one, see
// MIN_SCORE), H (court metres to picture pixels), score (share of the
// picture's long side), per (each line's [pixels on, in the picture], the
// nine on the ground then the net's two halves), lines
// (the candidates, working pixels), size ([w, h] worked on) }; H is null if no
// court shape fits.
export function findCourt(img) {
  const { planes, w, h, sx, sy } = shrink(img);
  const region = courtRegion(planes, w, h);
  const mask = linePixels(planes, w, h, region);
  const grown = grow(mask, w, h);
  const lines = linesOf(mask, w, h);
  const yMid = (l) => (l.rho - (w / 2) * Math.cos(l.theta)) / Math.max(1e-6, Math.sin(l.theta));
  const xMid = (l) => (Math.abs(Math.cos(l.theta)) > 1e-6 ? (l.rho - (h / 2) * Math.sin(l.theta)) / Math.cos(l.theta) : 1e9);
  const byKey = (key) => (a, b) => key(a) - key(b);
  const flat = lines.filter((l) => tilt(l) < FLAT_DEG).slice(0, MAX_FAMILY).sort(byKey(yMid));
  let best = { total: -Infinity, H: null, per: null };
  let tried = 0;
  for (let i1 = 0; i1 < flat.length; i1++) {
    for (let i2 = i1 + 1; i2 < flat.length; i2++) {
      const A1 = flat[i1]; const A2 = flat[i2];
      if (Math.abs(((A1.theta - A2.theta) * 180) / Math.PI) > PAIR_DEG) continue;
      const least = Math.max(tilt(A1), tilt(A2)) + STEEPER_DEG;
      const steep = lines.filter((l) => tilt(l) > least).slice(0, MAX_FAMILY).sort(byKey(xMid));
      for (let j1 = 0; j1 < steep.length; j1++) {
        for (let j2 = j1 + 1; j2 < steep.length; j2++) {
          const B1 = steep[j1]; const B2 = steep[j2];
          const pts = [cross(A1, B1), cross(A1, B2), cross(A2, B2), cross(A2, B1)];
          if (pts.some((p) => !p || Math.abs(p[0] - w / 2) > 4 * w || Math.abs(p[1] - h / 2) > 4 * h)) continue;
          for (let a1 = 0; a1 < 4; a1++) {
            for (let a2 = a1 + 1; a2 < 4; a2++) {
              const ya = ACROSS[a1][2]; const yb = ACROSS[a2][2];
              for (let b1 = 0; b1 < 5; b1++) {
                for (let b2 = b1 + 1; b2 < 5; b2++) {
                  const xa = ALONG[b1][0]; const xb = ALONG[b2][0];
                  const H = homography([[xa, ya], [xb, ya], [xb, yb], [xa, yb]], pts);
                  tried++;
                  const cam = H && plausible(H, w, h);
                  if (!cam) continue;
                  const s = score(H, cam, grown, w, h);
                  const total = s.total - beyond(H, lines);
                  if (total > best.total) best = { total, H, per: s.per };
                }
              }
            }
          }
        }
      }
    }
  }
  const long = Math.max(w, h);
  const H = best.H && [best.H[0] / sx, best.H[1] / sx, best.H[2] / sx, best.H[3] / sy, best.H[4] / sy, best.H[5] / sy, best.H[6], best.H[7], best.H[8]];
  const seen = (per) => per.filter(([on, n]) => n >= SEEN_PX && on >= SEEN_SHARE * n).length;
  const rating = best.H ? best.total / long : 0;
  return {
    found: !!H && rating >= MIN_SCORE && seen(best.per.slice(0, 4)) >= MIN_ACROSS && seen(best.per.slice(4, 9)) >= MIN_ALONG,
    H, score: rating, per: best.per, tried, size: [w, h],
    lines: lines.map((l) => [l.theta, l.rho, l.run]),
  };
}
