// Live mode's recording lined up with the poses found live (app.js): the
// camera is recorded (MediaRecorder) while the poses are found, and after the
// end the ball net looks at the recording. The recording's time line starts
// about when the recorder says it started; exactly, from small grey pictures
// of the camera taken live (signature), each found again among the frames
// decoded from the recording (alignedOrigin).

// SIG_W x SIG_H grey pictures, one every SIG_EVERY_S; each looked for among
// the frames decoded within ALIGN_S of where it should be, and kept when
// ALIGN_RATIO times nearer than any frame but its neighbours (NEIGHBOUR_S).
export const SIG_W = 48;
export const SIG_H = 27;
export const SIG_EVERY_S = 0.2;
export const ALIGN_S = 0.5;
export const ALIGN_RATIO = 0.5;
const NEIGHBOUR_S = 0.05;
const MIN_NEAR = 5; // frames decoded around it, at least
const MIN_MATCHED = 3;

let ctx = null;

// A picture (a video element or canvas) as SIG_W x SIG_H grey levels, less
// their mean, over their spread.
export function signature(source) {
  if (!ctx) {
    const canvas = document.createElement('canvas');
    canvas.width = SIG_W;
    canvas.height = SIG_H;
    ctx = canvas.getContext('2d');
  }
  ctx.drawImage(source, 0, 0, SIG_W, SIG_H);
  const d = ctx.getImageData(0, 0, SIG_W, SIG_H).data;
  const n = SIG_W * SIG_H;
  const out = new Float32Array(n);
  let mean = 0;
  for (let i = 0; i < n; i++) {
    out[i] = 0.299 * d[4 * i] + 0.587 * d[4 * i + 1] + 0.114 * d[4 * i + 2];
    mean += out[i];
  }
  mean /= n;
  let v = 0;
  for (let i = 0; i < n; i++) {
    out[i] -= mean;
    v += out[i] * out[i];
  }
  const sd = Math.sqrt(v / n) || 1;
  for (let i = 0; i < n; i++) out[i] /= sd;
  return out;
}

// The mean squared difference of two signatures.
export function sigDistance(a, b) {
  let d = 0;
  for (let i = 0; i < a.length; i++) d += (a[i] - b[i]) * (a[i] - b[i]);
  return d / a.length;
}

// When the recording started on the live frames' clock (s): each signature
// taken live (sigs: [{ t, sig }], t on that clock, in time order) looked for
// among the frames decoded (seen: [{ t, sig }], t on the recording's time
// line, in time order) within ALIGN_S of where origin0 puts it; the median
// of what the clear matches say. { at, matched, spread (between their
// quartiles, s) }; at is origin0 (as the recorder said) with too few.
export function alignedOrigin(sigs, seen, origin0) {
  const shifts = [];
  let from = 0;
  for (const s of sigs) {
    const want = s.t - origin0;
    while (from < seen.length && seen[from].t < want - ALIGN_S) from++;
    let best = null;
    const near = [];
    for (let i = from; i < seen.length && seen[i].t <= want + ALIGN_S; i++) {
      const d = sigDistance(s.sig, seen[i].sig);
      near.push([seen[i].t, d]);
      if (!best || d < best[1]) best = [seen[i].t, d];
    }
    if (near.length < MIN_NEAR) continue;
    const others = near.filter(([t]) => Math.abs(t - best[0]) > NEIGHBOUR_S).map(([, d]) => d);
    if (others.length && best[1] < ALIGN_RATIO * Math.min(...others)) shifts.push(s.t - best[0]);
  }
  if (shifts.length < MIN_MATCHED) return { at: origin0, matched: shifts.length, spread: null };
  shifts.sort((a, b) => a - b);
  const q = (f) => shifts[Math.floor(f * (shifts.length - 1))];
  return { at: q(0.5), matched: shifts.length, spread: Math.round((q(0.75) - q(0.25)) * 1000) / 1000 };
}

// Spans ([from, to]) in time order, overlapping ones merged.
export function merged(spans) {
  const out = [];
  for (const [a, b] of spans.slice().sort((x, y) => x[0] - y[0])) {
    if (out.length && a <= out[out.length - 1][1]) out[out.length - 1][1] = Math.max(out[out.length - 1][1], b);
    else out.push([a, b]);
  }
  return out;
}
