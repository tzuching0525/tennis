// The trained ball net (ball-net.onnx; ball-net-f16.onnx the same with
// 16-bit arithmetic inside): trained on RacketVision broadcast clips (MIT
// licence) and SwingVision clips. It looks at a frame with the frames
// 1 / 30 s before and after it and the background (the median of BG_SAMPLES
// frames across the video), the long side scaled to NET_PX, and gives each
// cell of half that size how likely the ball is there and where in the cell.
// ONNX Runtime Web runs it on the GPU (WebGPU; 16-bit where the phone can),
// else on the CPU (wasm). bench/ball.html measures it on a phone.
//
// The frames it gives are as ball.js BallFinder's: [{ t, blobs: [{ x, y
// (video pixels), area (video pixels), score (log odds) }] }], the likely
// balls of each frame looked at (ball-path.js makes the ball's path of them).

const ORT_VERSION = '1.31.1';
const ORT_DIST = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`;
export const NET_PX = 640; // (480 lost small far balls in phone videos)
export const BG_SAMPLES = 24;
const STRIDE = 2; // input pixels a cell
const TOP = 8; // likely balls kept a frame, at most ...
const MIN_P = 0.02; // ... at least this likely
const NEIGHBOUR_S = 0.06; // the frames before and after: at most this far (else the frame itself)
const AREA_R = 4; // a ball's area: pixels within this of it ...
const AREA_DIFF = 30; // ... this different from the background

// The net, ready to run, or null when it can't be (no connection the first
// time, or neither WebGPU nor wasm works). how: 'webgpu f16' | 'webgpu f32' | 'wasm f32'.
export async function loadBallNet() {
  let ort;
  try {
    ort = await import(`${ORT_DIST}ort.webgpu.min.mjs`);
  } catch (err) {
    console.warn('ball net: ONNX Runtime', err);
    return null;
  }
  ort.env.wasm.wasmPaths = ORT_DIST;
  ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
  let gpu = false;
  let f16 = false;
  if ('gpu' in navigator) {
    try {
      const adapter = await navigator.gpu.requestAdapter();
      gpu = !!adapter;
      f16 = !!adapter && adapter.features.has('shader-f16');
    } catch {
      gpu = false;
    }
  }
  const tries = [...(gpu && f16 ? [['webgpu', 'f16']] : []), ...(gpu ? [['webgpu', 'f32']] : []), ['wasm', 'f32']];
  for (const [ep, kind] of tries) {
    try {
      const url = new URL(kind === 'f16' ? './ball-net-f16.onnx' : './ball-net.onnx', import.meta.url);
      const res = await fetch(url);
      if (!res.ok) throw new Error(`${url}: ${res.status}`);
      const model = new Uint8Array(await res.arrayBuffer());
      const session = await ort.InferenceSession.create(model, { executionProviders: [ep], graphOptimizationLevel: 'all' });
      return new BallNet(ort, session, `${ep} ${kind}`);
    } catch (err) {
      console.warn(`ball net (${ep} ${kind}):`, err);
    }
  }
  return null;
}

class BallNet {
  constructor(ort, session, how) {
    Object.assign(this, { ort, session, how });
    this.input = session.inputNames[0];
    this.output = session.outputNames[0];
  }

  // The frames of one video (width x height: the picture as shown).
  frames(width, height) {
    return new NetFrames(this, width, height);
  }
}

// The median of each pixel's values over the samples (numpy's, as uint8: the
// middle two averaged, rounded down).
function medianOf(samples, n) {
  const out = new Uint8Array(n);
  const k = samples.length;
  const v = new Uint8Array(k);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < k; j++) v[j] = samples[j][i];
    v.sort();
    out[i] = k % 2 ? v[(k - 1) / 2] : (v[k / 2 - 1] + v[k / 2]) >> 1;
  }
  return out;
}

class NetFrames {
  constructor(net, width, height) {
    this.net = net;
    this.width = width; this.height = height;
    this.scale = NET_PX / Math.max(width, height);
    this.w = Math.round(width * this.scale);
    this.h = Math.round(height * this.scale);
    this.wp = Math.ceil(this.w / 16) * 16;
    this.hp = Math.ceil(this.h / 16) * 16;
    const canvas = document.createElement('canvas');
    canvas.width = this.w; canvas.height = this.h;
    this.ctx = canvas.getContext('2d', { willReadFrequently: true });
    this.ctx.imageSmoothingEnabled = true;
    this.ctx.imageSmoothingQuality = 'high';
    this.samples = []; // RGB of the background's frames
    this.bg = null; // { rgb, planes }
    this.prev = null; this.cur = null; // { t, rgb, planes }
    this.out = [];
    this.ms = 0; this.runs = 0; this.slowest = 0;
  }

  // The picture (a canvas or a video element) at the net's size: RGB bytes.
  rgbOf(source) {
    this.ctx.drawImage(source, 0, 0, this.w, this.h);
    const rgba = this.ctx.getImageData(0, 0, this.w, this.h).data;
    const n = this.w * this.h;
    const rgb = new Uint8Array(3 * n);
    for (let i = 0; i < n; i++) {
      rgb[3 * i] = rgba[4 * i]; rgb[3 * i + 1] = rgba[4 * i + 1]; rgb[3 * i + 2] = rgba[4 * i + 2];
    }
    return rgb;
  }

  // RGB bytes as the net's input planes (3 x hp x wp, padded with 0).
  planesOf(rgb) {
    const { w, h, wp, hp } = this;
    const planes = new Float32Array(3 * hp * wp);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const i = 3 * (y * w + x);
        const o = y * wp + x;
        planes[o] = rgb[i]; planes[hp * wp + o] = rgb[i + 1]; planes[2 * hp * wp + o] = rgb[i + 2];
      }
    }
    return planes;
  }

  // The times (s) of the background's frames in a video this long.
  static backgroundTimes(duration) {
    const last = Math.max(0, duration - 0.1);
    return Array.from({ length: BG_SAMPLES }, (_, k) => (BG_SAMPLES > 1 ? (k * last) / (BG_SAMPLES - 1) : 0));
  }

  addBackground(source) {
    if (this.samples.length < BG_SAMPLES) this.samples.push(this.rgbOf(source));
  }

  get hasBackground() {
    return this.samples.length > 0;
  }

  // The frame at t (looked at once the frame after it comes, or finish()).
  async add(t, source) {
    const rgb = this.rgbOf(source);
    if (!this.bg) {
      if (!this.samples.length) this.samples.push(rgb);
      const median = medianOf(this.samples, 3 * this.w * this.h);
      this.bg = { rgb: median, planes: this.planesOf(median) };
      this.samples = [];
    }
    const frame = { t, rgb, planes: this.planesOf(rgb) };
    if (this.cur) await this.look(frame);
    this.prev = this.cur;
    this.cur = frame;
  }

  // The frames looked at, in time order.
  async finish() {
    if (this.cur) await this.look(null);
    this.prev = this.cur = null;
    return this.out;
  }

  async look(next) {
    const { cur, prev, wp, hp } = this;
    const before = prev && cur.t - prev.t <= NEIGHBOUR_S ? prev : cur;
    const after = next && next.t - cur.t <= NEIGHBOUR_S ? next : cur;
    const size = 3 * hp * wp;
    const input = new Float32Array(4 * size);
    input.set(before.planes, 0);
    input.set(cur.planes, size);
    input.set(after.planes, 2 * size);
    input.set(this.bg.planes, 3 * size);
    const { ort, session } = this.net;
    const clock = performance.now();
    const result = await session.run({ [this.net.input]: new ort.Tensor('float32', input, [1, 12, hp, wp]) });
    const out = result[this.net.output];
    const data = out.data;
    const ms = performance.now() - clock;
    this.ms += ms; this.runs++; this.slowest = Math.max(this.slowest, ms);
    this.out.push({ t: cur.t, blobs: this.blobsOf(data, out.dims[2], out.dims[3], cur.rgb) });
    if (out.dispose) out.dispose();
  }

  // The likely balls in the net's output (as the training's evaluation finds
  // them): cells more likely than their 8 neighbours and MIN_P, the TOP most
  // likely, each at its cell plus the offset the net gives.
  blobsOf(data, gh, gw, rgb) {
    const n = gh * gw;
    const p = new Float64Array(n);
    for (let i = 0; i < n; i++) p[i] = 1 / (1 + Math.exp(-data[i]));
    const peaks = [];
    for (let y = 0; y < gh; y++) {
      for (let x = 0; x < gw; x++) {
        const v = p[y * gw + x];
        if (v < MIN_P) continue;
        let top = true;
        for (let dy = -1; dy <= 1 && top; dy++) {
          for (let dx = -1; dx <= 1; dx++) {
            const yy = y + dy; const xx = x + dx;
            if (yy < 0 || xx < 0 || yy >= gh || xx >= gw) continue;
            if (p[yy * gw + xx] > v) { top = false; break; }
          }
        }
        if (top) peaks.push([v, y, x]);
      }
    }
    peaks.sort((a, b) => b[0] - a[0]);
    const { w, h, scale, bg } = this;
    const blobs = [];
    for (const [v, cy, cx] of peaks.slice(0, TOP)) {
      const xw = (cx + data[n + cy * gw + cx]) * STRIDE;
      const yw = (cy + data[2 * n + cy * gw + cx]) * STRIDE;
      if (xw >= w || yw >= h) continue;
      const xi = Math.trunc(xw); const yi = Math.trunc(yw);
      let count = 0;
      for (let y = Math.max(0, yi - AREA_R); y <= Math.min(h - 1, yi + AREA_R); y++) {
        for (let x = Math.max(0, xi - AREA_R); x <= Math.min(w - 1, xi + AREA_R); x++) {
          const i = 3 * (y * w + x);
          const d = Math.max(Math.abs(rgb[i] - bg.rgb[i]), Math.abs(rgb[i + 1] - bg.rgb[i + 1]), Math.abs(rgb[i + 2] - bg.rgb[i + 2]));
          if (d > AREA_DIFF) count++;
        }
      }
      blobs.push({
        x: xw / scale,
        y: yw / scale,
        area: Math.max(1, count) / (scale * scale),
        score: Math.log(Math.max(v, 1e-6) / Math.max(1 - v, 1e-6)),
      });
    }
    return blobs;
  }
}

export { NetFrames };
