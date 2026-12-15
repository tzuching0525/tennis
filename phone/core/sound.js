// The ball on the strings: racket impacts in a video's soundtrack. A port of
// src/tennis_ai/sound.py (tests/test_phone.py compares the two), plus reading
// the soundtrack out of the video file on the phone.
//
// Safari cannot decode the sound of the .mov files an iPhone records
// (decodeAudioData refuses them), so the AAC audio is taken out of the
// MP4/QuickTime container here, given ADTS headers and decoded as plain AAC.
// Only the audio bytes are read from the file, so long 4K videos are fine.

export const SAMPLE_RATE = 16000;
export const HOP = 128;
export const RISE_STEPS = 8;
export const BACKGROUND_STEPS = 62;
export const PEAK_STEPS = 10;
export const MIN_RISE_DB = 12.0;
export const MIN_ABOVE_DB = 12.0;
export const DELAY_RANGE_S = [-0.15, 0.35];
export const DELAY_STEP_S = 0.01;
export const DEFAULT_DELAY_S = 0.03;
export const MATCH_S = 0.15;
export const DELAY_MATCH_S = 0.1;

// ------------------------------------------------------------------ analysis
// sound.treble_db: level (dB) of the second difference per HOP samples.
export function trebleDb(samples) {
  const n = Math.floor(samples.length / HOP);
  const db = new Float64Array(n);
  for (let k = 0; k < n; k++) {
    let sum = 0;
    for (let i = k * HOP; i < (k + 1) * HOP; i++) {
      const x0 = samples[i];
      const x1 = i >= 1 ? samples[i - 1] : 0;
      const x2 = i >= 2 ? samples[i - 2] : 0;
      const hp = x0 - 2 * x1 + x2;
      sum += hp * hp;
    }
    db[k] = 10 * Math.log10(sum / HOP + 1e-12);
  }
  return db;
}

// Median over [i - half, i + half], the ends padded with the end values:
// a sorted window updated one value at a time.
function runningMedian(db, half) {
  const n = db.length;
  const at = (i) => db[Math.min(n - 1, Math.max(0, i))];
  const lowerBound = (arr, v) => {
    let lo = 0; let hi = arr.length;
    while (lo < hi) { const mid = (lo + hi) >> 1; if (arr[mid] < v) lo = mid + 1; else hi = mid; }
    return lo;
  };
  const win = [];
  for (let i = -half; i <= half; i++) win.push(at(i));
  win.sort((a, b) => a - b);
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    out[i] = win[half];
    if (i + 1 < n) {
      win.splice(lowerBound(win, at(i - half)), 1);
      const v = at(i + 1 + half);
      win.splice(lowerBound(win, v), 0, v);
    }
  }
  return out;
}

// sound.impacts: [{ t: s, db }] in time order.
export function findImpacts(samples) {
  const db = trebleDb(samples);
  const n = db.length;
  if (n < 2) return [];
  const median = runningMedian(db, BACKGROUND_STEPS);
  const rise = new Float64Array(n);
  const above = new Float64Array(n);
  const score = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let floor = Infinity;
    for (let j = i - RISE_STEPS; j < i; j++) floor = Math.min(floor, j < 0 ? db[0] : db[j]);
    rise[i] = db[i] - floor;
    above[i] = db[i] - median[i];
    score[i] = Math.min(rise[i], above[i]);
  }
  const found = [];
  for (let i = 0; i < n; i++) {
    if (rise[i] < MIN_RISE_DB || above[i] < MIN_ABOVE_DB) continue;
    let peak = true;
    for (let j = Math.max(0, i - PEAK_STEPS); j <= Math.min(n - 1, i + PEAK_STEPS); j++) {
      if (score[j] > score[i]) { peak = false; break; }
    }
    if (!peak) continue;
    const t = (i * HOP) / SAMPLE_RATE;
    if (!found.length || t - found[found.length - 1].t > (PEAK_STEPS * HOP) / SAMPLE_RATE) {
      found.push({ t, db: db[i] });
    }
  }
  return found;
}

// sound.sound_delay
export function soundDelay(contacts, times, matchS = DELAY_MATCH_S) {
  const [lo, hi] = DELAY_RANGE_S;
  const steps = Math.round((hi - lo) / DELAY_STEP_S);
  let best = DEFAULT_DELAY_S; let bestScore = 0;
  for (let k = 0; k <= steps; k++) {
    const delay = lo + k * DELAY_STEP_S;
    let score = 0;
    for (const c of contacts) {
      let closest = Infinity;
      for (const t of times) closest = Math.min(closest, Math.abs(t - c - delay));
      if (closest < matchS) score += 1 - closest / matchS;
    }
    if (score > bestScore + 1e-9) { best = delay; bestScore = score; }
  }
  return best;
}

// sound.at_contact: the loudest impact at this contact, or null.
export function atContact(contact, found, delay, matchS = MATCH_S) {
  let best = null;
  for (const i of found) {
    if (Math.abs(i.t - contact - delay) <= matchS && (best === null || i.db > best.db)) best = i;
  }
  return best;
}

// ---------------------------------------------------------- MP4 / QuickTime
const fourcc = (v, o) => String.fromCharCode(v.getUint8(o), v.getUint8(o + 1), v.getUint8(o + 2), v.getUint8(o + 3));

async function readRange(file, start, end) {
  return new DataView(await file.slice(start, end).arrayBuffer());
}

// Boxes inside [start, end) of a DataView: [{ type, start (of content), end }].
function boxes(v, start = 0, end = v.byteLength) {
  const out = [];
  let o = start;
  while (o + 8 <= end) {
    let size = v.getUint32(o);
    const type = fourcc(v, o + 4);
    let header = 8;
    if (size === 1) { size = Number(v.getBigUint64(o + 8)); header = 16; } else if (size === 0) size = end - o;
    if (size < header || o + size > end) break;
    out.push({ type, start: o + header, end: o + size });
    o += size;
  }
  return out;
}
const child = (v, box, type) => boxes(v, box.start, box.end).find((b) => b.type === type) || null;
const path = (v, box, types) => types.reduce((b, t) => (b ? child(v, b, t) : null), box);

// The top-level 'moov' box, read on its own (the media data can be huge).
async function readMoov(file) {
  let o = 0;
  while (o + 8 <= file.size) {
    const h = await readRange(file, o, Math.min(file.size, o + 16));
    let size = h.getUint32(0);
    const type = fourcc(h, 4);
    if (size === 1) size = Number(h.getBigUint64(8)); else if (size === 0) size = file.size - o;
    if (size < 8) return null;
    if (type === 'moov') return readRange(file, o, o + size);
    o += size;
  }
  return null;
}

// Variable-length size of an MPEG-4 descriptor.
function descriptorLength(v, o) {
  let len = 0; let k = 0;
  for (; k < 4; k++) {
    const b = v.getUint8(o + k);
    len = (len << 7) | (b & 0x7f);
    if (!(b & 0x80)) break;
  }
  return { len, next: o + k + 1 };
}

// AudioSpecificConfig out of an 'esds' box (searched for anywhere in the sample
// entry: QuickTime puts it inside a 'wave' box).
function audioConfig(v, entry) {
  let o = entry.start;
  for (; o + 8 <= entry.end; o++) {
    if (fourcc(v, o + 4) === 'esds' && v.getUint32(o) >= 12) break;
  }
  if (o + 8 > entry.end) return null;
  const end = o + v.getUint32(o);
  let p = o + 12; // box header, version and flags
  while (p < end) {
    const tag = v.getUint8(p);
    const { len, next } = descriptorLength(v, p + 1);
    if (tag === 0x03) { // ES_Descriptor: ES_ID, flags, then optional fields
      const flags = v.getUint8(next + 2);
      p = next + 3;
      if (flags & 0x80) p += 2;
      if (flags & 0x40) p += 1 + v.getUint8(p);
      if (flags & 0x20) p += 2;
    } else if (tag === 0x04) { // DecoderConfigDescriptor
      p = next + 13;
    } else if (tag === 0x05) { // DecoderSpecificInfo: the AudioSpecificConfig
      const b0 = v.getUint8(next); const b1 = v.getUint8(next + 1);
      const objectType = b0 >> 3;
      const rateIndex = ((b0 & 7) << 1) | (b1 >> 7);
      const channels = (b1 >> 3) & 15;
      return { objectType, rateIndex, channels };
    } else {
      p = next + len;
    }
  }
  return null;
}

// The AAC track: its frames' places in the file and how to frame them as ADTS.
// 'none' when the video has no sound track at all, null when it has one that
// is not plain AAC.
function aacTrack(moov) {
  const root = { start: 8, end: moov.byteLength };
  const mvhd = child(moov, root, 'mvhd');
  const movieScale = mvhd ? moov.getUint32(mvhd.start + (moov.getUint8(mvhd.start) === 1 ? 20 : 12)) : 1;
  let anySound = false;
  for (const trak of boxes(moov, root.start, root.end).filter((b) => b.type === 'trak')) {
    const hdlr = path(moov, trak, ['mdia', 'hdlr']);
    if (!hdlr || fourcc(moov, hdlr.start + 8) !== 'soun') continue;
    anySound = true;
    const mdhd = path(moov, trak, ['mdia', 'mdhd']);
    const stbl = path(moov, trak, ['mdia', 'minf', 'stbl']);
    const stsd = stbl && child(moov, stbl, 'stsd');
    if (!mdhd || !stsd) continue;
    const entry = boxes(moov, stsd.start + 8, stsd.end)[0];
    if (!entry || entry.type !== 'mp4a') continue;
    const config = audioConfig(moov, entry);
    if (!config || config.objectType < 1 || config.objectType > 4 || config.rateIndex > 12
        || config.channels < 1 || config.channels > 7) continue;
    const timescale = moov.getUint32(mdhd.start + (moov.getUint8(mdhd.start) === 1 ? 20 : 12));

    const stsz = child(moov, stbl, 'stsz');
    const stsc = child(moov, stbl, 'stsc');
    const stco = child(moov, stbl, 'stco');
    const co64 = child(moov, stbl, 'co64');
    if (!stsz || !stsc || !(stco || co64)) continue;
    const fixed = moov.getUint32(stsz.start + 4);
    const count = moov.getUint32(stsz.start + 8);
    const sizes = Array.from({ length: count }, (_, i) => fixed || moov.getUint32(stsz.start + 12 + 4 * i));
    const chunkTable = stco || co64;
    const chunks = moov.getUint32(chunkTable.start + 4);
    const chunkOffset = (i) => (stco ? moov.getUint32(stco.start + 8 + 4 * i)
      : Number(moov.getBigUint64(co64.start + 8 + 8 * i)));
    const runs = Array.from({ length: moov.getUint32(stsc.start + 4) }, (_, i) => ({
      first: moov.getUint32(stsc.start + 8 + 12 * i) - 1,
      perChunk: moov.getUint32(stsc.start + 12 + 12 * i),
    }));
    const frames = []; // { offset, size }
    let sample = 0;
    for (let c = 0; c < chunks && sample < count; c++) {
      let run = runs[0];
      for (const r of runs) if (r.first <= c) run = r;
      let offset = chunkOffset(c);
      for (let k = 0; k < run.perChunk && sample < count; k++, sample++) {
        frames.push({ offset, size: sizes[sample] });
        offset += sizes[sample];
      }
    }
    // Where the track starts on the video's timeline (edit list).
    let start = 0;
    const elst = path(moov, trak, ['edts', 'elst']);
    if (elst) {
      const version = moov.getUint8(elst.start);
      const n = moov.getUint32(elst.start + 4);
      for (let i = 0, o = elst.start + 8; i < n; i++, o += version === 1 ? 20 : 12) {
        const duration = version === 1 ? Number(moov.getBigUint64(o)) : moov.getUint32(o);
        const mediaTime = version === 1 ? Number(moov.getBigInt64(o + 8)) : moov.getInt32(o + 4);
        if (mediaTime === -1) { start += duration / movieScale; continue; }
        start -= mediaTime / timescale;
        break;
      }
    }
    return { ...config, frames, start };
  }
  return anySound ? null : 'none';
}

function adts(track, payloads) {
  const total = payloads.reduce((s, p) => s + 7 + p.byteLength, 0);
  const out = new Uint8Array(total);
  let o = 0;
  const profile = track.objectType - 1;
  for (const p of payloads) {
    const len = 7 + p.byteLength;
    out[o] = 0xff;
    out[o + 1] = 0xf1;
    out[o + 2] = (profile << 6) | (track.rateIndex << 2) | (track.channels >> 2);
    out[o + 3] = ((track.channels & 3) << 6) | ((len >> 11) & 3);
    out[o + 4] = (len >> 3) & 0xff;
    out[o + 5] = ((len & 7) << 5) | 0x1f;
    out[o + 6] = 0xfc;
    out.set(new Uint8Array(p.buffer, p.byteOffset, p.byteLength), o + 7);
    o += len;
  }
  return out.buffer;
}

async function aacFromContainer(file) {
  const moov = await readMoov(file);
  if (!moov) return null;
  const track = aacTrack(moov);
  if (track === 'none') return 'none';
  if (!track || !track.frames.length) return null;
  // Read neighbouring frames together (frames of a chunk are back to back).
  const payloads = [];
  let i = 0;
  while (i < track.frames.length) {
    let j = i + 1;
    let end = track.frames[i].offset + track.frames[i].size;
    while (j < track.frames.length && track.frames[j].offset === end && end - track.frames[i].offset < (1 << 20)) {
      end += track.frames[j].size;
      j++;
    }
    const v = await readRange(file, track.frames[i].offset, end);
    let o = 0;
    for (let k = i; k < j; k++) {
      payloads.push(new Uint8Array(v.buffer, v.byteOffset + o, track.frames[k].size));
      o += track.frames[k].size;
    }
    i = j;
  }
  return { data: adts(track, payloads), start: track.start };
}

// ------------------------------------------------------------------ decoding
function decode(ctx, data) {
  return new Promise((resolve, reject) => {
    const p = ctx.decodeAudioData(data, resolve, reject);
    if (p && p.then) p.then(resolve, reject);
  });
}

// Mono at SAMPLE_RATE: average the channels, then (if the browser would not
// decode at SAMPLE_RATE) average down to it.
function toMono(buffer) {
  const n = buffer.length;
  const mono = new Float32Array(n);
  for (let c = 0; c < buffer.numberOfChannels; c++) {
    const d = buffer.getChannelData(c);
    for (let i = 0; i < n; i++) mono[i] += d[i] / buffer.numberOfChannels;
  }
  if (buffer.sampleRate === SAMPLE_RATE) return mono;
  const ratio = buffer.sampleRate / SAMPLE_RATE;
  const out = new Float32Array(Math.floor(n / ratio));
  for (let i = 0; i < out.length; i++) {
    const a = Math.floor(i * ratio); const b = Math.max(a + 1, Math.floor((i + 1) * ratio));
    let s = 0;
    for (let k = a; k < b && k < n; k++) s += mono[k];
    out[i] = s / (b - a);
  }
  return out;
}

async function decodeMono(data) {
  const Offline = window.OfflineAudioContext || window.webkitOfflineAudioContext;
  let ctx;
  try { ctx = new Offline(1, 1, SAMPLE_RATE); } catch { ctx = new Offline(1, 1, 44100); }
  return toMono(await decode(ctx, data));
}

export const MAX_WHOLE_FILE = 300 * 1024 * 1024; // decoded whole only below this size

// The video's soundtrack: { samples (mono, SAMPLE_RATE), start (s on the
// video's timeline), how } or null (no sound, or none that can be read).
export async function readSoundtrack(file) {
  try {
    const aac = await aacFromContainer(file);
    if (aac === 'none') return null;
    if (aac) return { samples: await decodeMono(aac.data), start: aac.start, how: 'aac' };
  } catch (err) {
    console.warn('soundtrack: container', err);
  }
  if (file.size <= MAX_WHOLE_FILE) {
    try {
      return { samples: await decodeMono(await file.arrayBuffer()), start: 0, how: 'decode' };
    } catch (err) {
      console.warn('soundtrack: decode', err);
    }
  }
  return null;
}

// Impacts on the video's timeline, or null without a readable soundtrack.
export async function videoImpacts(file) {
  const sound = await readSoundtrack(file);
  if (!sound || !sound.samples.length) return null;
  return findImpacts(sound.samples).map((i) => ({ t: i.t + sound.start, db: i.db }));
}
