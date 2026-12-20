// A video file's frames without playing it: the video track of an MP4 or
// QuickTime (.mov) file read from its boxes (ISO/IEC 14496-12), its frames
// decoded with WebCodecs' VideoDecoder as fast as the phone can, each drawn
// upright (as the <video> element shows it) on a canvas.
//
// Playing the video and analysing the frames it shows ties the analysis to
// the clock: a frame that comes while the pose model is busy is missed.
// Decoding gets every frame, in order, as soon as the analysis wants it.

// --- Boxes -------------------------------------------------------------------

const fourcc = (v, at) => String.fromCharCode(v.getUint8(at), v.getUint8(at + 1), v.getUint8(at + 2), v.getUint8(at + 3));

// The boxes in view[start, end): [{ type, start, data (after the header), end }].
function boxes(view, start = 0, end = view.byteLength) {
  const out = [];
  let pos = start;
  while (pos + 8 <= end) {
    let size = view.getUint32(pos);
    const type = fourcc(view, pos + 4);
    let header = 8;
    if (size === 1) {
      if (pos + 16 > end) break;
      size = view.getUint32(pos + 8) * 2 ** 32 + view.getUint32(pos + 12);
      header = 16;
    } else if (size === 0) {
      size = end - pos;
    }
    if (size < header || pos + size > end) break;
    out.push({ type, start: pos, data: pos + header, end: pos + size });
    pos += size;
  }
  return out;
}

const child = (view, box, type) => (box ? boxes(view, box.data, box.end).find((b) => b.type === type) : undefined);
const path = (view, box, ...types) => types.reduce((b, t) => child(view, b, t), box);

// The file's top-level boxes, read a header at a time (the file may be large).
async function topBoxes(file) {
  const out = [];
  let pos = 0;
  while (pos + 8 <= file.size) {
    const v = new DataView(await file.slice(pos, pos + 16).arrayBuffer());
    let size = v.getUint32(0);
    const type = fourcc(v, 4);
    let header = 8;
    if (size === 1) { size = v.getUint32(8) * 2 ** 32 + v.getUint32(12); header = 16; }
    else if (size === 0) size = file.size - pos;
    if (size < header) break;
    out.push({ type, start: pos, header, end: Math.min(file.size, pos + size) });
    pos += size;
  }
  return out;
}

// --- The video track ---------------------------------------------------------------

const hex = (n, width = 2) => n.toString(16).toUpperCase().padStart(width, '0');

// The codec string WebCodecs wants, from the sample entry's avcC / hvcC box.
function codecOf(entry, view, config) {
  const b = (k) => view.getUint8(config.data + k);
  if (config.type === 'avcC') return `${entry}.${hex(b(1))}${hex(b(2))}${hex(b(3))}`;
  // hvcC (ISO/IEC 14496-15 annex E): profile space, profile, compatibility
  // flags (bits reversed), tier and level, constraint bytes.
  const space = b(1) >> 6;
  const tier = (b(1) >> 5) & 1;
  const profile = b(1) & 31;
  let flags = view.getUint32(config.data + 2);
  let reversed = 0;
  for (let i = 0; i < 32; i++) {
    reversed = ((reversed << 1) | (flags & 1)) >>> 0;
    flags >>>= 1;
  }
  const constraints = [6, 7, 8, 9, 10, 11].map(b);
  while (constraints.length && constraints[constraints.length - 1] === 0) constraints.pop();
  return [`${entry}`, `${['', 'A', 'B', 'C'][space]}${profile}`, reversed.toString(16).toUpperCase(),
    `${tier ? 'H' : 'L'}${b(12)}`, ...constraints.map((c) => c.toString(16).toUpperCase())].join('.');
}

// The display matrix's turn: 0, 90, 180 or 270 degrees clockwise.
function turnOf(view, tkhd) {
  const version = view.getUint8(tkhd.data);
  const m = tkhd.data + (version === 1 ? 52 : 40);
  const a = view.getInt32(m) / 65536;
  const b = view.getInt32(m + 4) / 65536;
  return ((Math.round((Math.atan2(b, a) * 180) / Math.PI / 90) * 90) % 360 + 360) % 360;
}

const uint64 = (v, at) => v.getUint32(at) * 2 ** 32 + v.getUint32(at + 4);
const int64 = (v, at) => v.getInt32(at) * 2 ** 32 + v.getUint32(at + 4);

// The first video track: { codec, description, codedWidth, codedHeight,
// turn, samples: [{ offset, size, t (s, presentation), key }] in decoding
// order }, or null when the file has none this can read.
export function videoTrack(view, moov) {
  const mvhd = child(view, moov, 'mvhd');
  const movieScale = mvhd ? view.getUint32(mvhd.data + (view.getUint8(mvhd.data) === 1 ? 20 : 12)) : 1;
  for (const trak of boxes(view, moov.data, moov.end).filter((b) => b.type === 'trak')) {
    const hdlr = path(view, trak, 'mdia', 'hdlr');
    if (!hdlr || fourcc(view, hdlr.data + 8) !== 'vide') continue;
    const mdhd = path(view, trak, 'mdia', 'mdhd');
    const stbl = path(view, trak, 'mdia', 'minf', 'stbl');
    const stsd = child(view, stbl, 'stsd');
    if (!mdhd || !stsd) continue;
    const scale = view.getUint32(mdhd.data + (view.getUint8(mdhd.data) === 1 ? 20 : 12));
    const [entry] = boxes(view, stsd.data + 8, stsd.end);
    if (!entry || !['avc1', 'avc3', 'hvc1', 'hev1'].includes(entry.type)) continue;
    const config = boxes(view, entry.data + 78, entry.end).find((b) => b.type === 'avcC' || b.type === 'hvcC');
    if (!config) continue;
    const table = (type) => child(view, stbl, type);
    const samples = sampleTable(view, table, scale);
    if (!samples || !samples.length) continue;
    // The edit list: where the track starts on the movie's time line.
    const elst = path(view, trak, 'edts', 'elst');
    let shift = 0;
    if (elst) {
      const v1 = view.getUint8(elst.data) === 1;
      const n = view.getUint32(elst.data + 4);
      let at = elst.data + 8;
      let delay = 0;
      for (let k = 0; k < n; k++) {
        const duration = v1 ? uint64(view, at) : view.getUint32(at);
        const mediaTime = v1 ? int64(view, at + 8) : view.getInt32(at + 4);
        at += v1 ? 20 : 12;
        if (mediaTime === -1) { delay += duration / movieScale; continue; }
        shift = delay - mediaTime / scale;
        break;
      }
    }
    for (const s of samples) s.t += shift;
    const tkhd = child(view, trak, 'tkhd');
    return {
      codec: codecOf(entry.type, view, config),
      description: new Uint8Array(view.buffer, view.byteOffset + config.data, config.end - config.data).slice(),
      codedWidth: view.getUint16(entry.data + 24),
      codedHeight: view.getUint16(entry.data + 26),
      turn: tkhd ? turnOf(view, tkhd) : 0,
      samples,
    };
  }
  return null;
}

function sampleTable(view, table, scale) {
  const stsz = table('stsz'); const stsc = table('stsc'); const stts = table('stts');
  const stco = table('stco') || table('co64');
  if (!stsz || !stsc || !stts || !stco) return null;
  const count = view.getUint32(stsz.data + 8);
  const fixed = view.getUint32(stsz.data + 4);
  const size = (k) => (fixed || view.getUint32(stsz.data + 12 + 4 * k));
  const wide = stco.type === 'co64';
  const chunks = view.getUint32(stco.data + 4);
  const chunkAt = (k) => (wide ? uint64(view, stco.data + 8 + 8 * k) : view.getUint32(stco.data + 8 + 4 * k));
  const runs = [];
  for (let k = 0, n = view.getUint32(stsc.data + 4); k < n; k++) {
    const at = stsc.data + 8 + 12 * k;
    runs.push([view.getUint32(at), view.getUint32(at + 4)]);
  }
  const samples = [];
  for (let c = 0, r = 0; c < chunks && samples.length < count; c++) {
    while (r + 1 < runs.length && runs[r + 1][0] <= c + 1) r++;
    let offset = chunkAt(c);
    for (let k = 0; k < runs[r][1] && samples.length < count; k++) {
      const s = size(samples.length);
      samples.push({ offset, size: s, t: 0, key: false });
      offset += s;
    }
  }
  // Times: decoding times (stts) plus the composition offsets (ctts).
  let dts = 0;
  let k = 0;
  for (let e = 0, n = view.getUint32(stts.data + 4); e < n; e++) {
    const at = stts.data + 8 + 8 * e;
    const many = view.getUint32(at); const delta = view.getUint32(at + 4);
    for (let j = 0; j < many && k < samples.length; j++, k++) { samples[k].t = dts; dts += delta; }
  }
  const ctts = table('ctts');
  if (ctts) {
    k = 0;
    for (let e = 0, n = view.getUint32(ctts.data + 4); e < n; e++) {
      const at = ctts.data + 8 + 8 * e;
      const many = view.getUint32(at); const offset = view.getInt32(at + 4);
      for (let j = 0; j < many && k < samples.length; j++, k++) samples[k].t += offset;
    }
  }
  for (const s of samples) s.t /= scale;
  const stss = table('stss');
  if (stss) {
    for (let e = 0, n = view.getUint32(stss.data + 4); e < n; e++) {
      const s = samples[view.getUint32(stss.data + 8 + 4 * e) - 1];
      if (s) s.key = true;
    }
  } else {
    for (const s of samples) s.key = true;
  }
  return samples;
}

// --- Decoding ----------------------------------------------------------------------

// Frames waiting to be looked at, and chunks to the decoder, at most.
const MAX_FRAMES = 4;
const MAX_QUEUE = 8;
// Bytes read from the file at a time (whole frames).
const READ_BYTES = 4 << 20;

// The video track of file decoded frame by frame, or null when the file or
// the browser can't (then the video is played instead). width x height: the
// picture as the <video> element shows it.
export async function openFrames(file, width, height) {
  if (typeof VideoDecoder === 'undefined' || typeof EncodedVideoChunk === 'undefined') return null;
  const top = await topBoxes(file);
  const moov = top.find((b) => b.type === 'moov');
  if (!moov || moov.end - moov.start > 64 << 20) return null;
  const view = new DataView(await file.slice(moov.start, moov.end).arrayBuffer());
  const track = videoTrack(view, { data: moov.header, end: view.byteLength });
  if (!track || !track.samples[0].key) return null;
  const config = {
    codec: track.codec, description: track.description,
    codedWidth: track.codedWidth, codedHeight: track.codedHeight,
  };
  try {
    const { supported } = await VideoDecoder.isConfigSupported(config);
    if (!supported) return null;
  } catch {
    return null;
  }
  return new Frames(file, track, config, width, height);
}

class Frames {
  constructor(file, track, config, width, height) {
    Object.assign(this, { file, track, config, width, height });
    this.canvas = document.createElement('canvas');
    this.canvas.width = width; this.canvas.height = height;
    this.ctx = this.canvas.getContext('2d');
  }

  // Draws a decoded frame upright on this.canvas.
  draw(frame) {
    const { ctx, width: w, height: h } = this;
    const turned = this.track.turn === 90 || this.track.turn === 270;
    const m = { 0: [1, 0, 0, 1, 0, 0], 90: [0, 1, -1, 0, w, 0], 180: [-1, 0, 0, -1, w, h], 270: [0, -1, 1, 0, 0, h] };
    ctx.setTransform(...m[this.track.turn]);
    ctx.drawImage(frame, 0, 0, turned ? h : w, turned ? w : h);
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    return this.canvas;
  }

  // Every frame in time order: wants(t) says whether the frame at t seconds
  // is looked at; if so, await look(t, canvas) (the frame drawn on the
  // canvas, which the next frame replaces). Resolves when all are done.
  async run(wants, look) {
    const frames = [];
    let failed = null;
    let wake = null;
    const nudge = () => { if (wake) { const w = wake; wake = null; w(); } };
    const decoder = new VideoDecoder({
      output: (frame) => { frames.push(frame); nudge(); },
      error: (err) => { failed = err; nudge(); },
    });
    decoder.configure(this.config);
    const samples = this.track.samples;
    let next = 0;
    let buffer = null; // { start, bytes } read from the file
    let flushed = null;
    let flushDone = false;
    try {
      for (;;) {
        if (failed) throw failed;
        // Keep the decoder fed.
        while (next < samples.length && decoder.decodeQueueSize < MAX_QUEUE && frames.length < MAX_FRAMES) {
          const s = samples[next];
          if (!buffer || s.offset < buffer.start || s.offset + s.size > buffer.start + buffer.bytes.byteLength) {
            let end = s.offset + s.size;
            for (let k = next + 1; k < samples.length; k++) {
              const q = samples[k];
              if (q.offset < s.offset || q.offset + q.size - s.offset > READ_BYTES) break;
              end = Math.max(end, q.offset + q.size);
            }
            buffer = { start: s.offset, bytes: new Uint8Array(await this.file.slice(s.offset, end).arrayBuffer()) };
          }
          const at = s.offset - buffer.start;
          decoder.decode(new EncodedVideoChunk({
            type: s.key ? 'key' : 'delta', timestamp: Math.round(s.t * 1e6), data: buffer.bytes.subarray(at, at + s.size),
          }));
          next++;
        }
        if (next >= samples.length && !flushed) {
          flushed = decoder.flush().then(() => { flushDone = true; nudge(); }, (err) => { failed = err; nudge(); });
        }
        if (frames.length) {
          const frame = frames.shift();
          try {
            const t = frame.timestamp / 1e6;
            if (t >= 0 && wants(t)) await look(t, this.draw(frame));
          } finally {
            frame.close();
          }
          continue;
        }
        if (flushDone) break;
        await new Promise((resolve) => {
          wake = resolve;
          setTimeout(nudge, 20); // (also when the decoder takes chunks again)
        });
      }
    } finally {
      for (const f of frames) f.close();
      if (decoder.state !== 'closed') decoder.close();
    }
  }
}
