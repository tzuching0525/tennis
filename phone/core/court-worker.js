// The court looked for on a thread of its own (app.js courtReader): a
// picture ({ t, pixels: RGBA bytes, w, h }) in, the court found
// (court.js findCourt) out.
import { findCourt } from './court.js';

self.onmessage = ({ data: m }) => {
  const court = findCourt({ data: new Uint8ClampedArray(m.pixels), width: m.w, height: m.h });
  self.postMessage({ t: m.t, court: { found: court.found, H: court.H, score: court.score } });
};
