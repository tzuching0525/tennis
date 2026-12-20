// The ball finder (ball.js) on a thread of its own: the video analysis hands
// it each frame's pixels and finds the poses meanwhile, instead of doing one
// after the other.
//
// Messages in: { type: 'start', width, height } (the video's size),
// { type: 'frame', t, pixels: ArrayBuffer (RGBA), w, h } (the frame scaled to
// the finder's size), { type: 'finish' }. Out: { type: 'ready' } after start,
// { type: 'done', ms } after each frame, { type: 'frames', frames } after finish.

import { BallFinder } from './ball.js';

let finder = null;

self.onmessage = ({ data: m }) => {
  if (m.type === 'start') {
    finder = new BallFinder(m.width, m.height);
    self.postMessage({ type: 'ready' });
  } else if (m.type === 'frame') {
    const clock = performance.now();
    finder.add(m.t, { data: new Uint8ClampedArray(m.pixels), width: m.w, height: m.h });
    self.postMessage({ type: 'done', ms: performance.now() - clock });
  } else if (m.type === 'finish') {
    self.postMessage({ type: 'frames', frames: finder.finish() });
  }
};
