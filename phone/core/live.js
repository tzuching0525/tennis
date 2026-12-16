// Shot analysis while the camera is running.
//
// Every half second the last WINDOW_S seconds of poses are put on an even
// time grid and analysed like a video. A swing is reported once it is
// FINAL_DELAY_S old: by then its follow-through and the checks that look
// after it (recovery, a stronger swing right after) are in the window. Once
// the session has had serves, a much slower swing waits longer (up to the
// config's serve_routine_s): it may be the ball bounced before the next serve,
// which the serve rules out when it comes.

import {
  analyze, cleanPose, DEFAULT_CONFIG, detectOrientation, estimateView, isServe, labelKey, MAX_WRIST_MS,
  needsCorrection, rateByMotion, resample, shotLabel, standardView, usualPlace,
} from './analysis.js';

export const ANALYSIS_FPS = 30; // the grid the poses are put on
export const WINDOW_S = 12; // the serve routine (8 s) plus MIN_HISTORY_S, and some
export const UPDATE_EVERY_S = 0.5;
export const FINAL_DELAY_S = 1.6;
export const MIN_HISTORY_S = 3; // before a swing, so the preparation check has data
// Racket arm, forehand side, camera angle and where the player usually stands
// (analysis.usualPlace): from the last minute, judged
// again every half second during the first minute (each new swing helps),
// then every 5 seconds. Nothing is reported before MIN_ORIENTATION_S.
export const ORIENTATION_EVERY_S = 5;
export const ORIENTATION_HISTORY_S = 60;
export const MIN_ORIENTATION_S = 3;
const KEEP_S = 90;

export class LiveAnalyzer {
  // onShot(shot, allShots) is called for every new swing.
  constructor({ cfg = DEFAULT_CONFIG, width, height, onShot = () => {} }) {
    Object.assign(this, { cfg, width, height, onShot });
    this.frames = []; // { t, pts: Float32Array(26) | null, world }
    this.shots = [];
    this.start = null;
    this.lastUpdate = -Infinity;
    this.lastOrientation = -Infinity;
    this.orientation = null;
    this.view = null; // camera angle (analysis.estimateView), from the same history
    this.viewCorrected = false;
    this.usual = null; // where the player usually stands, from the same history
    this.lastFinal = -Infinity;
  }

  push(t, pts, world = null) {
    if (this.start === null) this.start = t;
    this.frames.push({ t, pts, world });
    if (t - this.lastUpdate >= UPDATE_EVERY_S) {
      this.lastUpdate = t;
      this.update(t);
    }
  }

  // Swings found while recording but not yet reported (the last 1.6 s).
  update(now, flush = false) {
    while (this.frames.length && this.frames[0].t < now - KEEP_S) this.frames.shift();
    const early = now - this.start < ORIENTATION_HISTORY_S;
    if (early || flush || now - this.lastOrientation >= ORIENTATION_EVERY_S) {
      this.lastOrientation = now;
      const t0 = Math.max(this.start, now - ORIENTATION_HISTORY_S);
      const seq = this.grid(t0, now);
      if (now - this.start >= MIN_ORIENTATION_S) {
        // As analysis.analyze does, but over the longer history.
        const cfg = this.cfg;
        this.view = cfg.view_correction !== 'off' ? estimateView(seq) : null;
        this.viewCorrected = !!this.view && (cfg.view_correction === 'on' || needsCorrection(this.view, cfg));
        const seen = this.viewCorrected ? standardView(seq, this.view) : seq;
        this.orientation = detectOrientation(cleanPose(seen, cfg), cfg);
        this.usual = usualPlace(seq);
      }
    }
    if (!this.orientation) return [];
    const t0 = Math.max(this.start, now - WINDOW_S);
    const seq = this.grid(t0, now);
    if (seq.n < ANALYSIS_FPS) return [];
    const result = analyze(seq, this.cfg, { orientation: this.orientation, view: this.view, usual: this.usual });
    const fresh = [];
    const serveSpeed = this.serveSpeed();
    const waiting = []; // slower swings that may be a serve's routine
    for (const shot of result.shots) {
      const t = t0 + shot.features.contact_frame / ANALYSIS_FPS;
      const settled = flush || now - t >= FINAL_DELAY_S;
      const history = t - t0 >= MIN_HISTORY_S || t0 === this.start;
      if (!settled || !history || t <= this.lastFinal + 0.5) continue;
      const overhead = shot.stroke === 'serve' || shot.stroke === 'overhead';
      if (!flush && !overhead && serveSpeed !== null && now - t < this.cfg.serve_routine_s
          && !(shot.swing_speed_ms > this.cfg.serve_routine_ratio * serveSpeed)) {
        waiting.push([shot, t]);
        continue;
      }
      // A later swing that counts: those before it were not leading up to a serve.
      for (const [w, tw] of waiting) fresh.push(this.finalize(w, tw, seq));
      waiting.length = 0;
      fresh.push(this.finalize(shot, t, seq));
    }
    return fresh;
  }

  // The session's typical serve (or smash) wrist speed, or null before the first.
  serveSpeed() {
    const v = this.shots.filter((s) => s.stroke === 'serve' || s.stroke === 'overhead')
      .map((s) => s.swing_speed_ms).filter(Number.isFinite).map((x) => Math.min(x, MAX_WRIST_MS))
      .sort((a, b) => a - b);
    return v.length ? v[Math.floor(v.length / 2)] : null;
  }

  // Stop: report the swings still waiting for their follow-through.
  finish(now) {
    return this.update(now, true);
  }

  grid(t0, t1) {
    const frames = this.frames.filter((f) => f.t >= t0 - 0.3 && f.t <= t1 + 0.3);
    return resample(frames, ANALYSIS_FPS, this.width, this.height, t0, t1);
  }

  finalize(shot, t, seq) {
    if (shot.stroke === 'serve' || shot.stroke === 'overhead') {
      // pipeline.analyze's rule, over the whole session rather than the window.
      relabel(shot, isServe(t, shot.swing_speed_ms, this.shots, this.cfg) ? 'serve' : 'overhead');
    }
    shot.index = this.shots.length;
    shot.time_s = t;
    shot.wrist = wristTrack(seq, shot, this.orientation);
    this.lastFinal = t;
    this.shots.push(shot);
    rateByMotion(this.shots);
    this.onShot(shot, this.shots);
    return shot;
  }
}

function relabel(shot, stroke) {
  if (shot.stroke === stroke) return;
  shot.stroke = stroke;
  shot.key = labelKey(stroke, null, null);
  shot.label_zh = shotLabel(stroke, null, null, 'zh');
  shot.label_en = shotLabel(stroke, null, null, 'en');
}

// The racket wrist from start to end of the swing, for drawing its path.
function wristTrack(seq, shot, orientation) {
  const name = `${orientation.racket_arm}_wrist`;
  const out = [];
  for (let i = shot.features.start_frame; i <= shot.features.end_frame; i++) {
    const x = seq.joints[name].x[i]; const y = seq.joints[name].y[i];
    if (Number.isFinite(x)) out.push([x, y]);
  }
  return out;
}
