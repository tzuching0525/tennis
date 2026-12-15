// The phone app: live analysis from the camera, analysis of a video from the
// photo library, a scoreboard, saved sessions and settings. Everything runs
// on the phone; nothing is uploaded.

import {
  DEFAULT_CONFIG, JOINT_NAMES, SKELETON_EDGES, analyze, labelOptions, resample,
} from './core/analysis.js';
import { ANALYSIS_FPS, LiveAnalyzer } from './core/live.js';
import { PoseEngine } from './core/pose-engine.js';
import { videoImpacts } from './core/sound.js';
import { BallFinder } from './core/ball.js';
import { GITHUB_API, checkRepo, parseRepo, uploadFile, uploadPath } from './core/github.js';
import { Match } from './core/scoring.js';

export const APP_VERSION = '0.1.0';
const $ = (id) => document.getElementById(id);
const params = new URLSearchParams(location.search);

// ------------------------------------------------------------------ storage
const store = {
  get(key, fallback) {
    try {
      const v = localStorage.getItem(key);
      return v === null ? fallback : JSON.parse(v);
    } catch { return fallback; }
  },
  set(key, value) {
    try { localStorage.setItem(key, JSON.stringify(value)); } catch { /* full or private mode */ }
  },
};

const SETTINGS_KEY = 'tennis-phone-settings';
const SESSIONS_KEY = 'tennis-phone-sessions';
const MATCH_KEY = 'tennis-phone-match';
// impactSound replaced sound (on by default before): bouncing the ball on the
// strings before a serve sounds like a hit, so the ball is looked for instead.
const settings = {
  hand: 'auto', model: 'full', view: 'auto', impactSound: false, ball: true, servesOnly: false,
  voice: true, saySpeed: true, sayScore: true, speedScale: 1,
  ...store.get(SETTINGS_KEY, {}),
};
delete settings.sound;
const saveSettings = () => store.set(SETTINGS_KEY, settings);
// Where "上傳到 GitHub" saves the analysis data: kept apart from the settings,
// which go into that file, so the token is never uploaded.
const GITHUB_KEY = 'tennis-phone-github';
const github = { repo: '', token: '', ...store.get(GITHUB_KEY, {}) };
// Tests point the uploads at a stand-in on this computer (never elsewhere).
const testApi = params.get('githubApi');
const githubApi = testApi && /^http:\/\/(127\.0\.0\.1|localhost)(:\d+)?\//.test(testApi) ? testApi.replace(/\/$/, '') : GITHUB_API;
function githubTarget() {
  const repo = parseRepo(github.repo);
  if (!repo || !github.token.trim()) throw new Error('請先到「設定」填好 GitHub 儲存庫和權杖');
  return { api: githubApi, repo, token: github.token };
}

function analysisConfig() {
  return {
    ...DEFAULT_CONFIG, handedness: settings.hand, view_correction: settings.view,
    use_sound: settings.impactSound, use_ball: settings.ball, serves_only: settings.servesOnly,
  };
}

const NOT_A_SHOT = 'none';
const LABELS = labelOptions();
const labelOf = (key) => (key === NOT_A_SHOT ? '不是擊球' : (LABELS.find((o) => o.key === key) || {}).label || key);

// Estimated ball speed as shown: the player's own correction applied.
const shownSpeed = (shot) => (shot.ball_speed_kmh == null ? null : shot.ball_speed_kmh * settings.speedScale);
const fmt = (v, digits = 0) => (v == null || !Number.isFinite(v) ? '—' : v.toFixed(digits));

// --------------------------------------------------------------------- tabs
function showTab(name) {
  for (const b of document.querySelectorAll('.tabs button')) {
    b.setAttribute('aria-selected', String(b.dataset.tab === name));
  }
  for (const s of document.querySelectorAll('.tab')) s.hidden = s.id !== `tab-${name}`;
  if (name === 'history') renderHistory();
  if (name === 'score') renderScore();
}
for (const b of document.querySelectorAll('.tabs button')) b.addEventListener('click', () => showTab(b.dataset.tab));

// ------------------------------------------------------------------- engine
let enginePromise = null;
let engineModel = null;

function getEngine() {
  if (!enginePromise || engineModel !== settings.model) {
    if (enginePromise) enginePromise.then((e) => e.close()).catch(() => {});
    engineModel = settings.model;
    const pill = $('engine-pill');
    pill.hidden = false;
    pill.textContent = '模型載入中…';
    enginePromise = PoseEngine.create({ model: settings.model }).then((engine) => {
      pill.textContent = engine.delegate === 'GPU' ? 'GPU' : 'CPU（較慢）';
      return engine;
    }).catch((err) => {
      enginePromise = null;
      pill.textContent = '模型載入失敗';
      throw err;
    });
  }
  return enginePromise;
}

// ----------------------------------------------------------------- drawing
// Where the video's pixels are drawn inside its element (object-fit: contain).
function fitCanvas(canvas, vw, vh) {
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth;
  const h = canvas.clientHeight;
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  const s = vw && vh ? Math.min(w / vw, h / vh) : 1;
  return { ctx, s, x0: (w - vw * s) / 2, y0: (h - vh * s) / 2, w };
}

const EDGE_INDEX = SKELETON_EDGES.map(([a, b]) => [JOINT_NAMES.indexOf(a), JOINT_NAMES.indexOf(b)]);

// joints: (k) => [x, y] in video pixels or null, k indexing JOINT_NAMES.
function drawSkeleton(view, joint, color = '#3ee07a') {
  const { ctx, s, x0, y0, w } = view;
  ctx.strokeStyle = color;
  ctx.lineWidth = Math.max(2, w / 260);
  ctx.lineCap = 'round';
  for (const [a, b] of EDGE_INDEX) {
    const pa = joint(a);
    const pb = joint(b);
    if (!pa || !pb) continue;
    ctx.beginPath();
    ctx.moveTo(x0 + pa[0] * s, y0 + pa[1] * s);
    ctx.lineTo(x0 + pb[0] * s, y0 + pb[1] * s);
    ctx.stroke();
  }
}

function drawPath(view, points, contact = null) {
  const { ctx, s, x0, y0, w } = view;
  if (points.length > 1) {
    ctx.strokeStyle = 'rgba(223, 242, 74, 0.95)';
    ctx.lineWidth = Math.max(3, w / 180);
    ctx.lineJoin = 'round';
    ctx.beginPath();
    points.forEach(([x, y], i) => (i ? ctx.lineTo(x0 + x * s, y0 + y * s) : ctx.moveTo(x0 + x * s, y0 + y * s)));
    ctx.stroke();
  }
  if (contact) {
    ctx.fillStyle = '#fff';
    ctx.beginPath();
    ctx.arc(x0 + contact[0] * s, y0 + contact[1] * s, Math.max(5, w / 110), 0, 2 * Math.PI);
    ctx.fill();
  }
}

function showBanner(el, shot) {
  if (!shot) { el.hidden = true; return; }
  el.hidden = false;
  const speed = shownSpeed(shot);
  const score = shot.rating && shot.rating.score;
  el.replaceChildren(shot.label_zh);
  const small = document.createElement('small');
  small.textContent = [speed != null ? `約 ${fmt(speed)} km/h` : '', score != null ? `${fmt(score)} 分` : '']
    .filter(Boolean).join(' · ');
  if (small.textContent) el.append(small);
}

// ------------------------------------------------------------------ speech
let voice = null;
function pickVoice() {
  const voices = window.speechSynthesis ? speechSynthesis.getVoices() : [];
  voice = voices.find((v) => v.lang === 'zh-TW') || voices.find((v) => v.lang.startsWith('zh')) || null;
}
if (window.speechSynthesis) {
  pickVoice();
  speechSynthesis.addEventListener?.('voiceschanged', pickVoice);
}

function say(text) {
  if (!settings.voice || !window.speechSynthesis || !text) return;
  const u = new SpeechSynthesisUtterance(text);
  u.lang = 'zh-TW';
  if (voice) u.voice = voice;
  u.rate = 1.1;
  speechSynthesis.cancel();
  speechSynthesis.speak(u);
}

// iOS speaks only after speech was started by a tap.
function unlockSpeech() {
  if (!window.speechSynthesis) return;
  const u = new SpeechSynthesisUtterance(' ');
  u.volume = 0;
  speechSynthesis.speak(u);
}

function shotSpeech(shot) {
  const parts = [shot.label_zh];
  const speed = shownSpeed(shot);
  if (settings.saySpeed && speed != null) parts.push(`約${Math.round(speed)}公里`);
  const score = shot.rating && shot.rating.score;
  if (settings.sayScore && score != null) parts.push(`${Math.round(score)}分`);
  return parts.join('，');
}

// ---------------------------------------------------------------- wake lock
let wakeLock = null;
async function keepAwake(on) {
  try {
    if (on && 'wakeLock' in navigator && !wakeLock) {
      wakeLock = await navigator.wakeLock.request('screen');
      wakeLock.addEventListener('release', () => { wakeLock = null; });
    } else if (!on && wakeLock) {
      await wakeLock.release();
      wakeLock = null;
    }
  } catch { /* not allowed: the screen may dim */ }
}

// ------------------------------------------------------------------ sessions
function loadSessions() { return store.get(SESSIONS_KEY, []); }

function saveSession(session) {
  const all = loadSessions().filter((s) => s.id !== session.id);
  all.unshift(session);
  store.set(SESSIONS_KEY, all.slice(0, 100));
}

function sessionShot(shot) {
  return {
    t: Math.round(shot.time_s * 100) / 100,
    key: shot.key,
    label: shot.label_zh,
    speed: shot.ball_speed_kmh == null ? null : Math.round(shownSpeed(shot)),
    score: shot.rating && shot.rating.score != null ? Math.round(shot.rating.score) : null,
    ball: shot.ball_seen ?? null, // the ball seen leaving the racket
    fixed: shot.fixed || null,
  };
}

function describeView(view, corrected) {
  if (!view || !Number.isFinite(view.yaw_deg)) return '';
  const where = `相機偏離正面/背面約 ${Math.round(view.side_on_deg)}°、俯角約 ${Math.round(view.elev_deg)}°`;
  return corrected ? `${where}，已自動校正視角` : where;
}

function summaryStats(shots) {
  const real = shots.filter((s) => (s.fixed || s.key) !== NOT_A_SHOT);
  const counts = new Map();
  for (const s of real) {
    const key = s.fixed || s.key;
    counts.set(key, (counts.get(key) || 0) + 1);
  }
  const top = [...counts.entries()].sort((a, b) => b[1] - a[1]).slice(0, 4);
  const mean = (xs) => (xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : null);
  const speeds = (pred) => real.filter((s) => pred(s.fixed || s.key)).map((s) => s.speed).filter((v) => v != null);
  return {
    count: real.length,
    top,
    groundSpeed: mean(speeds((k) => k.startsWith('groundstroke'))),
    serveSpeed: mean(speeds((k) => k.startsWith('serve'))),
    maxServe: Math.max(...speeds((k) => k.startsWith('serve')), -Infinity),
    score: mean(real.map((s) => s.score).filter((v) => v != null)),
  };
}

function renderSummary(el, shots, extra = '') {
  const st = summaryStats(shots);
  el.replaceChildren();
  const grid = document.createElement('div');
  grid.className = 'stats';
  const stat = (value, name) => {
    const d = document.createElement('div');
    d.className = 'stat';
    const b = document.createElement('b');
    b.textContent = value;
    const span = document.createElement('span');
    span.textContent = name;
    d.append(b, span);
    grid.append(d);
  };
  stat(String(st.count), '擊球數');
  stat(fmt(st.score), '平均分數');
  stat(fmt(st.groundSpeed), '落地球估計 km/h');
  stat(fmt(st.serveSpeed), '發球估計 km/h');
  el.append(grid);
  if (st.top.length) {
    const p = document.createElement('p');
    p.className = 'tip';
    p.textContent = st.top.map(([k, n]) => `${labelOf(k)} ${n}`).join('、');
    el.append(p);
  }
  if (extra) {
    const p = document.createElement('p');
    p.className = 'tip';
    p.textContent = extra;
    el.append(p);
  }
}

// One shot as a list row; onFix(key) when the player corrects the label.
function shotRow(shot, { onFix, onClick } = {}) {
  const li = document.createElement('li');
  const time = document.createElement('span');
  time.className = 'time';
  time.textContent = `${shot.t.toFixed(1)}s`;
  if (shot.ball) {
    const tag = document.createElement('small');
    tag.className = 'ball-tag';
    tag.textContent = '看到球';
    time.append(tag);
  }
  const label = document.createElement('span');
  label.className = 'label';
  if (onFix) {
    const sel = document.createElement('select');
    for (const o of [...LABELS, { key: NOT_A_SHOT, label: '不是擊球' }]) {
      const opt = document.createElement('option');
      opt.value = o.key;
      opt.textContent = o.label;
      sel.append(opt);
    }
    sel.value = shot.fixed || shot.key;
    sel.classList.toggle('fixed', !!shot.fixed);
    sel.addEventListener('click', (e) => e.stopPropagation());
    sel.addEventListener('change', () => {
      shot.fixed = sel.value === shot.key ? null : sel.value;
      sel.classList.toggle('fixed', !!shot.fixed);
      onFix(shot);
    });
    label.append(sel);
  } else {
    label.textContent = labelOf(shot.fixed || shot.key);
  }
  const speed = document.createElement('span');
  speed.className = 'speed';
  speed.innerHTML = `${fmt(shot.speed)}<small>km/h 估計</small>`;
  const score = document.createElement('span');
  score.className = 'score';
  score.innerHTML = `${fmt(shot.score)}<small>分</small>`;
  li.append(time, label, speed, score);
  if (onClick) li.addEventListener('click', onClick);
  return li;
}

// --------------------------------------------------------------------- live
const live = {
  running: false, stream: null, analyzer: null, engine: null, session: null,
  frames: 0, found: 0, last: null, lastShot: null, lastShotAt: -Infinity, fpsTimes: [],
};

async function startLive() {
  $('live-error').hidden = true;
  unlockSpeech();
  $('live-start').disabled = true;
  try {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      throw new Error('這個瀏覽器不能使用相機（需要 https 網址，iPhone 請用 Safari）。');
    }
    live.stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: { facingMode: { ideal: 'environment' }, width: { ideal: 1920 }, height: { ideal: 1080 }, frameRate: { ideal: 30 } },
    });
    const cam = $('camera');
    cam.srcObject = live.stream;
    await cam.play();
    $('live-status').textContent = '模型載入中…';
    live.engine = await getEngine();
    live.engine.reset();
  } catch (err) {
    stopStream();
    $('live-start').disabled = false;
    $('live-status').textContent = '';
    showError('live-error', err);
    return;
  }
  const cam = $('camera');
  live.running = true;
  live.frames = 0; live.found = 0; live.last = null; live.lastShot = null; live.fpsTimes = [];
  live.session = {
    id: `live-${Date.now()}`, kind: 'live', name: '即時分析', date: new Date().toISOString(), shots: [], view: null,
  };
  live.started = performance.now();
  live.analyzer = new LiveAnalyzer({
    cfg: analysisConfig(), width: cam.videoWidth, height: cam.videoHeight, onShot: onLiveShot,
  });
  $('live-start').hidden = true;
  $('live-start').disabled = false;
  $('live-stop').hidden = false;
  $('live-tip').hidden = true;
  $('live-summary').hidden = true;
  $('live-shots').replaceChildren();
  keepAwake(true);
  requestFrame(cam, onLiveFrame);
}

function requestFrame(video, fn) {
  if (video.requestVideoFrameCallback) video.requestVideoFrameCallback(fn);
  else requestAnimationFrame((now) => fn(now, null));
}

function onLiveFrame(now) {
  if (!live.running) return;
  const cam = $('camera');
  const t = now / 1000;
  let r = null;
  try {
    r = live.engine.detect(cam, cam.videoWidth, cam.videoHeight, t);
  } catch (err) {
    console.error(err);
  }
  live.frames++;
  if (r) live.found++;
  live.last = r;
  live.analyzer.push(t, r ? r.joints : null, r ? r.world : null);
  live.fpsTimes.push(now);
  while (live.fpsTimes.length && live.fpsTimes[0] < now - 2000) live.fpsTimes.shift();
  drawLive(t);
  requestFrame(cam, onLiveFrame);
}

function drawLive(t) {
  const cam = $('camera');
  const view = fitCanvas($('live-overlay'), cam.videoWidth, cam.videoHeight);
  const r = live.last;
  if (r) {
    drawSkeleton(view, (k) => [r.joints[2 * k], r.joints[2 * k + 1]]);
  }
  const shot = live.lastShot;
  const recent = shot && t - live.lastShotAt < 2.5;
  if (recent && shot.wrist) drawPath(view, shot.wrist);
  showBanner($('live-banner'), recent ? shot : null);
  const fps = live.fpsTimes.length / 2;
  const a = live.analyzer;
  const where = a && a.view ? ` · ${a.viewCorrected ? '視角已校正' : '視角正常'}` : '';
  $('live-status').textContent = r ? `偵測中 ${fps.toFixed(0)} fps${where}` : `找不到球員 · ${fps.toFixed(0)} fps`;
}

function onLiveShot(shot, all) {
  live.lastShot = shot;
  live.lastShotAt = live.analyzer.lastUpdate; // when it is announced, 1.6 s after contact
  shot.t = shot.time_s - live.analyzer.start;
  say(shotSpeech(shot));
  // Earlier scores move a little as the player's own norm builds up.
  live.session.shots = all.map((s) => ({ ...sessionShot(s), t: Math.round((s.time_s - live.analyzer.start) * 100) / 100 }));
  live.session.view = describeView(live.analyzer.view, live.analyzer.viewCorrected);
  renderLiveShots();
}

function renderLiveShots() {
  const list = $('live-shots');
  list.replaceChildren(...live.session.shots.slice().reverse().map((s) => shotRow(s, {
    onFix: () => { if (!live.running) saveSession(live.session); },
  })));
}

function stopStream() {
  if (live.stream) for (const track of live.stream.getTracks()) track.stop();
  live.stream = null;
  $('camera').srcObject = null;
}

function stopLive() {
  if (!live.running) return;
  live.running = false;
  const end = performance.now() / 1000;
  live.analyzer.finish(end);
  stopStream();
  keepAwake(false);
  $('live-stop').hidden = true;
  $('live-start').hidden = false;
  $('live-banner').hidden = true;
  $('live-status').textContent = '';
  fitCanvas($('live-overlay'), 1, 1);
  const s = live.session;
  s.duration_s = Math.round(end - (live.started / 1000));
  s.detected = live.frames ? live.found / live.frames : 0;
  if (s.shots.length) saveSession(s);
  $('live-summary').hidden = false;
  const found = `找到球員的畫面 ${Math.round(100 * s.detected)}%`;
  renderSummary($('live-summary'), s.shots, [s.view, found].filter(Boolean).join('；'));
  renderLiveShots();
  reportTest({ mode: 'live', frames: live.frames, found: live.found, delegate: live.engine.delegate,
    view: s.view, shots: s.shots });
}

$('live-start').addEventListener('click', startLive);
$('live-stop').addEventListener('click', stopLive);
document.addEventListener('visibilitychange', () => {
  if (document.visibilityState === 'visible' && live.running) keepAwake(true);
});

// -------------------------------------------------------------------- video
const vid = {
  result: null, shots: [], session: null, url: null, current: -1, seeking: false, wasPlaying: false,
  analysed: null, // { w, h, fps, duration, frames, balls }: what the analysis saw, for the ball marks and the data file
};

function showError(id, err) {
  const el = $(id);
  el.hidden = false;
  el.textContent = `出了問題：${err && err.message ? err.message : err}`;
  console.error(err);
}

async function analyzeVideoFile(file) {
  $('video-error').hidden = true;
  $('video-results').hidden = true;
  $('video-stage').hidden = true;
  $('video-progress').hidden = false;
  $('video-bar').value = 0;
  $('video-progress-text').textContent = '載入模型…';
  const player = $('player');
  if (vid.url) URL.revokeObjectURL(vid.url);
  vid.url = URL.createObjectURL(file);
  player.src = vid.url;
  player.muted = true;
  player.controls = false;
  keepAwake(true);
  try {
    const engine = await getEngine();
    engine.reset();
    await new Promise((resolve, reject) => {
      if (player.readyState >= 1) resolve();
      player.onloadedmetadata = resolve;
      player.onerror = () => reject(new Error('無法讀取這個影片'));
    });
    $('video-stage').hidden = false;
    // The soundtrack is read alongside (it takes a second or two).
    const heard = settings.impactSound ? videoImpacts(file).catch((err) => { console.warn(err); return null; })
      : Promise.resolve(null);
    const balls = settings.ball ? ballFinder(player) : null;
    const { frames, frameInterval } = await decodePoses(player, engine, balls);
    const w = player.videoWidth; const h = player.videoHeight;
    // At most ANALYSIS_FPS, as the Python web page does (and as the learned
    // models were trained).
    const fps = Math.max(10, Math.round(100 / frameInterval) / 100);
    const seq = resample(frames, fps, w, h, 0, player.duration);
    const ballFrames = balls && balls.finish();
    const result = analyze(seq, analysisConfig(), { impacts: await heard, balls: ballFrames });
    vid.analysed = { w, h, fps, duration: player.duration, frames, balls: ballFrames };
    showVideoResult(file.name, result, frames);
    return { result, frames, balls: ballFrames };
  } catch (err) {
    showError('video-error', err);
    return { error: String(err && err.message ? err.message : err) };
  } finally {
    $('video-progress').hidden = true;
    keepAwake(false);
  }
}

function seekTo(player, t) {
  return new Promise((resolve) => {
    player.onseeked = () => { player.onseeked = null; resolve(); };
    player.currentTime = t;
  });
}

// Looks for the ball around the player in the frames the pose model gets
// (ball.js): the region is drawn from the video, scaled down, on a canvas.
function ballFinder(player) {
  const canvas = document.createElement('canvas');
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  return new BallFinder(player.videoWidth, player.videoHeight, (box) => {
    if (canvas.width !== box.w || canvas.height !== box.h) { canvas.width = box.w; canvas.height = box.h; }
    ctx.drawImage(player, box.x0, box.y0, box.width, box.height, 0, 0, box.w, box.h);
    return ctx.getImageData(0, 0, box.w, box.h);
  });
}

// Plays the video (slowly enough for the pose model) and finds the player in
// the frames it gets, at most ANALYSIS_FPS a second of video, then goes back
// for those it missed. Seeking is slow on a phone, so the playback rate is set
// for the pose model to keep up and few frames need it.
// balls (a BallFinder or null) is given the frames in time order: those
// filled in afterwards are skipped by it, except at the end.
// Returns { frames: [{ t, pts, world }] in time order, frameInterval: s }.
async function decodePoses(player, engine, balls = null) {
  const frames = [];
  const w = player.videoWidth; const h = player.videoHeight;
  const duration = player.duration;
  let cost = 0.05; // seconds per detection, averaged
  const detectAt = (t, withBall = true) => {
    const start = performance.now();
    const r = engine.detect(player, w, h, t);
    if (balls && withBall) balls.add(t, r ? r.points : null);
    cost = 0.8 * cost + 0.2 * ((performance.now() - start) / 1000);
    return { t, pts: r ? r.joints : null, world: r ? r.world : null };
  };
  const progress = (fraction, text) => {
    $('video-bar').value = fraction;
    $('video-progress-text').textContent = `${text} ${Math.round(100 * fraction)}%`;
  };

  // The first run on the GPU compiles its shaders and can take seconds:
  // do it before playing, or the start of the video goes by unanalysed.
  await seekTo(player, 0);
  detectAt(0, false);
  engine.reset();

  // The video's frame interval: time between callbacks over the number of
  // frames shown in between (callbacks skip frames when detection is slow).
  const intervals = [];
  let previous = null;
  // A playback rate at which the pose model keeps up with ANALYSIS_FPS frames
  // a second of video. Frames come late or are dropped when the page is busy,
  // so the rate is lowered by 15% whenever a wanted frame was skipped and
  // raised a little after each one that was not.
  const step = 1 / ANALYSIS_FPS;
  let share = 0.5;
  const rate = () => Math.max(0.1, Math.min(1, share / (ANALYSIS_FPS * cost)));
  let lastT = -Infinity;
  if (player.requestVideoFrameCallback) {
    player.playbackRate = rate();
    let playing = true; // a callback still pending at the end would also fire on every later seek
    await new Promise((resolve, reject) => {
      const onFrame = (now, meta) => {
        if (!playing) return;
        if (previous && meta.presentedFrames > previous.presentedFrames && meta.mediaTime > previous.mediaTime) {
          intervals.push((meta.mediaTime - previous.mediaTime) / (meta.presentedFrames - previous.presentedFrames));
        }
        previous = meta;
        // Frames closer than the analysis step to the last one are skipped
        // (a 60 fps video is analysed at 30).
        if (meta.mediaTime - lastT >= 0.9 * step) {
          const frameStep = Math.max(step, intervals.length ? intervals[intervals.length - 1] : step);
          const skipped = lastT > -Infinity && meta.mediaTime - lastT > 1.6 * frameStep;
          share = skipped ? Math.max(0.1, 0.85 * share) : Math.min(1, share + 0.002);
          lastT = meta.mediaTime;
          frames.push(detectAt(meta.mediaTime));
          player.playbackRate = rate();
        }
        progress(meta.mediaTime / duration, '分析中…');
        if (!player.ended) player.requestVideoFrameCallback(onFrame);
      };
      player.requestVideoFrameCallback(onFrame);
      player.onended = () => { playing = false; resolve(); };
      player.play().catch(reject);
    });
    player.onended = null;
    player.pause();
    player.playbackRate = 1;
  }

  // Frames skipped while playing (or all of them without
  // requestVideoFrameCallback): seek to each one. A single frame missing
  // between two analysed ones is left to interpolation.
  const times = frames.map((f) => f.t);
  const median = (xs) => xs.sort((a, b) => a - b)[Math.floor(xs.length / 2)];
  const diffs = times.slice(1).map((t, i) => t - times[i]).filter((d) => d > 1e-4);
  let dt = intervals.length ? median(intervals) : diffs.length ? Math.min(...diffs) : step;
  dt = Math.max(step, Math.min(0.1, dt));
  const missing = [];
  const edges = [-dt, ...times, duration];
  for (let i = 1; i < edges.length; i++) {
    if (edges[i] - edges[i - 1] < 2.5 * dt) continue;
    for (let t = edges[i - 1] + dt; t < edges[i] - 0.5 * dt; t += dt) missing.push(t);
  }
  let last = -Infinity;
  for (const [k, t] of missing.entries()) {
    if (t - last > 1.5 * dt) engine.reset(); // a new gap: find the player afresh
    last = t;
    await seekTo(player, Math.min(duration, t + 0.1 * dt));
    frames.push(detectAt(t));
    progress((k + 1) / missing.length, '補分析漏掉的畫面…');
  }
  frames.sort((a, b) => a.t - b.t);
  return { frames, frameInterval: dt };
}

// What the soundtrack did (pipeline.by_sound).
function soundNote(check) {
  if (!check) return settings.impactSound ? '讀不到影片的聲音，只用動作判斷' : '';
  if (!check.used) return '影片裡聽不到擊球聲，只用動作判斷';
  return `用擊球聲確認了 ${check.confirmed} 次揮拍，略過 ${check.dropped} 次沒有擊球聲的動作`;
}

// What the ball did (pipeline.by_ball).
function ballNote(check) {
  if (!check) return '';
  if (!check.used) {
    const n = check.confirmed + check.dropped;
    return `影片裡看不清楚球被打出去（${n} 次揮拍只看到 ${check.confirmed} 次），只用動作判斷`;
  }
  return `看到 ${check.confirmed} 次揮拍把球打出去，略過 ${check.dropped} 次沒打到球的動作`;
}

const notesOf = (s) => [s.view, s.ball, s.sound].filter(Boolean).join('；');

function showVideoResult(name, result, frames) {
  vid.result = result;
  vid.shots = result.shots.map((s) => ({ ...sessionShot(s), shot: s }));
  vid.session = {
    id: `video-${Date.now()}`, kind: 'video', name, date: new Date().toISOString(),
    view: describeView(result.view, result.view_corrected), sound: soundNote(result.sound),
    ball: ballNote(result.ball),
    shots: vid.shots.map(({ shot, ...rest }) => rest),
  };
  const detected = frames.length ? frames.filter((f) => f.pts).length / frames.length : 0;
  vid.session.detected = detected;
  saveSession(vid.session);
  $('video-results').hidden = false;
  const player = $('player');
  player.currentTime = 0;
  player.playbackRate = Number($('video-rate').value);
  renderVideoShots();
  const notes = [vid.session.view, `找到球員的畫面 ${Math.round(100 * detected)}%`, vid.session.ball, vid.session.sound];
  if (detected < 0.5) notes.push('球員在畫面中太小或被擋住時會漏抓：可以拍近一點，或讓球員占畫面高度 1/4 以上');
  renderSummary($('video-summary'), vid.session.shots, notes.filter(Boolean).join('；'));
  reportTest({ mode: 'video', frames: frames.length, found: frames.filter((f) => f.pts).length,
    view: vid.session.view, sound: result.sound, ball: result.ball, shots: vid.session.shots,
    poses: params.has('dump') ? frames.map((f) => [f.t, f.pts && Array.from(f.pts), f.world && Array.from(f.world)]) : undefined });
}

function jumpToShot(s) {
  const player = $('player');
  player.currentTime = Math.max(0, s.t - 1);
  player.play();
}

function renderVideoMarks() {
  const duration = $('player').duration;
  $('video-marks').replaceChildren(...vid.shots.map((s, i) => {
    const b = document.createElement('button');
    b.type = 'button';
    b.style.left = `${(100 * s.t) / duration}%`;
    b.title = `${s.t.toFixed(1)} s ${labelOf(s.fixed || s.key)}`;
    b.setAttribute('aria-label', b.title);
    b.hidden = s.fixed === NOT_A_SHOT;
    b.dataset.index = String(i);
    b.addEventListener('click', () => jumpToShot(s));
    return b;
  }));
}

function renderVideoShots() {
  renderVideoMarks();
  const list = $('video-shots');
  list.replaceChildren(...vid.shots.map((s, i) => {
    const li = shotRow(s, {
      onFix: () => {
        vid.session.shots[i].fixed = s.fixed;
        saveSession(vid.session);
        renderSummary($('video-summary'), vid.session.shots, notesOf(vid.session));
        renderVideoMarks();
      },
      onClick: () => jumpToShot(s),
    });
    li.dataset.index = String(i);
    return li;
  }));
}

// The ball candidates (ball.js) in the analysed frame nearest t that move
// (none at the same spot a frame or two before or after, as ball.hit counts
// them): hollow circles. pose: the analysed pose, for the torso length.
function drawBalls(view, t, pose) {
  const balls = vid.analysed && vid.analysed.balls;
  if (!balls || !balls.length) return;
  let k = 0; let hi = balls.length - 1;
  while (k < hi) { const mid = (k + hi) >> 1; if (balls[mid].t < t) k = mid + 1; else hi = mid; }
  if (k > 0 && Math.abs(balls[k - 1].t - t) < Math.abs(balls[k].t - t)) k--;
  if (Math.abs(balls[k].t - t) > 0.05) return;
  const i = Math.max(0, Math.min(pose.n - 1, Math.round(balls[k].t * pose.fps)));
  const j = pose.joints;
  const torso = Math.hypot((j.left_shoulder.x[i] + j.right_shoulder.x[i] - j.left_hip.x[i] - j.right_hip.x[i]) / 2,
    (j.left_shoulder.y[i] + j.right_shoulder.y[i] - j.left_hip.y[i] - j.right_hip.y[i]) / 2);
  const still = 0.1 * (Number.isFinite(torso) ? torso : 50);
  const near = [k - 2, k - 1, k + 1, k + 2].filter((n) => n >= 0 && n < balls.length).flatMap((n) => balls[n].blobs);
  const { ctx, s, x0, y0, w } = view;
  ctx.strokeStyle = '#ff8a00';
  ctx.lineWidth = Math.max(2, w / 220);
  for (const b of balls[k].blobs) {
    if (near.some((o) => Math.hypot(b.x - o.x, b.y - o.y) <= still)) continue;
    ctx.beginPath();
    ctx.arc(x0 + b.x * s, y0 + b.y * s, Math.max(7, w / 45), 0, 2 * Math.PI);
    ctx.stroke();
  }
}

function drawVideo() {
  const player = $('player');
  const r = vid.result;
  if (r && !$('video-results').hidden) {
    const view = fitCanvas($('video-overlay'), player.videoWidth, player.videoHeight);
    const pose = r.pose;
    const i = Math.max(0, Math.min(pose.n - 1, Math.round(player.currentTime * pose.fps)));
    drawSkeleton(view, (k) => {
      const p = pose.joints[JOINT_NAMES[k]];
      return Number.isFinite(p.x[i]) ? [p.x[i], p.y[i]] : null;
    });
    // The shot being played: wrist path and label.
    let active = -1;
    r.shots.forEach((s, k) => {
      if (i >= s.features.start_frame && i <= s.features.end_frame + Math.round(1.2 * pose.fps)) active = k;
    });
    if ($('video-ball-marks').checked) drawBalls(view, player.currentTime, pose);
    if (active >= 0) {
      const s = r.shots[active];
      const arm = s.features.hitting_wrist === 'other'
        ? (r.orientation.racket_arm === 'right' ? 'left' : 'right') : r.orientation.racket_arm;
      const p = pose.joints[`${arm}_wrist`];
      const path = [];
      for (let k = s.features.start_frame; k <= Math.min(i, s.features.end_frame); k++) {
        if (Number.isFinite(p.x[k])) path.push([p.x[k], p.y[k]]);
      }
      const c = s.features.contact_frame;
      drawPath(view, path, i >= c && Number.isFinite(p.x[c]) ? [p.x[c], p.y[c]] : null);
      showBanner($('video-banner'), i >= c ? s : null);
    } else {
      showBanner($('video-banner'), null);
    }
    if (active !== vid.current) {
      vid.current = active;
      for (const li of $('video-shots').children) li.classList.toggle('current', Number(li.dataset.index) === active);
      for (const b of $('video-marks').children) b.classList.toggle('current', Number(b.dataset.index) === active);
    }
    if (!vid.seeking && player.duration) $('video-seek').value = String(Math.round((1000 * player.currentTime) / player.duration));
    $('video-play').textContent = player.paused ? '▶ 播放' : '❚❚ 暫停';
    $('video-clock').textContent = `${player.currentTime.toFixed(1)} / ${fmt(player.duration, 1)} s`;
  }
  requestAnimationFrame(drawVideo);
}
requestAnimationFrame(drawVideo);

$('video-file').addEventListener('change', (e) => {
  const file = e.target.files && e.target.files[0];
  if (file) analyzeVideoFile(file);
  e.target.value = '';
});
$('video-play').addEventListener('click', () => {
  const player = $('player');
  if (player.paused) player.play(); else player.pause();
});
$('video-rate').addEventListener('change', () => { $('player').playbackRate = Number($('video-rate').value); });
// Dragging the seek bar: show the frame under the finger; playback resumes as it was.
$('video-seek').addEventListener('input', () => {
  const player = $('player');
  if (!vid.seeking) { vid.seeking = true; vid.wasPlaying = !player.paused; player.pause(); }
  if (player.duration) player.currentTime = (Number($('video-seek').value) / 1000) * player.duration;
});
$('video-seek').addEventListener('change', () => {
  vid.seeking = false;
  if (vid.wasPlaying) $('player').play();
});
$('player').addEventListener('click', () => {
  const player = $('player');
  if (!vid.result) return;
  if (player.paused) player.play(); else player.pause();
});

function download(filename, text, type) {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([text], { type }));
  a.download = filename;
  document.body.append(a);
  a.click();
  setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 1000);
}

function sessionCsv(session) {
  const rows = [['#', 'time_s', 'label', 'corrected', 'ball_speed_kmh_estimate', 'score']];
  session.shots.forEach((s, i) => rows.push([i + 1, s.t, labelOf(s.key), s.fixed ? labelOf(s.fixed) : '', s.speed ?? '', s.score ?? '']));
  return `﻿${rows.map((r) => r.map((v) => `"${String(v).replace(/"/g, '""')}"`).join(',')).join('\n')}\n`;
}

const stem = (name) => name.replace(/\.[^.]+$/, '');
$('video-csv').addEventListener('click', () => vid.session && download(`${stem(vid.session.name)}.csv`, sessionCsv(vid.session), 'text/csv'));
$('video-json').addEventListener('click', () => vid.session && download(`${stem(vid.session.name)}.json`, JSON.stringify(vid.session, null, 2), 'application/json'));

// What the analysis saw, without any picture: the player's joints in each
// analysed frame, the yellow spots that might be the ball, the shots (with the
// user's corrections) and the settings. For finding out why a video goes wrong.
function analysisData() {
  const a = vid.analysed;
  const round = (v, k) => (Number.isFinite(v) ? Math.round(v * k) / k : null);
  return {
    kind: 'tennis-phone-analysis', version: 1, app: APP_VERSION, name: vid.session.name, date: vid.session.date,
    width: a.w, height: a.h, fps: a.fps, duration: a.duration, joints: JOINT_NAMES,
    settings: { ...settings }, config: analysisConfig(),
    frames: a.frames.map((f) => [round(f.t, 1e4), f.pts && Array.from(f.pts, (v) => round(v, 10)),
      f.world && Array.from(f.world, (v) => round(v, 1e4))]),
    balls: a.balls && a.balls.map((f) => [round(f.t, 1e4),
      f.blobs.map((b) => [round(b.x, 10), round(b.y, 10), round(b.size, 1e3), round(b.aspect, 100)])]),
    ball: vid.result.ball, sound: vid.result.sound, view: vid.session.view,
    shots: vid.session.shots,
  };
}
$('video-data').addEventListener('click', () => vid.session && vid.analysed && download(
  `${stem(vid.session.name)}-analysis.json`, JSON.stringify(analysisData()), 'application/json'));

// The same data into the user's GitHub repository (again after correcting
// shots: the file is replaced).
$('video-upload').addEventListener('click', async () => {
  if (!vid.session || !vid.analysed) return;
  const status = $('video-upload-status');
  status.hidden = false;
  status.textContent = '上傳中…';
  $('video-upload').disabled = true;
  try {
    const target = githubTarget();
    const path = uploadPath(vid.session.name, vid.session.date);
    const out = await uploadFile(target, path, JSON.stringify(analysisData()), `Analysis of ${vid.session.name}`);
    status.textContent = `${out.updated ? '已更新' : '已上傳'}到 ${target.repo}：${out.path}`;
  } catch (err) {
    status.textContent = `上傳失敗：${err && err.message ? err.message : err}`;
  } finally {
    $('video-upload').disabled = false;
  }
});

// -------------------------------------------------------------------- score
let match = null;

function newMatch() {
  const bestOf = Number($('best-of').value);
  match = new Match({
    sets_to_win: (bestOf + 1) / 2, final_set: $('final-set').value, no_ad: $('no-ad').checked,
  }, Number($('first-server').value), [$('name-a').value || 'A', $('name-b').value || 'B']);
  store.set(MATCH_KEY, match.toJSON());
}

function loadMatch() {
  const saved = store.get(MATCH_KEY, null);
  try { match = saved ? Match.fromJSON(saved) : null; } catch { match = null; }
  if (!match) newMatch();
}

function renderScore() {
  if (!match) loadMatch();
  const s = match.s;
  const head = $('score-head');
  head.replaceChildren();
  const th = (text) => { const el = document.createElement('th'); el.textContent = text; head.append(el); };
  th('');
  s.sets.forEach((_, i) => th(`第${i + 1}盤`));
  if (s.winner === null) { th('局'); th(s.tiebreak === 'none' ? '分' : s.tiebreak === 'match' ? '搶十' : '搶七'); }
  const cells = match.pointCells();
  const body = $('score-body');
  body.replaceChildren();
  for (const p of [0, 1]) {
    const tr = document.createElement('tr');
    const name = document.createElement('td');
    name.className = 'name';
    name.textContent = match.names[p];
    if (s.winner === null && s.server === p) {
      const dot = document.createElement('span');
      dot.className = 'serve-dot';
      dot.title = '發球';
      name.append(dot);
    }
    if (s.winner === p) {
      const badge = document.createElement('span');
      badge.className = 'winner-badge';
      badge.textContent = '勝';
      name.append(badge);
    }
    tr.append(name);
    for (const set of s.sets) {
      const td = document.createElement('td');
      td.textContent = String(set[p]);
      td.className = set[p] > set[1 - p] ? 'won' : 'lost';
      tr.append(td);
    }
    if (s.winner === null) {
      const games = document.createElement('td');
      games.textContent = String(s.games[p]);
      const points = document.createElement('td');
      points.className = 'points';
      points.textContent = cells[p];
      tr.append(games, points);
    }
    body.append(tr);
  }
  $('score-text').textContent = match.scoreText();
  $('pt-a').textContent = `${match.names[0]} 得分`;
  $('pt-b').textContent = `${match.names[1]} 得分`;
  $('pt-a').disabled = $('pt-b').disabled = s.winner !== null;
  $('score-undo').disabled = !match.history.length;
}

function point(p) {
  if (!match || match.s.winner !== null) return;
  match.pointWonBy(p);
  store.set(MATCH_KEY, match.toJSON());
  renderScore();
}
$('pt-a').addEventListener('click', () => point(0));
$('pt-b').addEventListener('click', () => point(1));
$('score-undo').addEventListener('click', () => { match.undo(); store.set(MATCH_KEY, match.toJSON()); renderScore(); });
$('score-reset').addEventListener('click', () => {
  if (match && match.history.length && !confirm('清除目前的比分，用下面的設定開新比賽？')) return;
  newMatch();
  renderScore();
});

// ------------------------------------------------------------------ history
function renderHistory() {
  const list = $('history-list');
  const sessions = loadSessions();
  list.replaceChildren();
  if (!sessions.length) {
    const p = document.createElement('p');
    p.className = 'tip';
    p.textContent = '還沒有紀錄。即時分析結束或影片分析完成後會自動存在這支手機裡。';
    list.append(p);
  }
  for (const s of sessions) {
    const card = document.createElement('div');
    card.className = 'card session';
    const info = document.createElement('div');
    const title = document.createElement('div');
    title.textContent = `${s.kind === 'live' ? '🎾' : '🎬'} ${s.name}`;
    const meta = document.createElement('div');
    meta.className = 'meta';
    const st = summaryStats(s.shots);
    meta.textContent = `${new Date(s.date).toLocaleString('zh-TW')} · ${st.count} 拍 · 平均 ${fmt(st.score)} 分`;
    info.append(title, meta);
    const open = document.createElement('button');
    open.textContent = '查看';
    open.addEventListener('click', () => showSessionDetail(s));
    card.append(info, open);
    list.append(card);
  }
}

function showSessionDetail(s) {
  const el = $('history-detail');
  el.hidden = false;
  el.replaceChildren();
  const h = document.createElement('h2');
  h.textContent = `${s.name}（${new Date(s.date).toLocaleString('zh-TW')}）`;
  const summary = document.createElement('div');
  renderSummary(summary, s.shots, notesOf(s));
  const list = document.createElement('ol');
  list.className = 'shot-list';
  list.append(...s.shots.map((shot) => shotRow(shot)));
  const row = document.createElement('div');
  row.className = 'row';
  const csv = document.createElement('button');
  csv.textContent = '下載 CSV';
  csv.addEventListener('click', () => download(`${stem(s.name)}-${s.date.slice(0, 10)}.csv`, sessionCsv(s), 'text/csv'));
  const del = document.createElement('button');
  del.textContent = '刪除這筆';
  del.addEventListener('click', () => {
    if (!confirm('刪除這筆紀錄？')) return;
    store.set(SESSIONS_KEY, loadSessions().filter((x) => x.id !== s.id));
    el.hidden = true;
    renderHistory();
  });
  row.append(csv, del);
  el.append(h, summary, list, row);
  el.scrollIntoView({ behavior: 'smooth' });
}

$('history-export').addEventListener('click', () => download(`tennis-sessions-${new Date().toISOString().slice(0, 10)}.json`,
  JSON.stringify(loadSessions(), null, 2), 'application/json'));
$('history-clear').addEventListener('click', () => {
  if (!confirm('刪除這支手機上的所有分析紀錄？')) return;
  store.set(SESSIONS_KEY, []);
  $('history-detail').hidden = true;
  renderHistory();
});

// ----------------------------------------------------------------- settings
function bindSetting(id, key, parse = (v) => v) {
  const el = $(id);
  const isBox = el.type === 'checkbox';
  if (isBox) el.checked = !!settings[key]; else el.value = String(settings[key]);
  el.addEventListener('change', () => {
    settings[key] = isBox ? el.checked : parse(el.value);
    saveSettings();
  });
}
bindSetting('set-hand', 'hand');
bindSetting('set-model', 'model');
bindSetting('set-view', 'view');
bindSetting('set-ball', 'ball');
// Serve practice: one switch on the live and the video tab.
const servesBoxes = ['set-serves-only', 'set-serves-only-live'].map($);
for (const box of servesBoxes) {
  box.checked = !!settings.servesOnly;
  box.addEventListener('change', () => {
    settings.servesOnly = box.checked;
    for (const other of servesBoxes) other.checked = box.checked;
    saveSettings();
  });
}
for (const [id, key] of [['gh-repo', 'repo'], ['gh-token', 'token']]) {
  $(id).value = github[key];
  $(id).addEventListener('change', () => { github[key] = $(id).value.trim(); store.set(GITHUB_KEY, github); });
}
$('gh-test').addEventListener('click', async () => {
  const status = $('gh-status');
  status.textContent = '連線中…';
  try {
    const target = githubTarget();
    const info = await checkRepo(target);
    status.textContent = info.private ? `可以連到 ${target.repo}（私人儲存庫）`
      : `可以連到 ${target.repo}，但這是公開儲存庫：上傳的資料大家都看得到`;
  } catch (err) {
    status.textContent = `連不上：${err && err.message ? err.message : err}`;
  }
});
bindSetting('set-sound', 'impactSound');
bindSetting('set-voice', 'voice');
bindSetting('set-say-speed', 'saySpeed');
bindSetting('set-say-score', 'sayScore');
bindSetting('set-speed-scale', 'speedScale', (v) => {
  const x = Number(v);
  return Number.isFinite(x) && x > 0 ? x : 1;
});

// The last shot of any kind with an estimated speed, from live or video.
function lastEstimatedShot() {
  for (const s of loadSessions()) {
    for (let i = s.shots.length - 1; i >= 0; i--) if (s.shots[i].speed != null) return s.shots[i];
  }
  return null;
}

$('apply-known').addEventListener('click', () => {
  const known = Number($('known-speed').value);
  const shot = lastEstimatedShot();
  if (!shot || !(known > 0)) {
    $('known-result').textContent = shot ? '請先輸入實際球速' : '還沒有估計過球速的擊球';
    return;
  }
  const raw = shot.speed / settings.speedScale; // the estimate before any correction
  settings.speedScale = Math.round((known / raw) * 100) / 100;
  saveSettings();
  $('set-speed-scale').value = String(settings.speedScale);
  $('known-result').textContent = `${labelOf(shot.key)}：估計 ${Math.round(raw)} → 實際 ${known} km/h，倍率 ${settings.speedScale}`;
});

$('app-version').textContent = `版本 ${APP_VERSION} · 所有分析都在手機上進行，影片不會上傳。`;

// ------------------------------------------------------------ offline + test
if ('serviceWorker' in navigator && location.protocol === 'https:' && !params.has('nosw')) {
  navigator.serviceWorker.register('sw.js').catch(() => {});
}

// For automated tests: ?video=<url> analyses that video, ?live=<seconds>
// runs the camera for that long; the result goes to #test-report.
function reportTest(data) {
  if (!params.has('video') && !params.has('live')) return;
  $('test-report').textContent = JSON.stringify(data);
  document.title = 'done';
}

if (params.has('test')) {
  // Many clips in one page: window.tennisTest.analyze(url, hand) -> shots.
  window.tennisTest = {
    async analyze(url, hand = 'auto') {
      settings.hand = hand;
      const blob = await (await fetch(url)).blob();
      const out = await analyzeVideoFile(new File([blob], url.split('/').pop(), { type: blob.type }));
      if (out.error) return out;
      return {
        frames: out.frames.length,
        found: out.frames.filter((f) => f.pts).length,
        corrected: out.result.view_corrected,
        ball: out.result.ball,
        sound: out.result.sound,
        shots: out.result.shots.map((x) => ({
          t: x.time_s, stroke: x.stroke, side: x.side, spin: x.spin, peak: x.features.peak_speed,
        })),
      };
    },
  };
  document.title = 'ready';
} else if (params.has('video')) {
  showTab('video');
  fetch(params.get('video'))
    .then((r) => r.blob())
    .then((b) => analyzeVideoFile(new File([b], params.get('video').split('/').pop(), { type: b.type })))
    .catch((err) => reportTest({ error: String(err) }));
} else if (params.has('live')) {
  startLive().then(() => {
    setTimeout(stopLive, 1000 * Number(params.get('live') || 10));
  }).catch((err) => reportTest({ error: String(err) }));
} else if (location.hash.length > 1) {
  showTab(location.hash.slice(1));
}
window.addEventListener('error', (e) => reportTest({ error: String(e.message) }));
