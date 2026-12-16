// The phone app: live analysis from the camera, analysis of a video from the
// photo library, a scoreboard, saved sessions and settings. Everything runs
// on the phone; nothing is uploaded.

import {
  DEFAULT_CONFIG, JOINT_NAMES, SKELETON_EDGES, analyzePeople, labelOptions, oneHitAtATime, resample,
} from './core/analysis.js';
import { ANALYSIS_FPS, LiveAnalyzer } from './core/live.js';
import { PoseEngine, joinedPeople, peopleOnCourt, torsoCentre, torsoSize } from './core/pose-engine.js';
import { videoImpacts } from './core/sound.js';
import { BallFinder, paths as ballPaths } from './core/ball.js';
import { GITHUB_API, checkRepo, parseRepo, uploadFile, uploadPath } from './core/github.js';
import { Match } from './core/scoring.js';

export const APP_VERSION = '14'; // sw.js VERSION ends with it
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
// servesOnly (a serve practice switch) is gone: the serve's routine is told
// apart from strokes without it. view (the view correction) is gone: it
// swapped forehand and backhand more often than it helped (config.py).
const settings = {
  hand: 'auto', model: 'full', impactSound: false, ball: true,
  voice: true, saySpeed: true, sayScore: true, speedScale: 1,
  ...store.get(SETTINGS_KEY, {}),
};
delete settings.sound;
delete settings.servesOnly;
delete settings.view;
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
    ...DEFAULT_CONFIG, handedness: settings.hand, use_sound: settings.impactSound, use_ball: settings.ball,
  };
}

const NOT_A_SHOT = 'none';
const LABELS = labelOptions();
const labelOf = (key) => (key === NOT_A_SHOT ? '不是擊球' : (LABELS.find((o) => o.key === key) || {}).label || key);

// Everyone on court is analysed (up to 4): player 1 is the one who looks
// largest (nearest the camera) in a video, the first one found live.
const PLAYER_COLORS = ['#3ee07a', '#4cc9f0', '#ff9f1c', '#f15bb5'];
const playerColor = (p) => PLAYER_COLORS[(p - 1) % PLAYER_COLORS.length];
const playerName = (p) => `球員${p}`;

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
// label: drawn above the head (the player's number when there are several).
function drawSkeleton(view, joint, color = '#3ee07a', label = '') {
  const { ctx, s, x0, y0, w } = view;
  ctx.strokeStyle = color;
  ctx.lineWidth = Math.max(2, w / 260);
  ctx.lineCap = 'round';
  let top = null;
  for (const [a, b] of EDGE_INDEX) {
    const pa = joint(a);
    const pb = joint(b);
    if (!pa || !pb) continue;
    ctx.beginPath();
    ctx.moveTo(x0 + pa[0] * s, y0 + pa[1] * s);
    ctx.lineTo(x0 + pb[0] * s, y0 + pb[1] * s);
    ctx.stroke();
    for (const q of [pa, pb]) if (!top || q[1] < top[1]) top = q;
  }
  const head = joint(0);
  if (label && (head || top)) {
    const [hx, hy] = head || top;
    ctx.font = `bold ${Math.max(13, w / 40)}px system-ui, sans-serif`;
    ctx.textAlign = 'center';
    ctx.lineWidth = 3;
    ctx.strokeStyle = 'rgba(0, 0, 0, 0.7)';
    ctx.strokeText(label, x0 + hx * s, y0 + hy * s - 10);
    ctx.fillStyle = color;
    ctx.fillText(label, x0 + hx * s, y0 + hy * s - 10);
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

function showBanner(el, shot, p = null) {
  if (!shot) { el.hidden = true; return; }
  el.hidden = false;
  const speed = shownSpeed(shot);
  const score = shot.rating && shot.rating.score;
  el.replaceChildren(p ? `${playerName(p)} ${shot.label_zh}` : shot.label_zh);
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

function sessionShot(shot, p = 1) {
  return {
    t: Math.round(shot.time_s * 100) / 100,
    p,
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

// others: the opponent's shots seen in the ball only (counted, nothing else known).
function renderSummary(el, shots, extra = '', others = 0) {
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
  stat(String(st.count + others), '擊球數');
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
// players: how many there are (the row says whose shot it is when more than one).
function shotRow(shot, { onFix, onClick, players = 1 } = {}) {
  const li = document.createElement('li');
  const time = document.createElement('span');
  time.className = 'time';
  time.textContent = `${shot.t.toFixed(1)}s`;
  if (players > 1 && shot.p) {
    const tag = document.createElement('small');
    tag.className = 'player-tag';
    tag.style.background = playerColor(shot.p);
    tag.textContent = playerName(shot.p);
    time.prepend(tag);
  }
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
// Each person on court gets a LiveAnalyzer once the tracker counts them as a
// person (players: number -> { p, analyzer }).
const live = {
  running: false, stream: null, engine: null, session: null, players: new Map(), t0: null,
  frames: 0, found: 0, last: [], lastShot: null, lastShotP: null, lastShotAt: -Infinity, fpsTimes: [],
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
    $('live-status').textContent = '尋找場上的人…';
  } catch (err) {
    stopStream();
    $('live-start').disabled = false;
    $('live-status').textContent = '';
    showError('live-error', err);
    return;
  }
  const cam = $('camera');
  live.running = true;
  live.frames = 0; live.found = 0; live.last = []; live.lastShot = null; live.fpsTimes = [];
  live.players = new Map(); live.t0 = null;
  live.session = {
    id: `live-${Date.now()}`, kind: 'live', name: '即時分析', date: new Date().toISOString(), shots: [], view: null, players: 0,
  };
  live.started = performance.now();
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

function livePlayer(number) {
  let entry = live.players.get(number);
  if (!entry) {
    const cam = $('camera');
    entry = { p: live.players.size + 1, analyzer: null };
    entry.analyzer = new LiveAnalyzer({
      cfg: analysisConfig(), width: cam.videoWidth, height: cam.videoHeight,
      onShot: (shot) => onLiveShot(entry, shot),
    });
    live.players.set(number, entry);
  }
  return entry;
}

function onLiveFrame(now) {
  if (!live.running) return;
  const cam = $('camera');
  const t = now / 1000;
  if (live.t0 === null) live.t0 = t;
  let found = [];
  try {
    found = live.engine.detect(cam, cam.videoWidth, cam.videoHeight, t);
  } catch (err) {
    console.error(err);
  }
  live.frames++;
  if (found.length) live.found++;
  live.last = found;
  const people = new Set(live.engine.tracker ? live.engine.tracker.confirmed() : []);
  for (const person of found) if (people.has(person.number)) livePlayer(person.number);
  for (const [number, entry] of live.players) {
    const person = found.find((q) => q.number === number);
    entry.analyzer.push(t, person ? person.joints : null, person ? person.world : null);
  }
  live.fpsTimes.push(now);
  while (live.fpsTimes.length && live.fpsTimes[0] < now - 2000) live.fpsTimes.shift();
  drawLive(t);
  requestFrame(cam, onLiveFrame);
}

function drawLive(t) {
  const cam = $('camera');
  const view = fitCanvas($('live-overlay'), cam.videoWidth, cam.videoHeight);
  const several = live.players.size > 1;
  for (const r of live.last) {
    const entry = live.players.get(r.number);
    const color = entry ? playerColor(entry.p) : 'rgba(255, 255, 255, 0.5)';
    drawSkeleton(view, (k) => [r.joints[2 * k], r.joints[2 * k + 1]], color, entry && several ? String(entry.p) : '');
  }
  const shot = live.lastShot;
  const recent = shot && t - live.lastShotAt < 2.5;
  if (recent && shot.wrist) drawPath(view, shot.wrist);
  showBanner($('live-banner'), recent ? shot : null, recent && several ? live.lastShotP : null);
  const fps = live.fpsTimes.length / 2;
  const first = [...live.players.values()][0];
  const a = first && first.analyzer;
  const where = a && a.view ? ` · ${a.viewCorrected ? '視角已校正' : '視角正常'}` : '';
  const n = live.last.length;
  $('live-status').textContent = n ? `偵測中 ${n} 人 · ${fps.toFixed(0)} fps${where}` : `找不到人 · ${fps.toFixed(0)} fps`;
}

function onLiveShot(entry, shot) {
  // Only one person hits the ball at a time: a swing with someone else's
  // likelier hit this close is not a shot (one said already stays said).
  const everyone = [...live.players.values()];
  const kept = oneHitAtATime(everyone.map((e) => e.analyzer.shots), analysisConfig());
  if (!kept[everyone.indexOf(entry)].includes(shot)) return;
  live.lastShot = shot;
  live.lastShotP = entry.p;
  live.lastShotAt = entry.analyzer.lastUpdate; // when it is announced, 1.6 s after contact
  shot.t = shot.time_s - live.t0;
  say((live.players.size > 1 ? `${playerName(entry.p)}，` : '') + shotSpeech(shot));
  // Earlier scores move a little as the player's own norm builds up; the
  // corrections made meanwhile are kept.
  const fixed = new Map(live.session.shots.filter((s) => s.fixed).map((s) => [`${s.p}:${s.t}`, s.fixed]));
  live.session.shots = everyone.flatMap((e, k) => kept[k].map((s) => {
    const row = { ...sessionShot(s, e.p), t: Math.round((s.time_s - live.t0) * 100) / 100 };
    row.fixed = fixed.get(`${row.p}:${row.t}`) || null;
    return row;
  })).sort((x, y) => x.t - y.t);
  live.session.players = live.players.size;
  live.session.view = describeView(entry.analyzer.view, entry.analyzer.viewCorrected);
  renderLiveShots();
}

function renderLiveShots() {
  const list = $('live-shots');
  list.replaceChildren(...live.session.shots.slice().reverse().map((s) => shotRow(s, {
    players: live.session.players,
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
  for (const entry of live.players.values()) entry.analyzer.finish(end);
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
  s.players = live.players.size;
  if (s.shots.length) saveSession(s);
  $('live-summary').hidden = false;
  const found = `找到人的畫面 ${Math.round(100 * s.detected)}%`;
  const people = s.players > 1 ? `共 ${s.players} 人：${playerCounts(s.shots, s.players)}` : '';
  renderSummary($('live-summary'), s.shots, [people, s.view, found].filter(Boolean).join('；'));
  renderLiveShots();
  reportTest({ mode: 'live', frames: live.frames, found: live.found, delegate: live.engine.delegate,
    view: s.view, players: s.players, shots: s.shots });
}

// "球員1 12 拍、球員2 8 拍"
function playerCounts(shots, players) {
  const real = shots.filter((s) => (s.fixed || s.key) !== NOT_A_SHOT);
  const out = [];
  for (let p = 1; p <= players; p++) out.push(`${playerName(p)} ${real.filter((s) => (s.p || 1) === p).length} 拍`);
  return out.join('、');
}

$('live-start').addEventListener('click', startLive);
$('live-stop').addEventListener('click', stopLive);
document.addEventListener('visibilitychange', () => {
  if (document.visibilityState === 'visible' && live.running) keepAwake(true);
});

// -------------------------------------------------------------------- video
const vid = {
  players: [], // { p, number, result, found }: player 1 the largest
  shots: [], session: null, url: null, current: -1, seeking: false, wasPlaying: false, filter: 0,
  // What the analysis saw, for the ball marks and the data file: { w, h, fps,
  // duration, frames, balls (ball frames or null), hits (who sent the ball
  // away, or null), tracks (the ball's paths) }.
  analysed: null,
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
  vid.players = [];
  keepAwake(true);
  try {
    const engine = await getEngine();
    engine.reset();
    // (It may have failed already, while the model was loading.)
    await new Promise((resolve, reject) => {
      const failed = () => reject(new Error('無法讀取這個影片：這個瀏覽器可能不支援它的格式'
        + '（iPhone 的 HEVC 影片在 Windows 電腦上要先裝「HEVC 視訊延伸模組」）'));
      if (player.readyState >= 1) resolve();
      else if (player.error) failed();
      player.onloadedmetadata = resolve;
      player.onerror = failed;
    });
    $('video-stage').hidden = false;
    // The soundtrack is read alongside (it takes a second or two).
    const heard = settings.impactSound ? videoImpacts(file).catch((err) => { console.warn(err); return null; })
      : Promise.resolve(null);
    const started = performance.now();
    const ball = settings.ball ? ballReader(player) : null;
    const { frames, frameInterval } = await decodePoses(player, engine, ball);
    vid.timing = { ...engine.stats, totalMs: performance.now() - started, duration: player.duration };
    const w = player.videoWidth; const h = player.videoHeight;
    // At most ANALYSIS_FPS, as the learned models were trained.
    const fps = Math.max(10, Math.round(100 / frameInterval) / 100);
    const impacts = await heard;
    const people = peopleIn(frames, engine, frameInterval).map((number) => {
      const own = frames.map((f) => {
        const q = f.people.find((x) => x.number === number);
        return { t: f.t, pts: q ? q.pts : null, world: q ? q.world : null };
      });
      const found = frames.length ? own.filter((f) => f.pts).length / frames.length : 0;
      return { number, seq: resample(own, fps, w, h, 0, player.duration), found };
    });
    // The shots are counted from the ball when it was seen sent away often
    // enough, else from the motion (only one person hitting at a time).
    const balls = ball ? ball.finder.finish() : null;
    const seqs = people.map((q) => q.seq);
    const { results, hits } = analyzePeople(seqs, analysisConfig(), { impacts, balls });
    const players = people.map((q, k) => ({ p: k + 1, number: q.number, result: results[k], found: q.found }));
    vid.analysed = { w, h, fps, duration: player.duration, frames, balls, hits,
      tracks: balls ? shownPaths(ballPaths(balls, seqs), hits) : [] };
    showVideoResult(file.name, players, frames);
    return { players, frames };
  } catch (err) {
    showError('video-error', err);
    return { error: String(err && err.message ? err.message : err) };
  } finally {
    $('video-progress').hidden = true;
    keepAwake(false);
  }
}

// The numbers of the people on court (video.people_on_court): those the
// tracker counted as people, found for at least MIN_PERSON_S and at least
// MIN_PRESENCE of the time the most seen one was (not someone passing by);
// the most seen and largest first.
function peopleIn(frames, engine, dt) {
  const counted = new Set(engine.tracker ? engine.tracker.confirmed() : []);
  // Someone the tracker lost and took for someone new when found again keeps
  // their first number (video._joined).
  const seen = new Map();
  for (const f of frames) {
    for (const q of f.people) {
      if (!counted.has(q.number)) continue;
      if (!seen.has(q.number)) seen.set(q.number, []);
      seen.get(q.number).push([f.t, ...torsoCentre(q.points), torsoSize(q.points)]);
    }
  }
  const joined = joinedPeople([...seen.entries()].map(([number, s]) => ({ number, seen: s })));
  for (const f of frames) for (const q of f.people) if (joined.has(q.number)) q.number = joined.get(q.number);
  const sizes = new Map();
  for (const f of frames) {
    for (const q of f.people) {
      if (!counted.has(q.number)) continue;
      if (!sizes.has(q.number)) sizes.set(q.number, []);
      sizes.get(q.number).push(torsoSize(q.points));
    }
  }
  return peopleOnCourt([...sizes.entries()].map(([number, xs]) => ({ number, frames: xs.length, sizes: xs })), dt);
}

function seekTo(player, t) {
  return new Promise((resolve) => {
    player.onseeked = () => { player.onseeked = null; resolve(); };
    player.currentTime = t;
  });
}

// The ball's paths to show: those someone sent away, and others that look
// like the ball (most of their spots more likely the ball than not).
function shownPaths(paths, hits) {
  const sent = new Set((hits || []).map((x) => x.track[0][0]));
  const likely = (tr) => {
    const v = tr.map((q) => q[3]).sort((a, b) => a - b);
    return v[Math.floor(v.length / 2)] >= 0;
  };
  return paths.filter((tr) => sent.has(tr[0][0]) || likely(tr));
}

// Looks for the ball in the whole picture of the frames the pose model gets
// (ball.js): each is drawn from the video on a canvas, its long side scaled
// to at most WORK_PX.
function ballReader(player) {
  const finder = new BallFinder(player.videoWidth, player.videoHeight);
  const [w, h] = finder.size;
  const canvas = document.createElement('canvas');
  canvas.width = w; canvas.height = h;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  return {
    finder,
    add(t) {
      if (!finder.wants(t)) return;
      ctx.drawImage(player, 0, 0, w, h);
      finder.add(t, ctx.getImageData(0, 0, w, h));
    },
  };
}

// Plays the video (slowly enough for the pose model) and finds everyone in
// the frames it gets, at most ANALYSIS_FPS a second of video, then goes back
// for those it missed. Seeking is slow on a phone, so the playback rate is set
// for the pose model to keep up and few frames need it.
// ball (null, or a ballReader) is given the frames in time order: those
// filled in afterwards are skipped by it.
// Returns { frames: [{ t, people: [{ number, pts, world, points }] }] in time
// order, frameInterval: s }.
async function decodePoses(player, engine, ball = null) {
  const frames = [];
  const w = player.videoWidth; const h = player.videoHeight;
  const duration = player.duration;
  let cost = 0.05; // seconds per frame, averaged
  const detectAt = (t, { withBall = true, search = true } = {}) => {
    const start = performance.now();
    const found = engine.detect(player, w, h, t, { search });
    if (ball && withBall) {
      const clock = performance.now();
      ball.add(t);
      engine.stats.ballMs = (engine.stats.ballMs || 0) + performance.now() - clock;
    }
    cost = 0.8 * cost + 0.2 * ((performance.now() - start) / 1000);
    return { t, people: found.map((q) => ({ number: q.number, pts: q.joints, world: q.world, points: q.points })) };
  };
  const progress = (fraction, text) => {
    $('video-bar').value = fraction;
    const people = engine.count ? ` · 場上 ${engine.count} 人` : '';
    $('video-progress-text').textContent = `${text}${people} ${Math.round(100 * fraction)}%`;
  };

  // The first run on the GPU compiles its shaders and can take seconds:
  // do it before playing, or the start of the video goes by unanalysed. Then
  // the first frame is searched all over: who is on court.
  const clock = performance.now();
  await seekTo(player, 0);
  engine.warmUp(player, w, h);
  engine.reset();
  const warmed = performance.now();
  $('video-progress-text').textContent = '尋找場上的人…';
  frames.push(detectAt(0));
  progress(0, '分析中…');
  const scanned = performance.now();

  // The video's frame interval: time between callbacks over the number of
  // frames shown in between (callbacks skip frames when detection is slow).
  const intervals = [];
  let previous = null;
  // A playback rate at which the pose model keeps up with the frames wanted
  // in a second of video (ANALYSIS_FPS, or fewer in a video with fewer).
  // Frames come late or are dropped when the page is busy, so the rate is
  // lowered by 15% whenever a wanted frame was skipped and raised a little
  // after each one that was not.
  const step = 1 / ANALYSIS_FPS;
  let share = 0.5;
  const wanted = () => {
    if (intervals.length < 5) return ANALYSIS_FPS;
    const recent = intervals.slice(-15).sort((a, b) => a - b);
    return Math.min(ANALYSIS_FPS, 1 / recent[Math.floor(recent.length / 2)]);
  };
  const rate = () => Math.max(0.1, Math.min(1, share / (wanted() * cost)));
  let lastT = 0;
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
          const skipped = meta.mediaTime - lastT > 1.6 * frameStep;
          share = skipped ? Math.max(0.1, 0.85 * share) : Math.min(1, share + 0.005);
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

  const playedAt = performance.now();
  // Frames skipped while playing (or all of them without
  // requestVideoFrameCallback): seek to each one. A single frame missing
  // between two analysed ones is left to interpolation. In each gap the
  // people found just before it are followed.
  const played = frames.slice();
  const times = played.map((f) => f.t);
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
  // (Without requestVideoFrameCallback the whole video is one gap: people
  // are searched for as they would be while playing.)
  const search = !player.requestVideoFrameCallback;
  let last = -Infinity;
  let k0 = 0;
  for (const [k, t] of missing.entries()) {
    if (t - last > 1.5 * dt) { // a new gap
      while (k0 + 1 < played.length && played[k0 + 1].t < t) k0++;
      engine.seed(played[k0].people, t);
    }
    last = t;
    await seekTo(player, Math.min(duration, t + 0.1 * dt));
    frames.push(detectAt(t, { withBall: false, search }));
    progress((k + 1) / missing.length, '補分析漏掉的畫面…');
  }
  frames.sort((a, b) => a.t - b.t);
  Object.assign(engine.stats, { warmMs: warmed - clock, scanMs: scanned - warmed, playMs: playedAt - scanned,
    gapMs: performance.now() - playedAt, missing: missing.length });
  return { frames, frameInterval: dt };
}

// What the soundtrack did (pipeline.by_sound), over everyone.
function soundNote(checks) {
  if (!checks.length || checks.every((c) => !c)) return settings.impactSound ? '讀不到影片的聲音，只用動作判斷' : '';
  const used = checks.filter((c) => c && c.used);
  if (!used.length) return '影片裡聽不到擊球聲，只用動作判斷';
  const sum = (key) => used.reduce((a, c) => a + c[key], 0);
  return `用擊球聲確認了 ${sum('confirmed')} 次揮拍，略過 ${sum('dropped')} 次沒有擊球聲的動作`;
}

// What the ball did (pipeline.analyze_people's check, the same for everyone).
function ballNote(check) {
  if (!check) return '';
  if (check.used) {
    const back = check.back && check.back.length
      ? `；對面 ${check.back.length} 拍：對面的人太小或沒拍到，從球被打回來推算（只有拍數）` : '';
    return `看到球被打出去 ${check.hits} 次，擊球數從球算${back}`;
  }
  if (check.hits && check.with_swing < analysisConfig().ball_min_with_swing) {
    return '看到的球大多不是球員打出去的（可能是旁邊球場的球），只用動作判斷';
  }
  return `影片裡看不清楚球（只看到球被打出去 ${check.hits} 次，動作找到 ${check.swings} 次揮拍），只用動作判斷`;
}

const notesOf = (s) => [s.people, s.view, s.ball, s.sound].filter(Boolean).join('；');

function showVideoResult(name, players, frames) {
  vid.players = players;
  vid.filter = 0;
  vid.shots = players.flatMap((pl) => pl.result.shots.map((s) => ({ ...sessionShot(s, pl.p), shot: s })))
    .sort((a, b) => a.t - b.t || a.p - b.p);
  const main = players[0] ? players[0].result : null;
  vid.session = {
    id: `video-${Date.now()}`, kind: 'video', name, date: new Date().toISOString(), players: players.length,
    view: main ? describeView(main.view, main.view_corrected) : '',
    sound: soundNote(players.map((pl) => pl.result.sound)),
    ball: ballNote(main && main.ball),
    shots: vid.shots.map(({ shot, ...rest }) => rest),
    back: (main && main.ball && main.ball.used && main.ball.back) || [],
  };
  const detected = frames.length ? frames.filter((f) => f.people.length).length / frames.length : 0;
  vid.session.detected = detected;
  vid.session.people = !players.length ? '影片裡找不到人'
    : players.length === 1 ? `找到球員的畫面 ${Math.round(100 * players[0].found)}%`
      : `場上 ${players.length} 人（${players.map((pl) => `${playerName(pl.p)} ${Math.round(100 * pl.found)}% 的畫面`).join('、')}）`;
  saveSession(vid.session);
  $('video-results').hidden = false;
  const player = $('player');
  player.currentTime = 0;
  player.playbackRate = Number($('video-rate').value);
  renderPlayerChips();
  renderVideoShots();
  if (players.length && Math.max(...players.map((pl) => pl.found)) < 0.5) {
    vid.session.tip = '球員在畫面中太小或被擋住時會漏抓：可以拍近一點，或讓球員占畫面高度 1/4 以上';
  }
  renderVideoSummary();
  reportTest({ mode: 'video', frames: frames.length, found: frames.filter((f) => f.people.length).length,
    players: players.map((pl) => ({ p: pl.p, found: pl.found, shots: pl.result.shots.length })), timing: vid.timing,
    view: vid.session.view, sound: main && main.sound, ball: main && main.ball, shots: vid.session.shots,
    hits: vid.analysed && vid.analysed.hits && vid.analysed.hits.map((x) => [Math.round(x.t * 100) / 100, x.person + 1]),
    poses: params.has('dump') ? frames.map((f) => [f.t, f.people.map((q) => [q.number, Array.from(q.pts), q.world && Array.from(q.world)])]) : undefined });
}

const shownShot = (s) => !vid.filter || s.p === vid.filter;

function renderVideoSummary() {
  const s = vid.session;
  const shots = s.shots.filter(shownShot);
  const extra = vid.filter ? [s.view, s.ball, s.sound] : [s.people, s.players > 1 ? playerCounts(s.shots, s.players) : '', s.view, s.ball, s.sound, s.tip];
  renderSummary($('video-summary'), shots, extra.filter(Boolean).join('；'), vid.filter ? 0 : (s.back || []).length);
}

// 全部 / 球員1 / 球員2 …: whose shots are listed (when there are several).
function renderPlayerChips() {
  const el = $('video-players');
  el.hidden = vid.players.length < 2;
  el.replaceChildren(...[0, ...vid.players.map((pl) => pl.p)].map((p) => {
    const b = document.createElement('button');
    b.type = 'button';
    b.textContent = p ? playerName(p) : '全部';
    if (p) b.style.borderColor = playerColor(p);
    b.setAttribute('aria-pressed', String(vid.filter === p));
    b.addEventListener('click', () => {
      vid.filter = p;
      renderPlayerChips();
      renderVideoShots();
      renderVideoSummary();
    });
    return b;
  }));
}

function jumpToShot(s) {
  const player = $('player');
  player.currentTime = Math.max(0, s.t - 1);
  player.play();
}

function renderVideoMarks() {
  const duration = $('player').duration;
  const back = (vid.session.back || []).map((t) => {
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'opponent';
    b.style.left = `${(100 * t) / duration}%`;
    b.title = `${t.toFixed(1)} s 對面（從球推算）`;
    b.setAttribute('aria-label', b.title);
    b.hidden = vid.filter !== 0;
    b.addEventListener('click', () => jumpToShot({ t }));
    return b;
  });
  $('video-marks').replaceChildren(...back, ...vid.shots.map((s, i) => {
    const b = document.createElement('button');
    b.type = 'button';
    b.style.left = `${(100 * s.t) / duration}%`;
    b.title = `${s.t.toFixed(1)} s ${vid.players.length > 1 ? `${playerName(s.p)} ` : ''}${labelOf(s.fixed || s.key)}`;
    b.setAttribute('aria-label', b.title);
    b.hidden = s.fixed === NOT_A_SHOT || !shownShot(s);
    if (vid.players.length > 1) b.style.background = playerColor(s.p);
    b.dataset.index = String(i);
    b.addEventListener('click', () => jumpToShot(s));
    return b;
  }));
}

function renderVideoShots() {
  renderVideoMarks();
  const rows = vid.shots.map((s, i) => {
    const li = shotRow(s, {
      players: vid.players.length,
      onFix: () => {
        vid.session.shots[i].fixed = s.fixed;
        saveSession(vid.session);
        renderVideoSummary();
        renderVideoMarks();
      },
      onClick: () => jumpToShot(s),
    });
    li.dataset.index = String(i);
    li.hidden = !shownShot(s);
    return [s.t, li];
  });
  for (const t of vid.session.back || []) {
    const li = opponentRow(t);
    li.hidden = vid.filter !== 0;
    li.addEventListener('click', () => jumpToShot({ t }));
    rows.push([t, li]);
  }
  rows.sort((a, b) => a[0] - b[0]);
  $('video-shots').replaceChildren(...rows.map(([, li]) => li));
}

// A shot of the opponent seen only in the ball (ball.Rally.came_back): when.
function opponentRow(t) {
  const li = document.createElement('li');
  li.className = 'opponent';
  const time = document.createElement('span');
  time.className = 'time';
  time.textContent = `${t.toFixed(1)}s`;
  const label = document.createElement('span');
  label.className = 'label';
  label.textContent = '對面（從球被打回來推算）';
  li.append(time, label);
  return li;
}

// The ball (ball.js) at t where it was followed: its path over the last half
// second, in the colour of whoever sent it away (orange otherwise).
const TRAIL_S = 0.5;
function drawBalls(view, t) {
  const a = vid.analysed;
  if (!a || !a.tracks.length) return;
  const { ctx, s, x0, y0, w } = view;
  const r = Math.max(7, w / 45);
  const sent = new Map((a.hits || []).map((hit) => [hit.track[0][0], hit.person + 1]));
  for (const tr of a.tracks) {
    if (t < tr[0][0] - 0.02 || t > tr[tr.length - 1][0] + 0.02) continue;
    const p = sent.get(tr[0][0]);
    if (p && !shownShot({ p })) continue;
    const trail = tr.filter((q) => q[0] <= t + 0.02 && q[0] >= t - TRAIL_S);
    if (!trail.length) continue;
    ctx.strokeStyle = p ? playerColor(p) : '#ff8a00';
    ctx.lineWidth = Math.max(2, w / 200);
    ctx.beginPath();
    trail.forEach((q, k) => (k ? ctx.lineTo : ctx.moveTo).call(ctx, x0 + q[1] * s, y0 + q[2] * s));
    ctx.stroke();
    const [, bx, by] = trail[trail.length - 1];
    ctx.beginPath();
    ctx.arc(x0 + bx * s, y0 + by * s, r, 0, 2 * Math.PI);
    ctx.stroke();
  }
}

function drawVideo() {
  const player = $('player');
  if (vid.analysed && !$('video-results').hidden) {
    const view = fitCanvas($('video-overlay'), player.videoWidth, player.videoHeight);
    const several = vid.players.length > 1;
    let i = 0;
    for (const pl of vid.players) {
      const pose = pl.result.pose;
      i = Math.max(0, Math.min(pose.n - 1, Math.round(player.currentTime * pose.fps)));
      const color = !vid.filter || vid.filter === pl.p ? playerColor(pl.p) : 'rgba(255, 255, 255, 0.35)';
      drawSkeleton(view, (k) => {
        const q = pose.joints[JOINT_NAMES[k]];
        return Number.isFinite(q.x[i]) ? [q.x[i], q.y[i]] : null;
      }, color, several ? String(pl.p) : '');
    }
    if ($('video-ball-marks').checked) drawBalls(view, player.currentTime);
    // The shot being played: wrist path and label.
    let active = -1;
    vid.shots.forEach((row, k) => {
      const f = row.shot.features;
      const fps = vid.analysed.fps;
      if (shownShot(row) && i >= f.start_frame && i <= f.end_frame + Math.round(1.2 * fps)) active = k;
    });
    if (active >= 0) {
      const row = vid.shots[active];
      const s = row.shot;
      const pl = vid.players.find((x) => x.p === row.p);
      const { pose, orientation } = pl.result;
      const arm = s.features.hitting_wrist === 'other'
        ? (orientation.racket_arm === 'right' ? 'left' : 'right') : orientation.racket_arm;
      const q = pose.joints[`${arm}_wrist`];
      const path = [];
      for (let k = s.features.start_frame; k <= Math.min(i, s.features.end_frame); k++) {
        if (Number.isFinite(q.x[k])) path.push([q.x[k], q.y[k]]);
      }
      const c = s.features.contact_frame;
      drawPath(view, path, i >= c && Number.isFinite(q.x[c]) ? [q.x[c], q.y[c]] : null);
      showBanner($('video-banner'), i >= c ? s : null, several ? row.p : null);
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
// On a computer: a video dropped anywhere on the page is analysed (not while
// the camera or another analysis is going).
const droppedVideo = (e) => [...((e.dataTransfer && e.dataTransfer.files) || [])]
  .find((f) => f.type.startsWith('video/') || /\.(mov|mp4|m4v|webm)$/i.test(f.name));
document.addEventListener('dragover', (e) => {
  if (e.dataTransfer && [...e.dataTransfer.types].includes('Files')) e.preventDefault();
});
document.addEventListener('drop', (e) => {
  e.preventDefault();
  const file = droppedVideo(e);
  if (!file || live.running || !$('video-progress').hidden) return;
  showTab('video');
  analyzeVideoFile(file);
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
  if (!vid.analysed) return;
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
  const rows = [['#', 'time_s', 'player', 'label', 'corrected', 'ball_speed_kmh_estimate', 'score']];
  session.shots.forEach((s, i) => rows.push([i + 1, s.t, s.p || 1, labelOf(s.key), s.fixed ? labelOf(s.fixed) : '', s.speed ?? '', s.score ?? '']));
  return `﻿${rows.map((r) => r.map((v) => `"${String(v).replace(/"/g, '""')}"`).join(',')).join('\n')}\n`;
}

const stem = (name) => name.replace(/\.[^.]+$/, '');
$('video-csv').addEventListener('click', () => vid.session && download(`${stem(vid.session.name)}.csv`, sessionCsv(vid.session), 'text/csv'));
$('video-json').addEventListener('click', () => vid.session && download(`${stem(vid.session.name)}.json`, JSON.stringify(vid.session, null, 2), 'application/json'));

// What the analysis saw, without any picture: each player's joints in each
// analysed frame, the spots in the whole picture that might be the ball
// (x, y, area, the net's score), the shots (with the user's corrections) and
// the settings. For finding out why a video goes wrong (scripts/phone_data.py).
function analysisData() {
  const a = vid.analysed;
  const round = (v, k) => (Number.isFinite(v) ? Math.round(v * k) / k : null);
  return {
    kind: 'tennis-phone-analysis', version: 3, app: APP_VERSION, name: vid.session.name, date: vid.session.date,
    width: a.w, height: a.h, fps: a.fps, duration: a.duration, joints: JOINT_NAMES,
    settings: { ...settings }, config: analysisConfig(),
    players: vid.players.map((pl) => ({
      p: pl.p,
      frames: a.frames.map((f) => {
        const q = f.people.find((x) => x.number === pl.number);
        return [round(f.t, 1e4), q ? Array.from(q.pts, (v) => round(v, 10)) : null,
          q && q.world ? Array.from(q.world, (v) => round(v, 1e4)) : null];
      }),
      sound: pl.result.sound,
    })),
    ball: vid.players.length ? vid.players[0].result.ball : null,
    balls: a.balls && a.balls.map((f) => [round(f.t, 1e4),
      f.blobs.map((b) => [round(b.x, 10), round(b.y, 10), round(b.area, 10), round(b.score, 1e3)])]),
    view: vid.session.view, shots: vid.session.shots,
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
    meta.textContent = `${new Date(s.date).toLocaleString('zh-TW')} · ${st.count + (s.back || []).length} 拍 · 平均 ${fmt(st.score)} 分`;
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
  const people = s.players > 1 && !s.people ? `共 ${s.players} 人：${playerCounts(s.shots, s.players)}` : '';
  renderSummary(summary, s.shots, [people, notesOf(s)].filter(Boolean).join('；'), (s.back || []).length);
  const list = document.createElement('ol');
  list.className = 'shot-list';
  const rows = s.shots.map((shot) => [shot.t, shotRow(shot, { players: s.players || 1 })]);
  for (const t of s.back || []) rows.push([t, opponentRow(t)]);
  list.append(...rows.sort((a, b) => a[0] - b[0]).map(([, li]) => li));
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
bindSetting('set-ball', 'ball');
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

$('app-version').textContent = `版本 ${APP_VERSION} · 所有分析都在這台手機或電腦上進行，影片不會上傳。`;

// ------------------------------------------------------------ offline + test
if ('serviceWorker' in navigator && location.protocol === 'https:' && !params.has('nosw')) {
  navigator.serviceWorker.register('sw.js').then((reg) => {
    // A home-screen app comes back from the background without reloading:
    // look for a new version whenever it is shown again.
    document.addEventListener('visibilitychange', () => {
      if (document.visibilityState === 'visible') reg.update().catch(() => {});
    });
  }).catch(() => {});
  // A new version took over (not the first install): reload, or when the
  // camera or an analysis is going, offer it.
  let controller = navigator.serviceWorker.controller;
  navigator.serviceWorker.addEventListener('controllerchange', () => {
    const before = controller;
    controller = navigator.serviceWorker.controller;
    if (!before) return;
    if (live.running || !$('video-progress').hidden || vid.session) $('update').hidden = false;
    else location.reload();
  });
}
$('update').addEventListener('click', () => location.reload());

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
      const main = out.players[0] ? out.players[0].result : {};
      return {
        frames: out.frames.length,
        found: out.frames.filter((f) => f.people.length).length,
        players: out.players.length,
        corrected: main.view_corrected,
        ball: main.ball,
        sound: main.sound,
        shots: out.players.flatMap((pl) => pl.result.shots.map((x) => ({
          p: pl.p, t: x.time_s, stroke: x.stroke, side: x.side, spin: x.spin, peak: x.features.peak_speed,
        }))).sort((a, b) => a.t - b.t),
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
