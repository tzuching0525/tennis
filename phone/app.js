// The phone app: live analysis from the camera, analysis of a video from the
// photo library, a scoreboard, saved sessions and settings. Everything runs
// on the phone; nothing is uploaded.

import {
  DEFAULT_CONFIG, JOINT_NAMES, SKELETON_EDGES, analyzePeople, labelOptions, oneHitAtATime, resample,
} from './core/analysis.js';
import { ANALYSIS_FPS, LiveAnalyzer } from './core/live.js';
import { PoseEngine, joinedPeople, peopleOnCourt, torsoCentre, torsoSize } from './core/pose-engine.js';
import { videoImpacts } from './core/sound.js';
import { BallFinder, bounces as ballBounces, paths as ballPaths } from './core/ball.js';
import { BG_SAMPLES, NET_PX, NetFrames, loadBallNet } from './core/ball-detector.js';
import { ballWindows } from './core/ball-path.js';
import {
  DOUBLES_HALF_WIDTH, HALF_LENGTH, LINES as COURT_LINES, SERVICE_LINE, SINGLES_HALF_WIDTH, WORK_PX as COURT_PX,
  findCourt, invert, project,
} from './core/court.js';
import { openFrames } from './core/mp4.js';
import { ALIGN_S, SIG_EVERY_S, alignedOrigin, merged, signature } from './core/recording.js';
import { GITHUB_API, checkRepo, parseRepo, uploadFile, uploadPath } from './core/github.js';
import { Match } from './core/scoring.js';

export const APP_VERSION = '19'; // sw.js VERSION ends with it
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

// ---------------------------------------------------------------- info panel
// The panel over the video or the camera: the last shot so far (whose, what,
// its speed and score, whether it was counted from the ball) and the counts
// so far. rows: the shots so far (session rows, in time order); total: how
// many shots the video has in all, or null (the camera); others: the
// opponent's shots seen in the ball only, so far; players: how many there are.
const KINDS = [['forehand', '正拍'], ['backhand', '反拍'], ['volley', '截擊'], ['serve', '發球'], ['overhead', '高壓']];
const kindOf = (key) => (['serve', 'overhead', 'volley'].find((k) => key.startsWith(k))
  || (key.includes('backhand') ? 'backhand' : 'forehand'));

function renderHud(el, rows, { total = null, others = 0, players = 1, fresh = false } = {}) {
  const real = rows.filter((s) => (s.fixed || s.key) !== NOT_A_SHOT);
  const last = real[real.length - 1];
  const line = (cls, ...parts) => {
    const d = document.createElement('div');
    d.className = cls;
    d.append(...parts);
    return d;
  };
  const lines = [];
  if (last) {
    const head = [];
    if (players > 1) {
      const who = document.createElement('span');
      who.className = 'who';
      who.style.background = playerColor(last.p);
      who.textContent = playerName(last.p);
      head.push(who);
    }
    head.push(labelOf(last.fixed || last.key));
    lines.push(line('shot', ...head));
    const facts = [last.speed != null ? `約 ${last.speed} km/h` : '', last.score != null ? `${last.score} 分` : '',
      last.landing ? `落點：${last.landing}` : '', last.ball ? '看到球' : ''].filter(Boolean);
    if (facts.length) lines.push(line('facts', facts.join(' · ')));
  } else {
    lines.push(line('shot', total === null ? '等待第一拍…' : '還沒有擊球'));
  }
  const count = real.length + others;
  const counts = [total === null ? `第 ${count} 拍` : `第 ${count} / ${total} 拍`];
  if (players > 1) {
    for (let p = 1; p <= players; p++) counts.push(`${playerName(p)}：${real.filter((s) => s.p === p).length} 拍`);
  }
  if (others) counts.push(`對面 ${others} 拍`);
  lines.push(line('counts', counts.join(' · ')));
  const tally = KINDS.map(([k, name]) => [name, real.filter((s) => kindOf(s.fixed || s.key) === k).length])
    .filter(([, n]) => n).map(([name, n]) => `${name} ${n}`);
  const speeds = real.map((s) => s.speed).filter((v) => v != null);
  if (speeds.length) tally.push(`平均 ${Math.round(speeds.reduce((a, b) => a + b, 0) / speeds.length)} km/h`);
  if (tally.length) lines.push(line('counts', tally.join(' · ')));
  el.replaceChildren(...lines);
  el.hidden = false;
  if (fresh) {
    el.classList.remove('fresh');
    void el.offsetWidth; // (restarts the animation)
    el.classList.add('fresh');
  }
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
// A shot the user added (shot.added): onPlayer(shot) when they say whose it
// is, onRemove(shot) to take it away again.
function shotRow(shot, { onFix, onClick, onPlayer, onRemove, players = 1 } = {}) {
  const li = document.createElement('li');
  const time = document.createElement('span');
  time.className = 'time';
  time.textContent = `${shot.t.toFixed(1)}s`;
  if (players > 1 && shot.p && onPlayer) {
    const pick = document.createElement('select');
    pick.className = 'player-pick';
    pick.setAttribute('aria-label', '誰打的');
    for (let p = 1; p <= players; p++) pick.append(new Option(playerName(p), String(p)));
    pick.value = String(shot.p);
    pick.style.borderColor = playerColor(shot.p);
    pick.addEventListener('click', (e) => e.stopPropagation());
    pick.addEventListener('change', () => {
      shot.p = Number(pick.value);
      pick.style.borderColor = playerColor(shot.p);
      onPlayer(shot);
    });
    time.prepend(pick);
  } else if (players > 1 && shot.p) {
    const tag = document.createElement('small');
    tag.className = 'player-tag';
    tag.style.background = playerColor(shot.p);
    tag.textContent = playerName(shot.p);
    time.prepend(tag);
  }
  if (shot.added) {
    li.classList.add('added');
    const tag = document.createElement('small');
    tag.className = 'added-tag';
    tag.textContent = '補上的';
    time.append(tag);
  } else if (shot.ball) {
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
  if (onRemove) {
    const x = document.createElement('button');
    x.type = 'button';
    x.className = 'remove';
    x.textContent = '✕';
    x.title = '刪除補上的這一拍';
    x.setAttribute('aria-label', x.title);
    x.addEventListener('click', (e) => { e.stopPropagation(); onRemove(shot); });
    label.append(x);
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
  // The court (courtReader), and where each shot's player stood (their
  // ankles in the picture, by `${p}:${t}`).
  court: null, shotFeet: new Map(),
  // The camera recorded for the ball net after the end (rec, its chunks,
  // recStart: when it started on the frames' clock, s; recorded: the
  // recording once stopped early), and what lines the poses found live up
  // with it: those (poseFrames), small grey pictures of the camera now and
  // then (sigs), the background's frames (bgs). shown: the shots counted
  // from the recording, as listed here.
  rec: null, recChunks: [], recStart: 0, recorded: null, poseFrames: [], sigs: [], bgs: [], bgEvery: 0,
  lastSig: -Infinity, lastBg: -Infinity, size: null, recomputing: false, summary: '', shown: null,
};
// Each player's ankles over this many seconds, for where they hit from.
const FEET_S = 4;
// After the end the ball net looks at the camera's recording around the
// swings found live, and the shots are counted as in a video. Recorded as
// MP4 at REC_BITS bits a second, at most REC_MAX_S (it is kept in memory).
const REC_TYPES = ['video/mp4;codecs=avc1', 'video/mp4'];
const REC_BITS = 3e6;
const REC_MAX_S = 15 * 60;
// (The recording's time line is lined up with the poses' as core/recording.js says.)
// The ball net's background frames: one every BG_EVERY_S at first, half as
// often whenever 2 * BG_SAMPLES are kept.
const BG_EVERY_S = 2;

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
  live.court = courtReader(cam.videoWidth, cam.videoHeight, LIVE_COURT_EVERY_S);
  live.mapCourt = null;
  live.court.onCourt = () => {
    const kept = steadyCourts(live.court.courts.slice(-LIVE_STEADY), cam.videoWidth, cam.videoHeight);
    live.mapCourt = { G: invert(kept[kept.length - 1].H) };
  };
  live.shotFeet = new Map();
  $('live-court').hidden = true;
  live.session = {
    id: `live-${Date.now()}`, kind: 'live', name: '即時分析', date: new Date().toISOString(), shots: [], view: null, players: 0,
  };
  live.started = performance.now();
  live.size = { w: cam.videoWidth, h: cam.videoHeight };
  live.shown = null;
  $('live-progress').hidden = true;
  $('live-video').hidden = true;
  startRecording();
  $('live-start').hidden = true;
  $('live-start').disabled = false;
  $('live-stop').hidden = false;
  $('live-tip').hidden = true;
  $('live-summary').hidden = true;
  $('live-shots').replaceChildren();
  renderHud($('live-hud'), []);
  keepAwake(true);
  requestFrame(cam, onLiveFrame);
}

// The camera recorded, when the ball is looked for and the browser records
// MP4 (live.rec).
function startRecording() {
  live.rec = null; live.recChunks = []; live.recorded = null;
  live.poseFrames = []; live.sigs = []; live.bgs = []; live.bgEvery = BG_EVERY_S;
  live.lastSig = -Infinity; live.lastBg = -Infinity;
  if (!settings.ball || typeof MediaRecorder === 'undefined' || !live.stream) return;
  const type = REC_TYPES.find((t) => MediaRecorder.isTypeSupported(t));
  if (!type) return;
  try {
    const rec = new MediaRecorder(live.stream, { mimeType: type, videoBitsPerSecond: REC_BITS });
    const chunks = [];
    live.recChunks = chunks;
    rec.ondataavailable = (e) => { if (e.data && e.data.size) chunks.push(e.data); };
    live.recStart = performance.now() / 1000;
    rec.onstart = () => { live.recStart = performance.now() / 1000; };
    rec.start(1000);
    live.rec = rec;
  } catch (err) {
    console.warn('recording:', err);
  }
}

// The recording (a Blob, or null): it stops.
function stopRecording() {
  const rec = live.rec;
  live.rec = null;
  if (!rec) return Promise.resolve(null);
  const chunks = live.recChunks;
  return new Promise((resolve) => {
    const done = () => resolve(chunks.length ? new Blob(chunks, { type: rec.mimeType || 'video/mp4' }) : null);
    rec.onstop = done;
    rec.onerror = () => resolve(null);
    try {
      if (rec.state === 'inactive') done();
      else rec.stop();
    } catch {
      resolve(null);
    }
  });
}

// What the ball net's look after the end needs of this frame (t: the
// frames' clock, s): the poses, now and then a small grey picture and a
// background frame (at the net's size).
function keepForBall(cam, t, found) {
  live.poseFrames.push({ t, people: found.map((q) => ({ number: q.number, pts: q.joints, world: q.world, points: q.points })) });
  if (t - live.lastSig >= SIG_EVERY_S) {
    live.lastSig = t;
    live.sigs.push({ t, sig: signature(cam) });
  }
  if (t - live.lastBg >= live.bgEvery) {
    live.lastBg = t;
    const k = NET_PX / Math.max(live.size.w, live.size.h);
    const picture = document.createElement('canvas');
    picture.width = Math.round(live.size.w * k);
    picture.height = Math.round(live.size.h * k);
    picture.getContext('2d').drawImage(cam, 0, 0, picture.width, picture.height);
    live.bgs.push({ t, picture });
    if (live.bgs.length >= 2 * BG_SAMPLES) {
      live.bgs = live.bgs.filter((_, i) => i % 2 === 0);
      live.bgEvery *= 2;
    }
  }
  if (t - live.recStart > REC_MAX_S) live.recorded = stopRecording();
}

function requestFrame(video, fn) {
  if (video.requestVideoFrameCallback) video.requestVideoFrameCallback(fn);
  else requestAnimationFrame((now) => fn(now, null));
}

function livePlayer(number) {
  let entry = live.players.get(number);
  if (!entry) {
    const cam = $('camera');
    entry = { p: live.players.size + 1, analyzer: null, feet: [] };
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
  if (live.rec) keepForBall(cam, t, found);
  const people = new Set(live.engine.tracker ? live.engine.tracker.confirmed() : []);
  for (const person of found) if (people.has(person.number)) livePlayer(person.number);
  for (const [number, entry] of live.players) {
    const person = found.find((q) => q.number === number);
    entry.analyzer.push(t, person ? person.joints : null, person ? person.world : null);
    if (person) entry.feet.push([t, liveAnkles(person.joints)]);
    while (entry.feet.length && entry.feet[0][0] < t - FEET_S) entry.feet.shift();
  }
  // Now and then the court (on its own thread).
  if (live.court && live.court.due(t - live.t0)) live.court.add(t - live.t0, cam);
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
  drawLiveCourt();
  const fps = live.fpsTimes.length / 2;
  const first = [...live.players.values()][0];
  const a = first && first.analyzer;
  const where = a && a.view ? ` · ${a.viewCorrected ? '視角已校正' : '視角正常'}` : '';
  const n = live.last.length;
  $('live-status').textContent = n ? `偵測中 ${n} 人 · ${fps.toFixed(0)} fps${where}` : `找不到人 · ${fps.toFixed(0)} fps`;
}

// The court map live, once the court was found: everyone where they stand,
// and where the last shots were hit from.
function drawLiveCourt() {
  const canvas = $('live-court');
  if (!live.mapCourt) return;
  canvas.hidden = false;
  const { G } = live.mapCourt;
  const players = [];
  for (const r of live.last) {
    const entry = live.players.get(r.number);
    const at = entry && standing(G, liveAnkles(r.joints));
    if (at) players.push({ p: entry.p, at });
  }
  const recent = live.session.shots.filter((x) => (x.fixed || x.key) !== NOT_A_SHOT).slice(-MAP_SHOTS.length);
  const shots = recent.map((x, k) => {
    const feet = live.shotFeet.get(`${x.p}:${x.t}`);
    return { p: x.p, from: feet ? standing(G, feet) : null, bounce: null, to: null, alpha: MAP_SHOTS[recent.length - 1 - k] };
  });
  drawCourtMap(canvas, { players, shots });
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
    // Where they stood at the contact (while it is remembered).
    const key = `${row.p}:${row.t}`;
    if (!live.shotFeet.has(key) && e.feet.length) {
      const near = e.feet.reduce((a, b) => (Math.abs(b[0] - s.time_s) < Math.abs(a[0] - s.time_s) ? b : a));
      if (Math.abs(near[0] - s.time_s) < 0.3) live.shotFeet.set(key, near[1]);
    }
    return row;
  })).sort((x, y) => x.t - y.t);
  live.session.players = live.players.size;
  live.session.view = describeView(entry.analyzer.view, entry.analyzer.viewCorrected);
  renderHud($('live-hud'), live.session.shots, { players: live.players.size, fresh: true });
  renderLiveShots();
}

function renderLiveShots() {
  const list = $('live-shots');
  list.replaceChildren(...live.session.shots.slice().reverse().map((s) => shotRow(s, {
    players: live.session.players,
    onFix: () => {
      if (!live.running) saveSession(live.session);
      else renderHud($('live-hud'), live.session.shots, { players: live.players.size });
    },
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
  const recorded = live.rec ? stopRecording() : live.recorded;
  live.recorded = null;
  stopStream();
  keepAwake(false);
  $('live-stop').hidden = true;
  $('live-start').hidden = false;
  $('live-hud').hidden = true;
  $('live-court').hidden = true;
  if (live.court) live.court.finish();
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
  live.summary = [people, s.view, found].filter(Boolean).join('；');
  renderSummary($('live-summary'), s.shots, live.summary);
  renderLiveShots();
  const report = { mode: 'live', frames: live.frames, found: live.found, delegate: live.engine.delegate,
    view: s.view, players: s.players, shots: s.shots };
  if (recorded) recomputeLive(recorded, report);
  else reportTest(report);
}

// After the end: the recording looked at as a video would be, with the poses
// found live (lined up with it: alignedOrigin), the ball net around their
// swings, and the shots counted as in a video; shown here and in the video
// tab (with the recording). Until then, or if that fails, the live shots stay.
async function recomputeLive(recorded, report) {
  const before = live.session;
  const show = (fraction, text) => {
    $('live-progress').hidden = false;
    $('live-bar').value = fraction;
    $('live-progress-text').textContent = text;
  };
  live.recomputing = true;
  $('live-start').disabled = true;
  keepAwake(true);
  show(0, '用找球模型重算中…');
  try {
    const blob = await recorded;
    if (!blob) throw new Error('沒有錄到影片');
    show(0, '載入找球模型…');
    const net = await getBallNet();
    if (!net) throw new Error('找球模型在這個瀏覽器不能執行');
    const { w, h } = live.size;
    const stamp = before.date.slice(0, 19).replace(/[-:]/g, '').replace('T', '-');
    const file = new File([blob], `live-${stamp}.mp4`, { type: blob.type || 'video/mp4' });
    show(0, '讀取錄影…');
    const reader = await openFrames(file, w, h);
    if (!reader) throw new Error('讀不了錄下來的影片');
    const got = await liveWithBall(reader, net, show);
    await showRecording(file, got, before);
    const s = vid.session;
    const said = before.shots.filter((x) => (x.fixed || x.key) !== NOT_A_SHOT).length;
    s.duration_s = before.duration_s;
    s.liveNote = `即時報了 ${said} 拍；結束後用錄影和找球模型重算，以這裡為準`;
    if (got.later) s.liveNote += `（錄影只留前 ${Math.round(REC_MAX_S / 60)} 分鐘，之後即時報的 ${got.later} 拍沒有算在這裡）`;
    saveSession(s);
    live.session = s;
    live.shown = { session: s, shots: vid.shots };
    renderLiveRecomputed();
    Object.assign(report, {
      shots: s.shots, liveShots: before.shots, players: s.players, ball: vid.players.length ? vid.players[0].result.ball : null,
      timing: vid.timing, analysis: params.has('dump') ? analysisData() : undefined,
    });
  } catch (err) {
    console.warn('recomputing with the ball:', err);
    const why = err && err.message ? err.message : String(err);
    renderSummary($('live-summary'), before.shots, [live.summary, `沒有用找球模型重算（${why}），以上是即時的結果`].filter(Boolean).join('；'));
    report.recompute = { error: why };
  } finally {
    live.recomputing = false;
    $('live-progress').hidden = true;
    $('live-start').disabled = false;
    keepAwake(false);
    reportTest(report);
  }
}

// The recording (reader: core/mp4.js) looked at with the ball net: { people
// ({ number, seq, found }), frames (the live poses on the recording's time
// line), balls, hits, tracks, courts, fps, duration, timing, later (live
// shots after the recording, when it stopped early) }.
async function liveWithBall(reader, net, show) {
  const { w, h } = live.size;
  const times = reader.track.samples.map((x) => x.t).sort((a, b) => a - b);
  const gaps = times.slice(1).map((t, i) => t - times[i]).filter((d) => d > 1e-4).sort((a, b) => a - b);
  const dt = gaps.length ? gaps[Math.floor(gaps.length / 2)] : 1 / ANALYSIS_FPS;
  const fps = Math.max(10, Math.round(100 / Math.max(1 / ANALYSIS_FPS, Math.min(0.1, dt))) / 100);
  const duration = times[times.length - 1] + dt;
  const poseTimes = live.poseFrames.map((f) => f.t);
  const poseGaps = poseTimes.slice(1).map((t, i) => t - poseTimes[i]).sort((a, b) => a - b);
  const poseInterval = poseGaps.length ? poseGaps[Math.floor(poseGaps.length / 2)] : 1 / POSE_FPS;
  const on = (origin) => live.poseFrames.map((f) => ({ t: f.t - origin, people: f.people }))
    .filter((f) => f.t >= 0 && f.t <= duration);
  // The swings, on the time line as the recorder said it started, and the
  // ball looked for around them (ALIGN_S wider: lined up after).
  let frames = on(live.recStart);
  const numbers = peopleIn(frames, live.engine, poseInterval);
  const cfg = analysisConfig();
  const swings = analyzePeople(peopleSeqs(frames, numbers, fps, w, h, duration).map((q) => q.seq), cfg, {})
    .results.map((r) => r.shots.map((x) => x.time_s));
  // (tests: &allball, all of it)
  const windows = params.has('allball') ? [[0, duration]]
    : merged(ballWindows(swings).map(([a, b]) => [Math.max(0, a - ALIGN_S), b + ALIGN_S]));
  const netFrames = net.frames(w, h);
  const bgs = live.bgs.map((b) => ({ t: b.t - live.recStart, picture: b.picture }));
  const used = new Set();
  for (const t of NetFrames.backgroundTimes(duration)) {
    let best = null;
    for (const b of bgs) if (!best || Math.abs(b.t - t) < Math.abs(best.t - t)) best = b;
    if (best && !used.has(best)) { used.add(best); netFrames.addBackground(best.picture); }
  }
  const seen = [];
  const clock = performance.now();
  const balls = await netBalls(reader, netFrames, windows, show, (t, picture) => seen.push({ t, sig: signature(picture) }));
  if (!balls) throw new Error('找球模型執行失敗');
  const origin = alignedOrigin(live.sigs, seen, live.recStart);
  frames = on(origin.at);
  const people = peopleSeqs(frames, numbers, fps, w, h, duration);
  const courts = steadyCourts(live.court ? live.court.courts.map((c) => ({ ...c, t: c.t + live.t0 - origin.at }))
    .filter((c) => c.t >= 0 && c.t <= duration) : [], w, h);
  const { results, hits, tracks } = analyzePeople(people.map((q) => q.seq), cfg, { balls, ballNet: true });
  const later = live.session.shots.filter((x) => x.t + live.t0 - origin.at > duration && (x.fixed || x.key) !== NOT_A_SHOT).length;
  return {
    people, results, frames, balls, hits, tracks, courts, fps, duration, later,
    timing: {
      how: 'live', duration, totalMs: performance.now() - clock,
      ball: {
        how: net.how, px: NET_PX, frames: netFrames.runs, ms: netFrames.runs ? Math.round(netFrames.ms / netFrames.runs) : 0,
        slowest: Math.round(netFrames.slowest), seconds: Math.round(performance.now() - clock) / 1000,
      },
      // how far the recording's start was from where the recorder said
      align: { matched: origin.matched, spread: origin.spread, shift: Math.round((origin.at - live.recStart) * 1000) / 1000 },
    },
  };
}

// The recording in the video tab, with what liveWithBall found (as a video
// analysed there), saved as the live session (before: its id and date).
async function showRecording(file, got, before) {
  const player = $('player');
  if (vid.url) URL.revokeObjectURL(vid.url);
  vid.url = URL.createObjectURL(file);
  player.src = vid.url;
  player.muted = true;
  player.controls = false;
  const shows = await new Promise((resolve) => {
    const timer = setTimeout(() => resolve(false), 5000);
    player.onloadedmetadata = () => { clearTimeout(timer); resolve(true); };
    player.onerror = () => { clearTimeout(timer); resolve(false); };
  });
  $('video-error').hidden = true;
  $('video-progress').hidden = true;
  $('video-stage').hidden = !shows;
  const { w, h } = live.size;
  vid.timing = got.timing;
  vid.analysed = { w, h, fps: got.fps, duration: got.duration, frames: got.frames, balls: got.balls, hits: got.hits,
    ballNet: true, tracks: got.tracks || [], courts: got.courts, bounces: [] };
  const players = got.people.map((q, k) => ({ p: k + 1, number: q.number, result: got.results[k], found: q.found }));
  showVideoResult(`即時分析 ${file.name.replace(/^live-|\.mp4$/g, '')}`, players, got.frames,
    { id: before.id, kind: 'live', date: before.date }, false);
}

// The live tab with the shots counted from the recording (live.shown: the
// video tab's rows, so a correction here shows there too); a row opens the
// recording at that shot.
function renderLiveRecomputed() {
  const mine = live.shown;
  if (!mine) return;
  const s = mine.session;
  const here = vid.session === s;
  const notes = [s.people, s.players > 1 ? playerCounts(s.shots, s.players) : '', s.view, s.ball, s.liveNote];
  $('live-summary').hidden = false;
  renderSummary($('live-summary'), s.shots, notes.filter(Boolean).join('；'), (s.back || []).length);
  const rows = mine.shots.map((x) => [x.t, shotRow(x, {
    players: s.players,
    onFix: () => {
      if (vid.session === s) syncShots({ list: true });
      else { s.shots = mine.shots.map(({ shot, ...rest }) => rest); saveSession(s); renderLiveRecomputed(); }
    },
    onClick: here ? () => { showTab('video'); jumpToShot(x); } : null,
  })]);
  for (const t of s.back || []) rows.push([t, opponentRow(t)]);
  rows.sort((a, b) => b[0] - a[0]);
  $('live-shots').replaceChildren(...rows.map(([, li]) => li));
  $('live-video').hidden = !here;
}
$('live-video').addEventListener('click', () => showTab('video'));

// "球員1：12 拍、球員2：8 拍"
function playerCounts(shots, players) {
  const real = shots.filter((s) => (s.fixed || s.key) !== NOT_A_SHOT);
  const out = [];
  for (let p = 1; p <= players; p++) out.push(`${playerName(p)}：${real.filter((s) => (s.p || 1) === p).length} 拍`);
  return out.join('、');
}

$('live-start').addEventListener('click', startLive);
$('live-stop').addEventListener('click', stopLive);
document.addEventListener('visibilitychange', () => {
  if (document.visibilityState === 'visible' && live.running) keepAwake(true);
});

// -------------------------------------------------------------------- court
// The court (core/court.js) is looked for every COURT_EVERY_S of a video (a
// moving camera moves it), every LIVE_COURT_EVERY_S live. Courts found this
// share of the picture's long side apart (their corners) are the same one.
const COURT_EVERY_S = 3;
const LIVE_COURT_EVERY_S = 5;
const LIVE_STEADY = 8; // live: the court the last this many found agree on
const SAME_COURT = 0.05;

// Finds the court in pictures handed to it, on its own thread
// (core/court-worker.js) where it can: due(t): whether to look again at t;
// add(t, source); finish(): the courts found, [{ t, H (court metres to
// video pixels), score }] in time order. onCourt(court) hears of each.
function courtReader(width, height, every) {
  const k = Math.min(1, COURT_PX / Math.max(width, height));
  const w = Math.max(1, Math.round(width * k)); const h = Math.max(1, Math.round(height * k));
  const canvas = document.createElement('canvas');
  canvas.width = w; canvas.height = h;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  const sx = w / width; const sy = h / height;
  const reader = {
    courts: [], pending: 0, lastT: -Infinity, worker: null, onCourt: null,
    due(t) { return this.pending === 0 && t - this.lastT >= every; },
    keep(t, c) {
      if (!c || !c.found) return;
      const H = c.H;
      const court = { t, score: c.score, H: [H[0] / sx, H[1] / sx, H[2] / sx, H[3] / sy, H[4] / sy, H[5] / sy, H[6], H[7], H[8]] };
      this.courts.push(court);
      if (this.onCourt) this.onCourt(court);
    },
    add(t, source) {
      this.lastT = t;
      ctx.drawImage(source, 0, 0, w, h);
      const img = ctx.getImageData(0, 0, w, h);
      if (this.worker) {
        this.pending++;
        this.worker.postMessage({ t, pixels: img.data.buffer, w, h }, [img.data.buffer]);
      } else {
        this.keep(t, findCourt(img));
      }
    },
    async finish() {
      const until = performance.now() + 5000;
      while (this.pending > 0 && performance.now() < until) await pause(20);
      if (this.worker) this.worker.terminate();
      this.worker = null;
      return this.courts.sort((a, b) => a.t - b.t);
    },
  };
  try {
    const worker = new Worker(new URL('./core/court-worker.js', import.meta.url), { type: 'module' });
    worker.onmessage = ({ data: m }) => { reader.pending = Math.max(0, reader.pending - 1); reader.keep(m.t, m.court); };
    worker.onerror = (e) => {
      console.warn('court thread:', e.message);
      worker.terminate();
      reader.worker = null;
      reader.pending = 0;
    };
    reader.worker = worker;
  } catch (err) {
    console.warn('court thread:', err);
  }
  return reader;
}

const COURT_CORNERS = [[-DOUBLES_HALF_WIDTH, HALF_LENGTH], [DOUBLES_HALF_WIDTH, HALF_LENGTH],
  [DOUBLES_HALF_WIDTH, -HALF_LENGTH], [-DOUBLES_HALF_WIDTH, -HALF_LENGTH]];

// Without a court found only once when the others found agree among
// themselves (taken for something else): of three or more, those with
// another one within SAME_COURT.
function steadyCourts(courts, width, height) {
  if (courts.length < 3) return courts;
  const tol = SAME_COURT * Math.max(width, height);
  const corners = courts.map((c) => COURT_CORNERS.map(([x, y]) => project(c.H, x, y)));
  const near = (i, j) => corners[i].every((p, k) => Math.hypot(p[0] - corners[j][k][0], p[1] - corners[j][k][1]) <= tol);
  const kept = courts.filter((c, i) => courts.some((d, j) => j !== i && near(i, j)));
  return kept.length ? kept : courts;
}

// The court found nearest in time to t (courts in time order), or null.
function courtAt(courts, t) {
  let best = null;
  for (const c of courts) if (!best || Math.abs(c.t - t) < Math.abs(best.t - t)) best = c;
  return best;
}

// Where the ball bounced (ball.js bounces), each time with the court found
// nearest then, not near hits (times).
function courtBounces(tracks, courts, hitTimes) {
  const out = [];
  courts.forEach((c, k) => {
    const from = k ? (courts[k - 1].t + c.t) / 2 : -Infinity;
    const to = k + 1 < courts.length ? (c.t + courts[k + 1].t) / 2 : Infinity;
    const near = tracks.filter((tr) => tr[tr.length - 1][0] >= from - 0.5 && tr[0][0] <= to + 0.5);
    for (const b of ballBounces(near, c.H, hitTimes)) if (b.t >= from && b.t < to) out.push(b);
  });
  return out.sort((a, b) => a.t - b.t);
}

// Where someone stands on the court (metres; the middle of their ankles,
// [x, y] in the picture, through G: the court's inverse homography), or
// null if not on or near it.
function standing(G, ankles) {
  const known = ankles.filter(([x, y]) => Number.isFinite(x) && Number.isFinite(y));
  if (!known.length) return null;
  const x = known.reduce((a, q) => a + q[0], 0) / known.length;
  const y = known.reduce((a, q) => a + q[1], 0) / known.length;
  const [cx, cy] = project(G, x, y);
  return Number.isFinite(cx) && Math.abs(cx) < DOUBLES_HALF_WIDTH + 6 && Math.abs(cy) < HALF_LENGTH + 8 ? [cx, cy] : null;
}
const poseAnkles = (pose, i) => ['left_ankle', 'right_ankle'].map((n) => [pose.joints[n].x[i], pose.joints[n].y[i]]);
const ANKLES = [JOINT_NAMES.indexOf('left_ankle'), JOINT_NAMES.indexOf('right_ankle')];
// Live joints: x/y interleaved in JOINT_NAMES order (pose-engine.js jointsOf).
const liveAnkles = (joints) => ANKLES.map((k) => [joints[2 * k], joints[2 * k + 1]]);

// Where a ball that bounced at court (x, y) landed, as said in the info
// panel: past the lines (of the doubles court when two are on each side),
// in a service box, or deep.
function landing([x, y], doubles) {
  const half = doubles ? DOUBLES_HALF_WIDTH : SINGLES_HALF_WIDTH;
  if (Math.abs(x) > half + 0.05 || Math.abs(y) > HALF_LENGTH + 0.05) return '出界';
  return Math.abs(y) <= SERVICE_LINE ? '發球區' : '後場';
}

// The court from above, far side up, on a canvas: the players where they
// stand ([{ p, at: [x, y], dim }]), and shots ([{ p (0: the opponent not
// followed), from, bounce, to (court [x, y] or null), alpha }]): where each
// was hit from, where it bounced, and on to who hit it next.
const MAP_MARGIN = [1.6, 2.4]; // metres shown around the doubles court
function drawCourtMap(canvas, { players = [], shots = [] }) {
  const ratio = window.devicePixelRatio || 1;
  const cw = Math.round(canvas.clientWidth * ratio); const ch = Math.round(canvas.clientHeight * ratio);
  if (!cw || !ch) return;
  if (canvas.width !== cw || canvas.height !== ch) { canvas.width = cw; canvas.height = ch; }
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, cw, ch);
  const xr = DOUBLES_HALF_WIDTH + MAP_MARGIN[0]; const yr = HALF_LENGTH + MAP_MARGIN[1];
  const s = Math.min(cw / (2 * xr), ch / (2 * yr));
  const ox = cw / 2; const oy = yr * s; // at the top
  const at = ([x, y]) => [ox + x * s, oy - y * s];
  ctx.fillStyle = 'rgba(8, 18, 12, 0.74)';
  ctx.beginPath();
  if (ctx.roundRect) ctx.roundRect(ox - xr * s, 0, 2 * xr * s, 2 * yr * s, 10 * ratio);
  else ctx.rect(ox - xr * s, 0, 2 * xr * s, 2 * yr * s);
  ctx.fill();
  const [x0, y0] = at([-DOUBLES_HALF_WIDTH, HALF_LENGTH]);
  ctx.fillStyle = 'rgba(46, 96, 150, 0.85)';
  ctx.fillRect(x0, y0, 2 * DOUBLES_HALF_WIDTH * s, 2 * HALF_LENGTH * s);
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.9)';
  ctx.lineWidth = Math.max(1, 0.08 * s);
  for (const [a, b] of COURT_LINES) {
    ctx.beginPath();
    ctx.moveTo(...at(a));
    ctx.lineTo(...at(b));
    ctx.stroke();
  }
  ctx.strokeStyle = '#c9d3ce';
  ctx.lineWidth = Math.max(1.5, 0.14 * s);
  ctx.beginPath();
  ctx.moveTo(...at([-DOUBLES_HALF_WIDTH - 0.9, 0]));
  ctx.lineTo(...at([DOUBLES_HALF_WIDTH + 0.9, 0]));
  ctx.stroke();
  const r = Math.max(3 * ratio, 0.38 * s);
  for (const shot of shots) {
    ctx.globalAlpha = shot.alpha;
    const color = shot.p ? playerColor(shot.p) : '#d9e2dc';
    ctx.lineWidth = Math.max(1.5 * ratio, 0.12 * s);
    if (shot.from && shot.bounce) {
      ctx.strokeStyle = color;
      ctx.setLineDash([3 * ratio, 3 * ratio]);
      ctx.beginPath();
      ctx.moveTo(...at(shot.from));
      ctx.lineTo(...at(shot.bounce));
      ctx.stroke();
      ctx.setLineDash([]);
    }
    if (shot.bounce && shot.to) {
      ctx.strokeStyle = 'rgba(223, 242, 74, 0.6)';
      ctx.beginPath();
      ctx.moveTo(...at(shot.bounce));
      ctx.lineTo(...at(shot.to));
      ctx.stroke();
    }
    if (shot.from) {
      ctx.strokeStyle = color;
      ctx.beginPath();
      ctx.arc(...at(shot.from), 0.8 * r, 0, 2 * Math.PI);
      ctx.stroke();
    }
    if (shot.bounce) {
      ctx.fillStyle = '#dff24a';
      ctx.strokeStyle = '#08120c';
      ctx.lineWidth = Math.max(1, 0.05 * s);
      ctx.beginPath();
      ctx.arc(...at(shot.bounce), r, 0, 2 * Math.PI);
      ctx.fill();
      ctx.stroke();
    }
  }
  ctx.globalAlpha = 1;
  for (const pl of players) {
    ctx.globalAlpha = pl.dim ? 0.35 : 1;
    ctx.fillStyle = playerColor(pl.p);
    ctx.strokeStyle = '#08120c';
    ctx.lineWidth = Math.max(1, 0.06 * s);
    ctx.beginPath();
    ctx.arc(...at(pl.at), 1.3 * r, 0, 2 * Math.PI);
    ctx.fill();
    ctx.stroke();
    if (players.length > 1) {
      ctx.fillStyle = '#08120c';
      ctx.font = `700 ${Math.round(1.6 * r)}px system-ui, sans-serif`;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(String(pl.p), ...at(pl.at));
    }
  }
  ctx.globalAlpha = 1;
}

// How faint each of the last shots on the court map is, the latest first.
const MAP_SHOTS = [1, 0.55, 0.32, 0.18];

// -------------------------------------------------------------------- video
// Poses are found in this many frames a second of video (put on an
// ANALYSIS_FPS grid in between): on SwingVision's held-out videos the learned
// models judged as well from 15 a second as from 30 (forehand/backhand a
// point lower at 12, three lower at 10), and it takes half the time.
const POSE_FPS = 15;
// Frames the ball finder's thread may be behind before frames are let go.
const BALL_BACKLOG = 12;

const vid = {
  players: [], // { p, number, result, found }: player 1 the largest
  shots: [], session: null, url: null, current: -1, seeking: false, wasPlaying: false, filter: 0,
  hudKey: '', hudVersion: 0, hudLast: { count: 0, t: 0 }, events: [],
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
  $('video-hud').hidden = true;
  $('video-court').hidden = true;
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
    // The trained ball net, where it runs (else the ball finder of ball.js).
    let net = null;
    if (settings.ball) {
      $('video-progress-text').textContent = '載入找球模型…';
      net = await getBallNet();
    }
    const started = performance.now();
    const {
      frames, frameInterval, poseInterval, balls: found, courts, how, ballThread, reader, netFrames,
    } = await decodePoses(player, engine, file, settings.ball, net);
    vid.timing = { ...engine.stats, totalMs: performance.now() - started, duration: player.duration, how, ballThread };
    const w = player.videoWidth; const h = player.videoHeight;
    // The poses on a grid of at most ANALYSIS_FPS, as the learned models
    // were trained (filled in between the frames with poses).
    const fps = Math.max(10, Math.round(100 / frameInterval) / 100);
    const impacts = await heard;
    const people = peopleSeqs(frames, peopleIn(frames, engine, poseInterval), fps, w, h, player.duration);
    // The shots are counted from the ball when it was seen sent away often
    // enough, else from the motion (only one person hitting at a time). With
    // the ball net: the ball looked for around the swings the motion found
    // (and along the rallies), the swings checked against its path.
    const seqs = people.map((q) => q.seq);
    let balls = found;
    const ballNet = !!netFrames;
    if (ballNet) {
      const swings = analyzePeople(seqs, analysisConfig(), { impacts }).results.map((r) => r.shots.map((s) => s.time_s));
      const clock = performance.now();
      balls = await netBalls(reader, netFrames, ballWindows(swings));
      vid.timing.ball = {
        how: net.how, px: NET_PX, frames: netFrames.runs, ms: netFrames.runs ? Math.round(netFrames.ms / netFrames.runs) : 0,
        slowest: Math.round(netFrames.slowest), seconds: Math.round(performance.now() - clock) / 1000,
      };
      vid.timing.totalMs = performance.now() - started;
    }
    const { results, hits, tracks } = analyzePeople(seqs, analysisConfig(), { impacts, balls, ballNet: ballNet && !!balls });
    const players = people.map((q, k) => ({ p: k + 1, number: q.number, result: results[k], found: q.found }));
    vid.analysed = { w, h, fps, duration: player.duration, frames, balls, hits, ballNet: ballNet && !!balls,
      tracks: !balls ? [] : ballNet ? tracks || [] : shownPaths(ballPaths(balls, seqs), hits),
      courts: steadyCourts(courts, w, h), bounces: [] };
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

// Each person's poses (numbers: whose, peopleIn) on a grid of fps a second
// from 0 to duration (filled in between the frames with poses), and the
// share of the frames they were found in: [{ number, seq, found }].
function peopleSeqs(frames, numbers, fps, w, h, duration) {
  return numbers.map((number) => {
    const own = frames.map((f) => {
      const q = f.people.find((x) => x.number === number);
      return { t: f.t, pts: q ? q.pts : null, world: q ? q.world : null };
    });
    const found = frames.length ? own.filter((f) => f.pts).length / frames.length : 0;
    return { number, seq: resample(own, fps, w, h, 0, duration), found };
  });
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
  const sent = new Set((hits || []).filter((x) => x.track).map((x) => x.track[0][0]));
  const likely = (tr) => {
    const v = tr.map((q) => q[3]).sort((a, b) => a - b);
    return v[Math.floor(v.length / 2)] >= 0;
  };
  return paths.filter((tr) => sent.has(tr[0][0]) || likely(tr));
}

// Looks for the ball in the whole picture of ANALYSIS_FPS frames a second
// (ball.js): each is drawn from the video on a canvas, its long side scaled
// to at most WORK_PX, and handed to the finder on its own thread
// (core/ball-worker.js), or found here where there is no such thread.
// pending: frames handed over and not yet looked at; cost: the finder's
// seconds per frame (averaged); grabCost: this thread's, for drawing it.
// If the thread fails, finish() gives null (the shots are then counted from
// the motion).
async function ballReader(player) {
  const width = player.videoWidth; const height = player.videoHeight;
  const local = new BallFinder(width, height);
  const [w, h] = local.size;
  const canvas = document.createElement('canvas');
  canvas.width = w; canvas.height = h;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  const reader = {
    pending: 0, cost: 0.03, grabCost: 0.004, lastT: -Infinity, worker: null, workerMs: 0, failed: false,
    wants(t) { return t - this.lastT >= 0.9 / ANALYSIS_FPS; },
    add(t, source = player) {
      if (this.failed || !this.wants(t)) return;
      this.lastT = t;
      const clock = performance.now();
      ctx.drawImage(source, 0, 0, w, h);
      const img = ctx.getImageData(0, 0, w, h);
      if (this.worker) {
        this.pending++;
        this.worker.postMessage({ type: 'frame', t, pixels: img.data.buffer, w, h }, [img.data.buffer]);
        this.grabCost = 0.8 * this.grabCost + 0.2 * ((performance.now() - clock) / 1000);
      } else {
        local.add(t, img);
        this.cost = 0.8 * this.cost + 0.2 * ((performance.now() - clock) / 1000);
      }
    },
    finish() {
      if (!this.worker) return Promise.resolve(local.finish());
      const worker = this.worker;
      if (this.failed) { worker.terminate(); return Promise.resolve(null); }
      return new Promise((resolve) => {
        worker.onmessage = ({ data: m }) => {
          if (m.type === 'done') this.done(m.ms);
          else if (m.type === 'frames') { worker.terminate(); resolve(m.frames); }
        };
        worker.onerror = (e) => { console.warn('ball finder thread:', e.message); worker.terminate(); resolve(null); };
        worker.postMessage({ type: 'finish' });
      });
    },
    done(ms) {
      this.pending--;
      this.workerMs += ms;
      this.cost = 0.8 * this.cost + 0.2 * (ms / 1000);
    },
  };
  // The thread, if it starts (within 3 s).
  try {
    const worker = new Worker(new URL('./core/ball-worker.js', import.meta.url), { type: 'module' });
    const ready = await new Promise((resolve) => {
      const timer = setTimeout(() => resolve(false), 3000);
      worker.onmessage = ({ data: m }) => { if (m.type === 'ready') { clearTimeout(timer); resolve(true); } };
      worker.onerror = () => { clearTimeout(timer); resolve(false); };
      worker.postMessage({ type: 'start', width, height });
    });
    if (ready) {
      worker.onmessage = ({ data: m }) => { if (m.type === 'done') reader.done(m.ms); };
      worker.onerror = (e) => { console.warn('ball finder thread:', e.message); reader.failed = true; reader.pending = 0; };
      reader.worker = worker;
    } else {
      worker.terminate();
    }
  } catch (err) {
    console.warn('ball finder thread:', err);
  }
  return reader;
}

// The ball net (core/ball-detector.js), loaded once: null where it can't run.
let ballNetLoading = null;
function getBallNet() {
  if (!ballNetLoading) ballNetLoading = loadBallNet().catch((err) => { console.warn('ball net:', err); return null; });
  return ballNetLoading;
}

// The background's frames for the ball net, taken while the poses are found:
// due(t) when one is wanted.
function background(netFrames, duration) {
  const times = NetFrames.backgroundTimes(duration);
  let next = 0;
  return {
    due: (t) => next < times.length && t >= times[next],
    add(t, picture) {
      netFrames.addBackground(picture);
      while (next < times.length && t >= times[next]) next++;
    },
  };
}

const videoProgress = (fraction, text) => {
  $('video-bar').value = fraction;
  $('video-progress-text').textContent = text;
};

// The ball net on the frames (ANALYSIS_FPS a second) in the windows ([from,
// to] s, in time order), decoded again (reader: core/mp4.js; only the groups
// of frames that show them): the ball frames, or null if that failed.
// show(fraction, text): how far it is; seen(t, picture): each frame looked at.
async function netBalls(reader, netFrames, windows, show = videoProgress, seen = null) {
  if (!windows.length) return [];
  const total = windows.reduce((a, [x, y]) => a + (y - x), 0) || 1;
  let w = 0;
  let last = -Infinity;
  let covered = 0;
  let breath = performance.now();
  const inside = (t) => {
    while (w < windows.length && t > windows[w][1]) { covered += windows[w][1] - windows[w][0]; w++; }
    return w < windows.length && t >= windows[w][0];
  };
  show(0, '找球中…');
  try {
    await reader.run(
      (t) => inside(t) && t - last >= 0.9 / ANALYSIS_FPS,
      async (t, picture) => {
        last = t;
        await netFrames.add(t, picture);
        if (seen) seen(t, picture);
        if (performance.now() - breath > 200) {
          const fraction = Math.min(1, (covered + Math.max(0, t - windows[w][0])) / total);
          show(fraction, `找球中… ${Math.round(100 * fraction)}%`);
          await pause(0);
          breath = performance.now();
        }
      },
      windows,
    );
    return await netFrames.finish();
  } catch (err) {
    console.warn('ball net:', err);
    return null;
  }
}

// Finds everyone in POSE_FPS frames a second of the video, and the ball (if
// withBall) in ANALYSIS_FPS. The frames are decoded from the file one after
// the other where the browser can (core/mp4.js), else the video is played.
// Returns { frames: [{ t, people: [{ number, pts, world, points }] }] in time
// order, frameInterval: the video's (s, at least 1 / ANALYSIS_FPS),
// poseInterval: s between the frames with poses, balls: the ball frames (or
// null), courts: the courts found (courtReader), how: 'decoded' | 'played' }.
async function decodePoses(player, engine, file, withBall, net = null) {
  const w = player.videoWidth; const h = player.videoHeight;
  const duration = player.duration;
  const progress = (fraction, text) => {
    $('video-bar').value = fraction;
    const people = engine.count ? ` · 場上 ${engine.count} 人` : '';
    $('video-progress-text').textContent = `${text}${people} ${Math.round(100 * fraction)}%`;
  };
  // The first run on the GPU compiles its shaders and can take seconds:
  // do it first, or the start of a played video goes by unanalysed.
  const clock = performance.now();
  await seekTo(player, 0);
  engine.warmUp(player, w, h);
  engine.reset();
  engine.stats.warmMs = performance.now() - clock;
  $('video-progress-text').textContent = '尋找場上的人…';
  if (!params.has('play')) {
    const reader = await openFrames(file, w, h).catch((err) => { console.warn(err); return null; });
    if (reader) {
      const netFrames = withBall && net ? net.frames(w, h) : null;
      const ball = withBall && !netFrames ? await ballReader(player) : null;
      const court = courtReader(w, h, COURT_EVERY_S);
      try {
        const out = await decodedPoses(reader, engine, ball, court, duration, progress, netFrames && background(netFrames, duration));
        const balls = ball ? await ball.finish() : null;
        engine.stats.ballMs = ball ? ball.workerMs : 0;
        return {
          ...out, balls, courts: await court.finish(), how: 'decoded', ballThread: !!(ball && ball.worker),
          reader: netFrames ? reader : null, netFrames,
        };
      } catch (err) {
        // (Then it is played instead, from the start.)
        console.warn('decoding the video failed:', err);
        if (ball) await ball.finish();
        await court.finish();
        engine.reset();
      }
    }
  }
  const ball = withBall ? await ballReader(player) : null;
  const court = courtReader(w, h, COURT_EVERY_S);
  const out = await playedPoses(player, engine, ball, court, progress);
  const balls = ball ? await ball.finish() : null;
  engine.stats.ballMs = ball ? ball.workerMs : 0;
  return { ...out, balls, courts: await court.finish(), how: 'played', ballThread: !!(ball && ball.worker) };
}

// engine.detect on one picture, its result as decodePoses gives it; cost:
// the seconds it took, averaged.
function detector(engine, w, h) {
  const d = {
    cost: 0.05,
    at(source, t, { search = true } = {}) {
      const start = performance.now();
      const found = engine.detect(source, w, h, t, { search });
      d.cost = 0.8 * d.cost + 0.2 * ((performance.now() - start) / 1000);
      return { t, people: found.map((q) => ({ number: q.number, pts: q.joints, world: q.world, points: q.points })) };
    },
  };
  return d;
}

const pause = (ms) => new Promise((resolve) => { setTimeout(resolve, ms); });

// Every frame of the video in turn, as fast as the analysis goes: the poses
// in POSE_FPS a second, the ball in ANALYSIS_FPS (waiting while the ball
// finder's thread is BALL_BACKLOG frames behind).
async function decodedPoses(reader, engine, ball, court, duration, progress, bg = null) {
  const frames = [];
  const detect = detector(engine, reader.width, reader.height);
  const poseStep = 1 / POSE_FPS;
  const ballStep = 1 / ANALYSIS_FPS;
  let lastPose = -Infinity;
  let lastBall = -Infinity;
  const times = [];
  let breath = performance.now();
  const started = performance.now();
  await reader.run(
    (t) => {
      times.push(t);
      return (ball && t - lastBall >= 0.9 * ballStep) || t - lastPose >= 0.9 * poseStep || court.due(t) || (bg && bg.due(t));
    },
    async (t, picture) => {
      if (court.due(t)) court.add(t, picture);
      if (bg && bg.due(t)) bg.add(t, picture);
      if (ball && t - lastBall >= 0.9 * ballStep) {
        lastBall = t;
        while (ball.pending >= BALL_BACKLOG && !ball.failed) await pause(4);
        ball.add(t, picture);
      }
      if (t - lastPose >= 0.9 * poseStep) {
        lastPose = t;
        frames.push(detect.at(picture, t));
      }
      // Now and then let the page show the progress (and hear from the
      // ball finder's thread).
      if (performance.now() - breath > 60) {
        progress(Math.min(1, t / duration), '分析中…');
        await pause(0);
        breath = performance.now();
      }
    },
  );
  times.sort((a, b) => a - b);
  const gaps = times.slice(1).map((t, i) => t - times[i]).filter((d) => d > 1e-4).sort((a, b) => a - b);
  const videoDt = gaps.length ? gaps[Math.floor(gaps.length / 2)] : ballStep;
  const poseTimes = frames.map((f) => f.t);
  const poseGaps = poseTimes.slice(1).map((t, i) => t - poseTimes[i]).sort((a, b) => a - b);
  Object.assign(engine.stats, { decodeMs: performance.now() - started, missing: 0 });
  return {
    frames,
    frameInterval: Math.max(ballStep, Math.min(0.1, videoDt)),
    poseInterval: poseGaps.length ? poseGaps[Math.floor(poseGaps.length / 2)] : poseStep,
  };
}

// Plays the video (slowly enough for the analysis to keep up) and finds
// everyone in POSE_FPS frames a second of video, and the ball in ANALYSIS_FPS
// (ball, if given: a ballReader), then goes back for the poses it missed.
// Seeking is slow on a phone, so the playback rate is set for the pose model
// and the ball finder to keep up and few frames need it. The ball is not
// looked for in the frames filled in afterwards.
async function playedPoses(player, engine, ball, court, progress) {
  const frames = [];
  const w = player.videoWidth; const h = player.videoHeight;
  const duration = player.duration;
  const detect = detector(engine, w, h);
  const detectAt = (t, options) => detect.at(player, t, options);
  const clock = performance.now();
  // The first frame is searched all over: who is on court.
  if (ball) ball.add(0);
  frames.push(detectAt(0));
  progress(0, '分析中…');
  const scanned = performance.now();

  // The video's frame interval: time between callbacks over the number of
  // frames shown in between (callbacks skip frames when detection is slow).
  const intervals = [];
  let previous = null;
  // A playback rate at which this page (the pose model, and drawing the
  // ball's frames) and the ball finder's thread keep up with the frames
  // wanted in a second of video (POSE_FPS and ANALYSIS_FPS, or fewer in a
  // video with fewer). Frames come late or are dropped when the page is
  // busy, so the rate is lowered by 15% whenever a wanted frame was skipped
  // (the ball's, when it is looked for) and raised a little after each one
  // that was not; also while the ball finder falls behind.
  const poseStep = 1 / POSE_FPS;
  const ballStep = 1 / ANALYSIS_FPS;
  const videoFps = () => {
    if (intervals.length < 5) return 60;
    const recent = intervals.slice(-15).sort((a, b) => a - b);
    return 1 / recent[Math.floor(recent.length / 2)];
  };
  let share = 0.5;
  const rate = () => {
    const fps = videoFps();
    const poses = Math.min(POSE_FPS, fps);
    const balls = ball ? Math.min(ANALYSIS_FPS, fps) : 0;
    const here = poses * detect.cost + (ball ? balls * (ball.worker ? ball.grabCost : ball.cost) : 0);
    const there = ball && ball.worker ? balls * ball.cost : 0;
    return Math.max(0.1, Math.min(1, share / Math.max(here, there)));
  };
  const steady = (t, last, step) => {
    const frameStep = Math.max(step, intervals.length ? intervals[intervals.length - 1] : step);
    share = t - last > 1.6 * frameStep ? Math.max(0.1, 0.85 * share) : Math.min(1, share + 0.005);
  };
  let lastPose = 0;
  let lastBall = 0;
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
        const t = meta.mediaTime;
        // Frames closer than a step to the last one are skipped (a 60 fps
        // video has its poses found in 15 frames a second, the ball in 30).
        if (ball && t - lastBall >= 0.9 * ballStep) {
          steady(t, lastBall, ballStep);
          lastBall = t;
          // (A finder far behind misses a frame rather than fill the memory.)
          if (ball.pending < BALL_BACKLOG) ball.add(t);
          else ball.lastT = t;
          if (ball.pending > BALL_BACKLOG / 3) share = Math.max(0.1, 0.95 * share);
        }
        if (t - lastPose >= 0.9 * poseStep) {
          if (!ball) steady(t, lastPose, poseStep);
          lastPose = t;
          frames.push(detectAt(t));
        }
        if (court.due(t)) court.add(t, player);
        player.playbackRate = rate();
        progress(t / duration, '分析中…');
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
  // Pose frames skipped while playing (or all of them without
  // requestVideoFrameCallback): seek to each one. A single frame missing
  // between two analysed ones is left to interpolation. In each gap the
  // people found just before it are followed.
  const played = frames.slice();
  const times = played.map((f) => f.t);
  const median = (xs) => xs.sort((a, b) => a - b)[Math.floor(xs.length / 2)];
  const videoDt = Math.max(1e-3, intervals.length ? median(intervals.slice()) : ballStep);
  const frameInterval = Math.max(ballStep, Math.min(0.1, videoDt));
  // (Every other frame of a 24-30 fps video, every fourth of a 60 fps one.)
  const dt = Math.min(0.15, Math.max(1, Math.round(poseStep / videoDt)) * videoDt);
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
    frames.push(detectAt(t, { search }));
    progress((k + 1) / missing.length, '補分析漏掉的畫面…');
  }
  frames.sort((a, b) => a.t - b.t);
  Object.assign(engine.stats, { scanMs: scanned - clock, playMs: playedAt - scanned,
    gapMs: performance.now() - playedAt, missing: missing.length });
  return { frames, frameInterval, poseInterval: dt };
}

// What the soundtrack did (pipeline.by_sound), over everyone.
function soundNote(checks) {
  if (!checks.length || checks.every((c) => !c)) return settings.impactSound ? '讀不到影片的聲音，只用動作判斷' : '';
  const used = checks.filter((c) => c && c.used);
  if (!used.length) return '影片裡聽不到擊球聲，只用動作判斷';
  const sum = (key) => used.reduce((a, c) => a + c[key], 0);
  return `用擊球聲確認了 ${sum('confirmed')} 次揮拍，略過 ${sum('dropped')} 次沒有擊球聲的動作`;
}

// What the ball did (pipeline.analyze_people's check, the same for everyone);
// timing: the ball net's (vid.timing.ball), when it was used.
function ballNote(check, timing = null) {
  if (!check) return '';
  if (check.finder === 'net') {
    const back = check.back && check.back.length
      ? `；對面 ${check.back.length} 拍：從球的來回推算（只有拍數）` : '';
    const speed = timing && timing.frames
      ? `（找球模型 ${timing.how}，${timing.frames} 張畫面，每張 ${timing.ms} ms，共 ${Math.round(timing.seconds)} 秒）` : '';
    return `用找球模型確認擊球：${check.kept} 拍裡 ${check.hits} 拍看到球從球員手邊打出去${back}${speed}`;
  }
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

const notesOf = (s) => [s.people, s.view, s.ball, s.sound, s.liveNote].filter(Boolean).join('；');

// own: the session's id, kind and date when it is not a new video's (a live
// session's recording); report: whether a test hears of it.
function showVideoResult(name, players, frames, own = null, report = true) {
  vid.players = players;
  vid.filter = 0;
  vid.hudKey = '';
  vid.hudLast = { count: 0, t: 0 };
  vid.shots = players.flatMap((pl) => pl.result.shots.map((s) => ({ ...sessionShot(s, pl.p), shot: s })))
    .sort((a, b) => a.t - b.t || a.p - b.p);
  const main = players[0] ? players[0].result : null;
  vid.session = {
    id: `video-${Date.now()}`, kind: 'video', name, date: new Date().toISOString(), players: players.length,
    view: main ? describeView(main.view, main.view_corrected) : '',
    sound: soundNote(players.map((pl) => pl.result.sound)),
    ball: ballNote(main && main.ball, vid.timing && vid.timing.ball),
    shots: vid.shots.map(({ shot, ...rest }) => rest),
    back: (main && main.ball && main.ball.used && main.ball.back) || [],
    ...(own || {}),
  };
  // Where the ball bounced on the court found (not near the shots).
  const a = vid.analysed;
  if (a) {
    const hitTimes = [...vid.shots.map((r) => r.t), ...vid.session.back, ...(a.hits || []).map((x) => x.t)];
    a.bounces = a.courts.length && a.tracks.length ? courtBounces(a.tracks, a.courts, hitTimes) : [];
  }
  vid.events = mapEvents();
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
  renderAccuracy();
  $('video-labels-status').hidden = true;
  if (!report) return;
  reportTest({ mode: 'video', frames: frames.length, found: frames.filter((f) => f.people.length).length,
    players: players.map((pl) => ({ p: pl.p, found: pl.found, shots: pl.result.shots.length })), timing: vid.timing,
    view: vid.session.view, sound: main && main.sound, ball: main && main.ball, shots: vid.session.shots,
    hits: vid.analysed && vid.analysed.hits && vid.analysed.hits.map((x) => [Math.round(x.t * 100) / 100, x.person + 1]),
    poses: params.has('dump') ? frames.map((f) => [f.t, f.people.map((q) => [q.number, Array.from(q.pts), q.world && Array.from(q.world)])]) : undefined,
    // (and the data file as uploaded: scripts/phone_data.py redoes the analysis from it)
    analysis: params.has('dump') && vid.analysed ? analysisData() : undefined });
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

// The video's length (s): as the element says, else as analysed (a recording
// whose length the element does not know).
function videoDuration() {
  const d = $('player').duration;
  return Number.isFinite(d) && d > 0 ? d : (vid.analysed ? vid.analysed.duration : 0);
}

function renderVideoMarks() {
  const duration = videoDuration() || 1;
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
    const remove = () => {
      vid.shots.splice(vid.shots.indexOf(s), 1);
      syncShots();
    };
    const li = shotRow(s, {
      players: vid.players.length,
      onFix: () => {
        if (s.added && s.fixed === NOT_A_SHOT) remove();
        else syncShots({ list: false });
      },
      onPlayer: s.added ? () => syncShots() : null,
      onRemove: s.added ? remove : null,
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

// After the shots changed (corrected, added, taken away, labels loaded): the
// saved session, the info panel, the court map, the list (unless list is
// false: a label was just picked there), the marks, summary and accuracy.
function syncShots({ list = true } = {}) {
  vid.session.checked = true;
  vid.shots.sort((a, b) => a.t - b.t || a.p - b.p);
  vid.events = mapEvents();
  vid.session.shots = vid.shots.map(({ shot, ...rest }) => rest);
  vid.hudVersion++;
  saveSession(vid.session);
  if (list) renderVideoShots(); else renderVideoMarks();
  renderVideoSummary();
  renderAccuracy();
  if (live.shown && live.shown.session === vid.session) renderLiveRecomputed();
}

// A shot the app missed, added by the user at t: whose (p) and what (key).
function addedShot(t, p, key) {
  return { t: Math.round(t * 100) / 100, p, key: null, label: null, speed: null, score: null, ball: null,
    fixed: key, added: true, shot: null };
}

// Who most likely hit at t (a shot added by hand): of the players, the one
// whose wrists moved fastest (torso lengths a second) within HITTER_WINDOW_S.
const HITTER_WINDOW_S = 0.3;
function likelyHitter(t) {
  const a = vid.analysed;
  if (vid.filter) return vid.filter;
  if (!a || vid.players.length < 2) return vid.players.length ? vid.players[0].p : 1;
  const at = (name) => JOINT_NAMES.indexOf(name);
  const wrists = [at('left_wrist'), at('right_wrist')];
  const [ls, rs, lh, rh] = ['left_shoulder', 'right_shoulder', 'left_hip', 'right_hip'].map(at);
  const torso = (q) => Math.hypot((q[2 * ls] + q[2 * rs] - q[2 * lh] - q[2 * rh]) / 2,
    (q[2 * ls + 1] + q[2 * rs + 1] - q[2 * lh + 1] - q[2 * rh + 1]) / 2);
  let best = vid.players[0].p; let top = -1;
  for (const pl of vid.players) {
    let prev = null; let fastest = 0;
    for (const f of a.frames) {
      if (f.t < t - HITTER_WINDOW_S || f.t > t + HITTER_WINDOW_S) continue;
      const q = f.people.find((x) => x.number === pl.number);
      if (!q) { prev = null; continue; }
      const size = torso(q.pts);
      if (prev && size > 0 && f.t > prev.t) {
        for (const w of wrists) {
          const v = Math.hypot(q.pts[2 * w] - prev.pts[2 * w], q.pts[2 * w + 1] - prev.pts[2 * w + 1]) / (f.t - prev.t) / size;
          if (Number.isFinite(v)) fastest = Math.max(fastest, v);
        }
      }
      prev = { t: f.t, pts: q.pts };
    }
    if (fastest > top) { top = fastest; best = pl.p; }
  }
  return best;
}

// 補一拍: a shot the app missed, at the video's current time (pause on the
// hit first), of whoever most likely hit then; the user then sets what it was.
function addMissedShot() {
  if (!vid.session) return;
  const player = $('player');
  player.pause();
  vid.shots.push(addedShot(player.currentTime, likelyHitter(player.currentTime), LABELS[0].key));
  syncShots();
}

// How right the app was, going by the user's corrections (or the labels
// loaded): shots found and missed, and of those found the label, the kind of
// stroke and forehand/backhand.
function renderAccuracy() {
  const el = $('video-accuracy');
  const shots = vid.session.shots.filter(shownShot);
  const found = shots.filter((s) => !s.added);
  const real = found.filter((s) => (s.fixed || s.key) !== NOT_A_SHOT);
  const extra = found.length - real.length;
  const missed = shots.filter((s) => s.added && s.fixed !== NOT_A_SHOT).length;
  const right = real.filter((s) => !s.fixed).length;
  if (!vid.session.checked) {
    el.textContent = '還沒有修改。看影片時發現判斷錯了就在上面改掉；漏掉的球，把影片停在擊球那一刻再按「＋ 補一拍漏掉的球」；'
      + '也可以載入之前存的標註檔（這個 App 下載的 CSV／JSON）。這裡就會算出準確率。';
    return;
  }
  const part = (key) => key.split('|');
  const kindRight = real.filter((s) => part(s.fixed || s.key)[0] === part(s.key)[0]).length;
  const sided = real.filter((s) => part(s.fixed || s.key)[1] && part(s.key)[1]);
  const sideRight = sided.filter((s) => part(s.fixed || s.key)[1] === part(s.key)[1]).length;
  const pct = (a, b) => (b ? `${Math.round((100 * a) / b)}%` : '—');
  el.replaceChildren(...[
    `依你的修改，實際 ${real.length + missed} 拍：App 找到 ${real.length} 拍（${pct(real.length, real.length + missed)}），`
      + `漏掉 ${missed} 拍，多抓 ${extra} 拍（不是擊球）。`,
    `找到的 ${real.length} 拍裡，球種完全對 ${right} 拍（${pct(right, real.length)}）；`
      + `擊球類型（發球／落地球／截擊／高壓）對 ${kindRight} 拍（${pct(kindRight, real.length)}）；`
      + `正反拍對 ${sideRight}／${sided.length} 拍（${pct(sideRight, sided.length)}）。`,
  ].map((text) => Object.assign(document.createElement('div'), { textContent: text })));
}

// The labels in a file the user saved earlier: [{ t, p (or null), key }],
// the real shots only. This app's CSV (its label and corrected columns, a
// missed shot's label being （漏抓）) or JSON (a session or analysis data:
// shots with key and fixed), or a labels CSV as `tennis-ai analyze --labels`
// reads (time_s, stroke, side, spin, and optionally player).
const MISSED_LABEL = '（漏抓）';
function labelsFromFile(name, text) {
  const keyOfLabel = (label) => (label === labelOf(NOT_A_SHOT) ? NOT_A_SHOT
    : (LABELS.find((o) => o.label === label) || {}).key || null);
  if (/\.json$/i.test(name) || text.trimStart().startsWith('{')) {
    const data = JSON.parse(text);
    if (!Array.isArray(data.shots)) throw new Error('這個 JSON 檔裡沒有擊球（shots）');
    return data.shots.map((s) => ({ t: Number(s.t), p: s.p || null, key: s.fixed || s.key }))
      .filter((s) => Number.isFinite(s.t) && s.key && s.key !== NOT_A_SHOT);
  }
  const rows = csvRows(text.replace(/^\uFEFF/, ''));
  if (rows.length < 2) throw new Error('檔案裡沒有資料');
  const head = rows[0].map((h) => h.trim().toLowerCase());
  const col = (name) => head.indexOf(name);
  const out = [];
  for (const r of rows.slice(1)) {
    const t = Number(r[col('time_s')]);
    if (!Number.isFinite(t)) continue;
    const p = col('player') >= 0 ? Number(r[col('player')]) || null : null;
    let key = null;
    if (col('stroke') >= 0) {
      const [stroke, side, spin] = ['stroke', 'side', 'spin'].map((c) => (col(c) >= 0 ? (r[col(c)] || '').trim() : ''));
      const same = LABELS.filter((o) => o.stroke === stroke && (o.side || '') === side);
      key = (same.find((o) => (o.spin || '') === spin) || same[0] || {}).key || null;
    } else if (col('label') >= 0) {
      const corrected = col('corrected') >= 0 ? (r[col('corrected')] || '').trim() : '';
      const label = (r[col('label')] || '').trim();
      key = keyOfLabel(corrected || (label === MISSED_LABEL ? '' : label));
    }
    if (key && key !== NOT_A_SHOT) out.push({ t, p, key });
  }
  if (!out.length && rows.length > 1) throw new Error('看不懂這個檔案的欄位（要有 time_s 和 label／corrected，或 stroke、side、spin）');
  return out;
}

// A CSV's rows (fields may be quoted, with "" for a quote).
function csvRows(text) {
  const rows = []; let row = []; let field = ''; let quoted = false;
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (quoted) {
      if (c === '"' && text[i + 1] === '"') { field += '"'; i++; } else if (c === '"') quoted = false; else field += c;
    } else if (c === '"') quoted = true;
    else if (c === ',') { row.push(field); field = ''; }
    else if (c === '\n' || c === '\r') {
      if (c === '\r' && text[i + 1] === '\n') i++;
      row.push(field); field = '';
      if (row.some((v) => v !== '')) rows.push(row);
      row = [];
    } else field += c;
  }
  row.push(field);
  if (row.some((v) => v !== '')) rows.push(row);
  return rows;
}

// The labels (labelsFromFile) taken as the truth: each is matched to the
// nearest shot found within TRUTH_MATCH_S (the same player's, when there are
// several), as the evaluation does; those not found are added as missed, the
// shots found but not in the labels are not shots. Earlier corrections are
// replaced. Returns how many were matched.
const TRUTH_MATCH_S = 0.3;
function applyLabels(truth) {
  vid.shots = vid.shots.filter((s) => !s.added);
  for (const s of vid.shots) s.fixed = null;
  const several = vid.players.length > 1;
  const used = new Set();
  const found = vid.shots.length;
  for (const tr of [...truth].sort((a, b) => a.t - b.t)) {
    const own = several && tr.p && tr.p <= vid.players.length;
    let best = -1; let bestDt = TRUTH_MATCH_S;
    for (let i = 0; i < found; i++) {
      const s = vid.shots[i];
      if (used.has(i) || (own && s.p !== tr.p)) continue;
      const dt = Math.abs(s.t - tr.t);
      if (dt <= bestDt) { best = i; bestDt = dt; }
    }
    if (best >= 0) {
      used.add(best);
      const s = vid.shots[best];
      s.fixed = tr.key === s.key ? null : tr.key;
    } else {
      vid.shots.push(addedShot(tr.t, own ? tr.p : likelyHitter(tr.t), tr.key));
    }
  }
  for (let i = 0; i < found; i++) if (!used.has(i)) vid.shots[i].fixed = NOT_A_SHOT;
  syncShots();
  return used.size;
}

// The ball (ball.js) at t where it was followed: its path over the last half
// second, in the colour of whoever sent it away (orange otherwise).
const TRAIL_S = 0.5;
function drawBalls(view, t) {
  const a = vid.analysed;
  if (!a || !a.tracks.length) return;
  const { ctx, s, x0, y0, w } = view;
  const r = Math.max(7, w / 45);
  const sent = new Map((a.hits || []).filter((hit) => hit.track).map((hit) => [hit.track[0][0], hit.person + 1]));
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

// The shots of the video as the court map shows them, in time order: { t, p
// (0: the opponent seen in the ball only), bounce (the first after it, before
// the next shot, or null), from (where the hitter stood, court metres, or
// null) }; each shot's row is given where it landed (row.landing).
function mapEvents() {
  const a = vid.analysed;
  if (!a) return [];
  const doubles = vid.players.length > 2;
  const events = vid.shots.filter((r) => (r.fixed || r.key) !== NOT_A_SHOT).map((r) => ({ t: r.t, p: r.p, row: r }))
    .concat((vid.session.back || []).map((t) => ({ t, p: 0, row: null })))
    .sort((x, y) => x.t - y.t);
  for (const r of vid.shots) r.landing = null;
  events.forEach((e, k) => {
    const next = events[k + 1];
    const until = Math.min(next ? next.t : Infinity, e.t + 3);
    e.bounce = a.bounces.find((b) => b.t > e.t + 0.1 && b.t < until) || null;
    const court = courtAt(a.courts, e.t);
    const pl = e.p && vid.players.find((x) => x.p === e.p);
    e.from = null;
    if (pl && court) {
      const pose = pl.result.pose;
      const i = Math.max(0, Math.min(pose.n - 1, Math.round(e.t * pose.fps)));
      e.from = standing(invert(court.H), poseAnkles(pose, i));
    }
    // (A bounce on the hitter's own side is not where their shot landed.)
    if (e.row && e.bounce && !(e.from && Math.sign(e.from[1]) === Math.sign(e.bounce.court[1]))) {
      e.row.landing = landing(e.bounce.court, doubles);
    }
  });
  return events;
}

// The court map at time t of the video (when the court was found): where
// everyone stands, the last shots shown so far, each one's bounce once the
// video has got there.
function drawVideoCourt(t) {
  const a = vid.analysed;
  const canvas = $('video-court');
  if (!a || !a.courts || !a.courts.length) {
    canvas.hidden = true;
    return;
  }
  canvas.hidden = false;
  const G = invert(courtAt(a.courts, t).H);
  const players = [];
  for (const pl of vid.players) {
    const pose = pl.result.pose;
    const i = Math.round(t * pose.fps);
    if (i < 0 || i >= pose.n) continue;
    const at = standing(G, poseAnkles(pose, i));
    if (at) players.push({ p: pl.p, at, dim: !shownShot({ p: pl.p }) });
  }
  const events = vid.events || [];
  const shown = events.filter((e) => e.t <= t && (e.p ? shownShot(e) : !vid.filter)).slice(-MAP_SHOTS.length);
  const shots = shown.map((e, k) => {
    const next = events[events.indexOf(e) + 1];
    const bounce = e.bounce && e.bounce.t <= t ? e.bounce.court : null;
    const to = bounce && next && next.t <= t && next.p ? next.from : null;
    return { p: e.p, from: e.from, bounce, to, alpha: MAP_SHOTS[shown.length - 1 - k] };
  });
  drawCourtMap(canvas, { players, shots });
}

// The info panel at time t of the video: the shots shown up to then (drawn
// again only when that changes).
function drawVideoHud(t) {
  const upto = vid.shots.filter((s) => shownShot(s) && s.t <= t);
  const others = vid.filter ? 0 : (vid.session.back || []).filter((b) => b <= t).length;
  const key = `${vid.filter}|${upto.length}|${others}|${vid.hudVersion}`;
  if (key === vid.hudKey) return;
  // A new shot while playing flashes; one reached by jumping does not.
  const last = vid.hudLast;
  const fresh = !$('player').paused && upto.length === last.count + 1 && t - last.t < 0.5;
  vid.hudKey = key;
  vid.hudLast = { count: upto.length, t };
  renderHud($('video-hud'), upto, {
    total: vid.shots.filter((s) => shownShot(s) && s.fixed !== NOT_A_SHOT).length
      + (vid.filter ? 0 : (vid.session.back || []).length),
    others, players: vid.players.length, fresh,
  });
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
      if (!row.shot) return; // added by the user: no swing known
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
    }
    drawVideoHud(player.currentTime);
    drawVideoCourt(player.currentTime);
    if (active !== vid.current) {
      vid.current = active;
      for (const li of $('video-shots').children) li.classList.toggle('current', Number(li.dataset.index) === active);
      for (const b of $('video-marks').children) b.classList.toggle('current', Number(b.dataset.index) === active);
    }
    if (vid.hudLast) vid.hudLast.t = player.currentTime;
    const duration = videoDuration();
    if (!vid.seeking && duration) $('video-seek').value = String(Math.round((1000 * player.currentTime) / duration));
    $('video-play').textContent = player.paused ? '▶ 播放' : '❚❚ 暫停';
    $('video-clock').textContent = `${player.currentTime.toFixed(1)} / ${fmt(duration, 1)} s`;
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
  if (videoDuration()) player.currentTime = (Number($('video-seek').value) / 1000) * videoDuration();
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
  session.shots.forEach((s, i) => rows.push([i + 1, s.t, s.p || 1, s.added ? MISSED_LABEL : labelOf(s.key),
    s.fixed ? labelOf(s.fixed) : '', s.speed ?? '', s.score ?? '']));
  return `﻿${rows.map((r) => r.map((v) => `"${String(v).replace(/"/g, '""')}"`).join(',')).join('\n')}\n`;
}

const stem = (name) => name.replace(/\.[^.]+$/, '');
$('video-add').addEventListener('click', addMissedShot);
$('video-labels').addEventListener('click', () => $('video-labels-file').click());
$('video-labels-file').addEventListener('change', async () => {
  const input = $('video-labels-file');
  const file = input.files && input.files[0];
  input.value = '';
  if (!file || !vid.session) return;
  const status = $('video-labels-status');
  status.hidden = false;
  try {
    const truth = labelsFromFile(file.name, await file.text());
    const matched = applyLabels(truth);
    status.textContent = `已載入「${file.name}」的 ${truth.length} 拍標註：對上 App 找到的 ${matched} 拍，`
      + `其餘 ${truth.length - matched} 拍補成漏掉的球。之前在列表上的修改被標註取代。`;
  } catch (err) {
    status.textContent = `載入失敗：${err && err.message ? err.message : err}`;
  }
});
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
    // 'net': the balls are the ball net's (core/ball-detector.js), looked for
    // only around the swings; 'finder': ball.js BallFinder's.
    ball_finder: a.ballNet ? 'net' : 'finder',
    ball_net: a.ballNet && vid.timing ? vid.timing.ball : null,
    balls: a.balls && a.balls.map((f) => [round(f.t, 1e4),
      f.blobs.map((b) => [round(b.x, 10), round(b.y, 10), round(b.area, 10), round(b.score, 1e3)])]),
    view: vid.session.view, shots: vid.session.shots,
    // The courts found ([t, H: court metres to picture pixels]) and where
    // the ball bounced ([t, x, y (picture), court x, court y]).
    courts: (a.courts || []).map((c) => [round(c.t, 1e3), ...c.H.map((v) => Number(v.toPrecision(9)))]),
    bounces: (a.bounces || []).map((b) => [round(b.t, 1e3), round(b.x, 10), round(b.y, 10), round(b.court[0], 100), round(b.court[1], 100)]),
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
    if (live.running || live.recomputing || !$('video-progress').hidden || vid.session) $('update').hidden = false;
    else location.reload();
  });
}
$('update').addEventListener('click', () => location.reload());

// For automated tests: ?video=<url> analyses that video, ?live=<seconds>
// runs the camera for that long (&allball: the ball looked for in all the
// recording after, not only around the swings); the result goes to
// #test-report.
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
window.addEventListener('error', (e) => reportTest({ error: `${e.message} (${String(e.filename).split('/').pop()}:${e.lineno})` }));
