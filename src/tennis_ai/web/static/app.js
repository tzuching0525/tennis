'use strict';

const $ = (id) => document.getElementById(id);
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

// localStorage can be unavailable (private browsing); the page still works without it.
const store = {
  get(key, fallback = null) {
    try { const v = localStorage.getItem(key); return v === null ? fallback : v; } catch { return fallback; }
  },
  set(key, value) {
    try { localStorage.setItem(key, value); } catch { /* ignore */ }
  },
};

const NOT_A_SHOT = 'none';
const LABEL_HOLD_S = 1.2; // how long a shot's label stays on screen after contact

const state = {
  file: null,
  objectUrl: null,
  result: null,
  rows: [], // {time_s, predicted (key|null), actual (key), shot (object|null)}
  labels: {}, // key -> label option
  mode: 'video', // 'video' plays the file; 'sim' animates the skeleton alone
  simTime: 0,
  simPlaying: false,
  rate: 1,
  lastTick: 0,
  seeking: false,
  selected: -1,
  currentRow: -1,
  bannerText: '',
};

// ------------------------------------------------------------------ tabs
// The scoreboard has its own address (#score), so it can be bookmarked on a phone.
function showTab(tab) {
  document.querySelectorAll('.tabs button').forEach((b) => b.classList.toggle('active', b.dataset.tab === tab));
  for (const name of ['analyze', 'score']) $(`tab-${name}`).hidden = tab !== name;
  if (tab === 'score') refreshScore();
}
document.querySelectorAll('.tabs button').forEach((btn) => {
  btn.addEventListener('click', () => {
    history.replaceState(null, '', btn.dataset.tab === 'score' ? '#score' : window.location.pathname + window.location.search);
    showTab(btn.dataset.tab);
  });
});

// ---------------------------------------------------------- remembered settings
for (const id of ['hand', 'model']) {
  const saved = store.get(`tennis-${id}`);
  if (saved && [...$(id).options].some((o) => o.value === saved)) $(id).value = saved;
  $(id).addEventListener('change', () => store.set(`tennis-${id}`, $(id).value));
}

// ---------------------------------------------------------------- file input
function pickFile(file) {
  if (!file) return;
  state.file = file;
  $('file-name').textContent = `${file.name}（${(file.size / 1e6).toFixed(1)} MB）`;
  $('analyze-btn').disabled = false;
}
$('file').addEventListener('change', () => pickFile($('file').files[0]));
const drop = $('drop');
for (const ev of ['dragenter', 'dragover']) {
  drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add('over'); });
}
for (const ev of ['dragleave', 'drop']) {
  drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove('over'); });
}
drop.addEventListener('drop', (e) => pickFile(e.dataTransfer.files[0]));

// ------------------------------------------------------------- busy / errors
function setBusy(busy) {
  $('analyze-btn').disabled = busy || !state.file;
  $('demo-btn').disabled = busy;
  $('progress').hidden = !busy;
  if (!busy) setProgress(0, '');
}
function setProgress(fraction, text) {
  $('bar-fill').style.width = `${Math.round(Math.max(0, Math.min(1, fraction)) * 100)}%`;
  $('progress-text').textContent = text;
}
function showError(message) {
  $('error').textContent = message || '';
  $('error').hidden = !message;
}
function fmtDuration(s) {
  if (s < 60) return `${Math.max(1, Math.round(s))} 秒`;
  return `${Math.floor(s / 60)} 分 ${Math.round(s % 60)} 秒`;
}

// ------------------------------------------------------------------ analysis
$('analyze-btn').addEventListener('click', () => {
  const file = state.file;
  if (!file) return;
  setBusy(true);
  showError('');
  const query = new URLSearchParams({
    name: file.name, hand: $('hand').value, model: $('model').value, view: 'auto',
  });
  const xhr = new XMLHttpRequest(); // XHR rather than fetch: it reports upload progress
  xhr.open('POST', `/api/analyze?${query}`);
  xhr.upload.onprogress = (e) => {
    if (e.lengthComputable) setProgress(e.loaded / e.total, `上傳中 ${Math.round((100 * e.loaded) / e.total)}%`);
  };
  xhr.onload = () => {
    let data;
    try { data = JSON.parse(xhr.responseText); } catch { data = { error: `伺服器回應錯誤（${xhr.status}）` }; }
    if (xhr.status >= 400 || data.error) {
      setBusy(false);
      showError(data.error);
      return;
    }
    pollJob(data.id, file);
  };
  xhr.onerror = () => {
    setBusy(false);
    showError('連不到伺服器。請確認電腦上的 tennis-ai ui 還開著。');
  };
  xhr.send(file);
});

async function pollJob(id, file) {
  for (;;) {
    let job;
    try {
      job = await (await fetch(`/api/jobs/${id}`)).json();
    } catch {
      setBusy(false);
      showError('連不到伺服器。請確認電腦上的 tennis-ai ui 還開著。');
      return;
    }
    if (job.status === 'done') {
      setBusy(false);
      showResult(job.result, file);
      return;
    }
    if (job.status === 'error' || !job.status) {
      setBusy(false);
      showError(`分析失敗：${job.error || '未知的錯誤'}`);
      return;
    }
    if (job.status === 'queued') {
      setProgress(0, '排隊中…');
    } else {
      const total = job.total_frames;
      const eta = job.eta_s != null ? `，大約還要 ${fmtDuration(job.eta_s)}` : '';
      setProgress(total ? job.done_frames / total : 0,
        `擷取骨架：第 ${job.done_frames}${total ? ` / ${total}` : ''} 格${eta}`);
    }
    await sleep(700);
  }
}

$('demo-btn').addEventListener('click', runDemo);
async function runDemo() {
  setBusy(true);
  showError('');
  setProgress(0.5, '產生示範資料…');
  try {
    const res = await fetch('/api/demo', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ hand: $('hand').value === 'left' ? 'left' : 'right' }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error);
    showResult(data, null);
    clock.play();
  } catch (e) {
    showError(`示範失敗：${e.message}`);
  } finally {
    setBusy(false);
  }
}

// ------------------------------------------------------------------- results
const video = $('video');

// keepMedia: same video, new analysis (after swapping forehand/backhand).
function showResult(result, file, keepMedia = false) {
  state.result = result;
  state.labels = Object.fromEntries(result.label_options.map((o) => [o.key, o]));
  state.selected = -1;
  state.currentRow = -1;
  state.bannerText = '';
  state.rows = result.shots.map((shot) => ({
    time_s: shot.time_s, predicted: shot.key, actual: shot.key, shot,
  }));
  if (result.truth) applyTruth(result.truth);

  $('result-error').hidden = true;
  if (!keepMedia) loadMedia(file);

  const stage = $('stage');
  stage.style.aspectRatio = `${result.width} / ${result.height}`;
  stage.style.width = `min(100%, ${((result.width / result.height) * 68).toFixed(2)}vh)`;

  $('orient-text').textContent = `正拍在畫面${result.forehand_side === 'right' ? '右' : '左'}側`;
  $('swap-sides').hidden = !result.job_id;
  const meta = [result.source, `${result.duration_s.toFixed(1)} 秒`, `分析 ${Math.round(result.fps)} fps`];
  $('meta').textContent = meta.join(' · ') + (result.saved_to ? `\n骨架資料已存到 ${result.saved_to}` : '');
  $('evaluation').hidden = !result.evaluation;
  $('evaluation').textContent = result.evaluation
    ? `示範影片的正確答案已經填在「實際」欄。\n${result.evaluation}` : '';
  $('detail-card').hidden = true;
  $('results').hidden = false;
  renderSummary();
  renderTable();
  if (!keepMedia) $('results').scrollIntoView({ behavior: 'smooth', block: 'start' });
}

function loadMedia(file) {
  if (state.objectUrl) URL.revokeObjectURL(state.objectUrl);
  state.objectUrl = null;
  $('video-note').hidden = true;
  if (file) {
    state.mode = 'video';
    state.objectUrl = URL.createObjectURL(file);
    video.hidden = false;
    video.src = state.objectUrl;
    video.playbackRate = state.rate;
  } else {
    state.mode = 'sim';
    video.pause();
    video.removeAttribute('src');
    video.load();
    video.hidden = true;
  }
  state.simTime = 0;
  state.simPlaying = false;
}

$('swap-sides').addEventListener('click', async () => {
  const r = state.result;
  if (!r || !r.job_id) return;
  const btn = $('swap-sides');
  btn.disabled = true;
  try {
    const res = await fetch(`/api/jobs/${r.job_id}/reanalyze`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ hand: r.racket_arm === 'right' ? 'left' : 'right' }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error);
    showResult(data, null, true);
  } catch (e) {
    $('result-error').textContent = `對調失敗：${e.message}`;
    $('result-error').hidden = false;
  } finally {
    btn.disabled = false;
  }
});

// For the demo: fill "actual" with the known answer, matching like the evaluator does (±0.3 s).
function applyTruth(truth) {
  const used = new Set();
  for (const t of truth) {
    let best = -1;
    let bestDt = 0.3;
    state.rows.forEach((row, i) => {
      const dt = Math.abs(row.time_s - t.time_s);
      if (!used.has(i) && dt <= bestDt) { best = i; bestDt = dt; }
    });
    if (best >= 0) {
      used.add(best);
      state.rows[best].actual = t.key;
    } else {
      state.rows.push({ time_s: t.time_s, predicted: null, actual: t.key, shot: null });
    }
  }
  state.rows.forEach((row, i) => { if (row.predicted && !used.has(i)) row.actual = NOT_A_SHOT; });
  state.rows.sort((a, b) => a.time_s - b.time_s);
}

video.addEventListener('error', () => {
  if (state.mode !== 'video' || !state.result) return;
  state.mode = 'sim';
  video.hidden = true;
  $('video-note').textContent = '這個瀏覽器播不了這種影片格式（例如 AVI，或部分 iPhone 的 HEVC 影片），所以只播放骨架動畫。分析結果不受影響。';
  $('video-note').hidden = false;
});

function labelText(key) {
  if (key === NOT_A_SHOT) return '不是擊球';
  return state.labels[key] ? state.labels[key].label : key;
}

function renderSummary() {
  const counts = new Map();
  for (const shot of state.result.shots) counts.set(shot.label_zh, (counts.get(shot.label_zh) || 0) + 1);
  const box = $('summary');
  box.replaceChildren();
  for (const [label, n] of counts) {
    const chip = document.createElement('span');
    chip.className = 'chip';
    chip.textContent = `${label} ×${n}`;
    box.append(chip);
  }
  const notes = [state.result.view, ballNote(state.result.ball), soundNote(state.result.sound)]
    .filter(Boolean);
  $('count').textContent = `AI 抓到 ${state.result.shots.length} 拍`
    + (notes.length ? `（${notes.join('；')}）` : '');
}

// What the ball did (pipeline.analyze_people).
function ballNote(check) {
  if (!check) return '';
  if (!check.used && check.hits && check.with_swing < 0.15) {
    return '看到的球大多不是球員打出去的（可能是旁邊球場的球），只用動作判斷';
  }
  if (!check.used) return `影片裡看不清楚球（只看到球被打出去 ${check.hits} 次，動作找到 ${check.swings} 次揮拍），只用動作判斷`;
  return `看到球被打出去 ${check.hits} 次，擊球數從球算`;
}

// What the soundtrack did (pipeline.by_sound).
function soundNote(check) {
  if (!check) return '';
  if (!check.used) return '影片裡聽不到擊球聲，只用動作判斷';
  return `用擊球聲確認了 ${check.confirmed} 次揮拍，略過 ${check.dropped} 次沒有擊球聲的動作`;
}

function cell(tr, text, className) {
  const td = document.createElement('td');
  if (text instanceof Node) td.append(text); else td.textContent = text;
  if (className) td.className = className;
  tr.append(td);
  return td;
}

function renderTable() {
  const body = $('shots-body');
  body.replaceChildren();
  state.rows.forEach((row, i) => {
    const tr = document.createElement('tr');
    tr.dataset.index = String(i);
    const shot = row.shot;
    cell(tr, String(i + 1));
    cell(tr, `${row.time_s.toFixed(1)} s`);
    cell(tr, shot ? shot.label_zh : '（漏抓）');
    if (shot) {
      const conf = document.createElement('span');
      const bar = document.createElement('span');
      bar.className = 'conf';
      const fill = document.createElement('span');
      fill.style.width = `${Math.round(shot.confidence * 100)}%`;
      bar.append(fill);
      conf.append(bar, `${Math.round(shot.confidence * 100)}%`);
      cell(tr, conf);
    } else {
      cell(tr, '');
    }
    const speed = shot && shot.ball_speed_kmh != null ? `${Math.round(shot.ball_speed_kmh)}` : '';
    cell(tr, speed);
    const score = shot && shot.rating && shot.rating.score != null ? Math.round(shot.rating.score) : '';
    cell(tr, String(score));

    const select = document.createElement('select');
    select.setAttribute('aria-label', `第 ${i + 1} 拍的實際球種`);
    for (const opt of state.result.label_options) select.add(new Option(opt.label, opt.key));
    select.add(new Option(row.predicted ? '不是擊球（多抓的）' : '刪除這一列', NOT_A_SHOT));
    select.value = row.actual;
    select.addEventListener('click', (e) => e.stopPropagation());
    select.addEventListener('change', () => {
      if (!row.predicted && select.value === NOT_A_SHOT) {
        state.rows.splice(i, 1);
        renderTable();
        return;
      }
      row.actual = select.value;
      markRow(tr, row);
      renderAccuracy();
    });
    cell(tr, select, 'actual');
    markRow(tr, row);
    tr.addEventListener('click', () => selectRow(i));
    body.append(tr);
  });
  state.currentRow = -1;
  renderAccuracy();
}

function markRow(tr, row) {
  tr.classList.toggle('wrong', Boolean(row.predicted) && row.actual !== row.predicted);
  tr.classList.toggle('missed', !row.predicted);
}

function renderAccuracy() {
  const detected = state.rows.filter((r) => r.predicted);
  const real = detected.filter((r) => r.actual !== NOT_A_SHOT);
  const correct = real.filter((r) => r.actual === r.predicted).length;
  const extra = detected.length - real.length;
  const missed = state.rows.filter((r) => !r.predicted).length;
  const edited = extra + missed + real.length - correct;
  if (!edited && !state.result.truth) {
    $('accuracy').textContent = '還沒有修改。看影片時發現判斷錯了，就在「實際」欄改掉，這裡會算出準確率。';
    return;
  }
  const pct = real.length ? Math.round((100 * correct) / real.length) : 0;
  let text = `依「實際」欄：AI 抓到的 ${real.length} 拍裡，判斷正確 ${correct} 拍（${pct}%）`;
  if (extra) text += `；多抓 ${extra} 拍`;
  if (missed) text += `；漏抓 ${missed} 拍`;
  $('accuracy').textContent = `${text}。`;
}

function selectRow(i) {
  const row = state.rows[i];
  if (!row) return;
  state.selected = i;
  document.querySelectorAll('#shots-body tr').forEach((tr) => {
    tr.classList.toggle('selected', Number(tr.dataset.index) === i);
  });
  clock.seek(Math.max(0, row.time_s - 1.0));
  clock.play();
  renderDetail(row);
}

function renderDetail(row) {
  const card = $('detail-card');
  const shot = row.shot;
  if (!shot) { card.hidden = true; return; }
  card.hidden = false;
  const reasons = $('reasons');
  reasons.replaceChildren();
  for (const r of shot.reasons || []) {
    const li = document.createElement('li');
    li.textContent = r;
    reasons.append(li);
  }
  const f = shot.features;
  const fmt = (v, digits = 2) => (v == null ? '—' : Number(v).toFixed(digits));
  const items = [
    ['AI 判斷', `${shot.label_zh}（信心 ${Math.round(shot.confidence * 100)}%）`],
    ['擊球時間', `${fmt(shot.time_s, 2)} 秒`],
    ['揮拍速度', `${fmt(f.peak_speed, 1)} 軀幹長度/秒`],
    ['揮拍角度', `${fmt(f.path_angle_deg, 0)}°（正 = 由下往上，負 = 由上往下）`],
    ['收拍高度', fmt(f.y_end)],
    ['揮拍長度', fmt(f.path_length)],
  ];
  if (shot.rating && shot.rating.score != null) {
    const tips = shot.rating.tips && shot.rating.tips.length ? `：${shot.rating.tips.join('；')}` : '';
    items.push(['評分', `${Math.round(shot.rating.score)}${tips}`]);
  }
  const dl = $('detail');
  dl.replaceChildren();
  for (const [k, v] of items) {
    const dt = document.createElement('dt');
    dt.textContent = k;
    const dd = document.createElement('dd');
    dd.textContent = v;
    dl.append(dt, dd);
  }
}

$('add-missed').addEventListener('click', () => {
  if (!state.result) return;
  clock.pause();
  const t = clock.time();
  const first = state.result.label_options[0].key;
  state.rows.push({ time_s: t, predicted: null, actual: first, shot: null });
  state.rows.sort((a, b) => a.time_s - b.time_s);
  renderTable();
});

function stem(name) {
  return (name || 'video').replace(/\.[^.]+$/, '').replace(/[\\/:*?"<>|\s]+/g, '_');
}
function download(filename, text, type) {
  const url = URL.createObjectURL(new Blob([text], { type }));
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

$('download-csv').addEventListener('click', () => {
  if (!state.result) return;
  const lines = ['time_s,stroke,side,spin'];
  for (const row of state.rows) {
    if (row.actual === NOT_A_SHOT) continue;
    const o = state.labels[row.actual];
    lines.push(`${row.time_s.toFixed(2)},${o.stroke},${o.side || ''},${o.spin || ''}`);
  }
  download(`${stem(state.result.source)}_labels.csv`, `${lines.join('\n')}\n`, 'text/csv');
});

$('download-json').addEventListener('click', () => {
  if (!state.result) return;
  const { frames, label_options, ...rest } = state.result;
  const corrections = state.rows.map((r) => ({
    time_s: r.time_s, predicted: r.predicted ? labelText(r.predicted) : null, actual: labelText(r.actual),
  }));
  download(`${stem(state.result.source)}_result.json`,
    JSON.stringify({ ...rest, corrections }, null, 2), 'application/json');
});

// ----------------------------------------------------------- playback clock
const clock = {
  time() { return state.mode === 'video' ? video.currentTime : state.simTime; },
  duration() {
    if (state.mode === 'video' && Number.isFinite(video.duration)) return video.duration;
    return state.result ? state.result.duration_s : 0;
  },
  playing() { return state.mode === 'video' ? !video.paused && !video.ended : state.simPlaying; },
  play() {
    if (state.mode === 'video') {
      video.play().catch(() => {});
    } else {
      if (state.simTime >= clock.duration() - 0.01) state.simTime = 0;
      state.simPlaying = true;
    }
  },
  pause() {
    if (state.mode === 'video') video.pause(); else state.simPlaying = false;
  },
  seek(t) {
    const clamped = Math.max(0, Math.min(t, clock.duration()));
    if (state.mode === 'video') video.currentTime = clamped; else state.simTime = clamped;
  },
};

$('play').addEventListener('click', () => (clock.playing() ? clock.pause() : clock.play()));
$('rate').addEventListener('change', () => {
  state.rate = Number($('rate').value);
  video.playbackRate = state.rate;
});
const seek = $('seek');
seek.addEventListener('pointerdown', () => { state.seeking = true; });
seek.addEventListener('pointerup', () => { state.seeking = false; });
seek.addEventListener('input', () => clock.seek(Number(seek.value) * clock.duration()));
$('stage').addEventListener('click', () => (clock.playing() ? clock.pause() : clock.play()));

// Keyboard: space = play/pause, arrows = one frame (when not typing in a field).
document.addEventListener('keydown', (e) => {
  if (!state.result || $('tab-analyze').hidden || e.target.closest('input, select, textarea')) return;
  if (e.key === ' ') {
    e.preventDefault();
    clock.playing() ? clock.pause() : clock.play();
  } else if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
    e.preventDefault();
    clock.pause();
    clock.seek(clock.time() + (e.key === 'ArrowRight' ? 1 : -1) / state.result.fps);
  }
});

// -------------------------------------------------------------- overlay
function activeRow(frame) {
  // The latest shot whose swing (plus the label hold time) covers this frame.
  const r = state.result;
  let found = -1;
  state.rows.forEach((row, i) => {
    if (!row.shot) return;
    const f = row.shot.features;
    const until = Math.max(f.end_frame, row.shot.contact_frame + LABEL_HOLD_S * r.fps);
    if (frame >= f.start_frame && frame <= until) found = i;
  });
  return found;
}

function draw() {
  const r = state.result;
  const canvas = $('overlay');
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth;
  const h = canvas.clientHeight;
  if (!w || !h) return;
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);

  const frame = Math.max(0, Math.min(r.num_frames - 1, Math.round(clock.time() * r.fps)));
  const pts = r.frames[frame];
  const point = (row, j) => (row[2 * j] == null ? null : [row[2 * j] * w, row[2 * j + 1] * h]);

  // The racket wrist's path during the current swing.
  const active = activeRow(frame);
  if (active >= 0) {
    const shot = state.rows[active].shot;
    const j = shot.wrist_joint;
    ctx.strokeStyle = 'rgba(223, 242, 74, 0.95)';
    ctx.lineWidth = Math.max(3, w / 180);
    ctx.lineJoin = 'round';
    ctx.beginPath();
    let pen = false;
    for (let k = shot.features.start_frame; k <= Math.min(frame, shot.features.end_frame); k++) {
      const p = point(r.frames[k], j);
      if (!p) { pen = false; continue; }
      if (pen) ctx.lineTo(p[0], p[1]); else ctx.moveTo(p[0], p[1]);
      pen = true;
    }
    ctx.stroke();
    if (frame >= shot.contact_frame) {
      const c = point(r.frames[shot.contact_frame], j);
      if (c) {
        ctx.fillStyle = '#ffffff';
        ctx.beginPath();
        ctx.arc(c[0], c[1], Math.max(5, w / 110), 0, 2 * Math.PI);
        ctx.fill();
      }
    }
  }

  // Skeleton.
  ctx.strokeStyle = '#3ee07a';
  ctx.lineWidth = Math.max(2, w / 260);
  ctx.lineCap = 'round';
  for (const [a, b] of r.edges) {
    const pa = point(pts, a);
    const pb = point(pts, b);
    if (!pa || !pb) continue;
    ctx.beginPath();
    ctx.moveTo(pa[0], pa[1]);
    ctx.lineTo(pb[0], pb[1]);
    ctx.stroke();
  }
  const head = point(pts, 0);
  if (head && state.mode === 'sim') {
    ctx.beginPath();
    ctx.arc(head[0], head[1], Math.max(6, w / 70), 0, 2 * Math.PI);
    ctx.stroke();
  }

  // Label of the shot being played.
  let text = '';
  if (active >= 0) {
    const row = state.rows[active];
    if (frame >= row.shot.contact_frame) text = row.shot.label_zh;
  }
  if (text !== state.bannerText) {
    state.bannerText = text;
    const banner = $('banner');
    banner.hidden = !text;
    banner.textContent = text;
  }
  if (active !== state.currentRow) {
    state.currentRow = active;
    document.querySelectorAll('#shots-body tr').forEach((tr) => {
      tr.classList.toggle('current', Number(tr.dataset.index) === active);
    });
  }
}

function updateControls() {
  const t = clock.time();
  const d = clock.duration();
  $('play').textContent = clock.playing() ? '❚❚' : '▶';
  if (!state.seeking && d > 0) seek.value = String(t / d);
  $('clock').textContent = `${t.toFixed(1)} / ${d.toFixed(1)} s`;
}

function tick(now) {
  const dt = state.lastTick ? (now - state.lastTick) / 1000 : 0;
  state.lastTick = now;
  if (state.mode === 'sim' && state.simPlaying) {
    state.simTime += Math.min(dt, 0.1) * state.rate;
    if (state.simTime >= clock.duration()) {
      state.simTime = clock.duration();
      state.simPlaying = false;
    }
  }
  if (state.result && !$('results').hidden) {
    draw();
    updateControls();
  }
  requestAnimationFrame(tick);
}
requestAnimationFrame(tick);

// ------------------------------------------------------------------- scoring
const SCORE_FIELDS = ['name-a', 'name-b', 'best-of', 'final-set', 'first-server', 'no-ad'];
let scorePoints = store.get('tennis-points', '');
let scoreRequest = 0;

for (const id of SCORE_FIELDS) {
  const el = $(id);
  const saved = store.get(`tennis-${id}`);
  if (saved !== null) {
    if (el.type === 'checkbox') el.checked = saved === '1'; else el.value = saved;
  }
  el.addEventListener('change', () => {
    store.set(`tennis-${id}`, el.type === 'checkbox' ? (el.checked ? '1' : '0') : el.value);
    refreshScore();
  });
}

async function refreshScore() {
  const request = ++scoreRequest;
  const body = {
    points: scorePoints,
    name_a: $('name-a').value.trim() || 'A',
    name_b: $('name-b').value.trim() || 'B',
    best_of: Number($('best-of').value),
    final_set: $('final-set').value,
    server: $('first-server').value,
    no_ad: $('no-ad').checked,
  };
  let s;
  try {
    const res = await fetch('/api/score', {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
    });
    s = await res.json();
    if (!res.ok) throw new Error(s.error);
  } catch (e) {
    $('score-error').textContent = `計分失敗：${e.message}`;
    $('score-error').hidden = false;
    return;
  }
  if (request !== scoreRequest) return; // a newer tap already answered
  $('score-error').hidden = true;
  if (s.points_used < scorePoints.length) scorePoints = scorePoints.slice(0, s.points_used);
  store.set('tennis-points', scorePoints);
  renderScore(s);
}

function renderScore(s) {
  const head = $('score-head');
  head.replaceChildren();
  const th = (text) => { const el = document.createElement('th'); el.textContent = text; head.append(el); };
  th('');
  s.sets.forEach((_, i) => th(`第${i + 1}盤`));
  if (s.winner == null) { th('局'); th(s.tiebreak ? '搶七/搶十' : '分'); }

  const body = $('score-body');
  body.replaceChildren();
  for (const p of [0, 1]) {
    const tr = document.createElement('tr');
    const name = document.createElement('td');
    name.className = 'name';
    name.textContent = s.names[p];
    if (s.winner == null && s.server === p) {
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
    if (s.winner == null) {
      const games = document.createElement('td');
      games.textContent = String(s.games[p]);
      tr.append(games);
      const points = document.createElement('td');
      points.className = 'points';
      points.textContent = s.points[p];
      tr.append(points);
    }
    body.append(tr);
  }
  $('score-text').textContent = s.text;
  $('first-server').options[0].text = s.names[0];
  $('first-server').options[1].text = s.names[1];
  $('pt-a').textContent = `${s.names[0]} 得分`;
  $('pt-b').textContent = `${s.names[1]} 得分`;
  $('pt-a').disabled = $('pt-b').disabled = s.winner != null;
  $('undo').disabled = !scorePoints.length;
}

$('pt-a').addEventListener('click', () => { scorePoints += 'A'; refreshScore(); });
$('pt-b').addEventListener('click', () => { scorePoints += 'B'; refreshScore(); });
$('undo').addEventListener('click', () => { scorePoints = scorePoints.slice(0, -1); refreshScore(); });
$('reset').addEventListener('click', () => {
  if (scorePoints && !window.confirm('清除目前的比分，重新開始？')) return;
  scorePoints = '';
  refreshScore();
});

if (window.location.hash === '#score') showTab('score');

// ?demo opens straight into the demo; ?demo&t=8 shows it paused at 8 s.
const params = new URLSearchParams(window.location.search);
if (params.has('demo')) {
  runDemo().then(() => {
    if (params.has('t')) {
      clock.pause();
      clock.seek(Number(params.get('t')) || 0);
    }
  });
}
