"""Local web interface for the prototype.

`tennis-ai ui` starts it and opens the browser. Upload a video and watch it
with the skeleton and the detected shots drawn on it. You can correct wrong
labels and download them as a labels CSV (the format `--labels` reads), or
keep score.

The server uses only the standard library. Video analysis needs the
"vision" extra, as the `analyze` command does.
"""

from __future__ import annotations

import json
import math
import os
import queue
import re
import socket
import tempfile
import threading
import time
import uuid
import webbrowser
from collections.abc import Callable
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

from .. import learned, sound
from ..classify import SIDES, SPINS, explain_swing, shot_label
from ..config import AnalysisConfig
from ..evaluation import TruthShot, evaluate
from ..pipeline import analyze_people
from ..pose import LANDMARKS, SKELETON_EDGES, PoseSequence
from ..scoring import Match, MatchFormat

STATIC_DIR = Path(__file__).with_name("static")
MAX_UPLOAD_BYTES = 4 * 1024**3
MAX_JSON_BYTES = 1024**2
KEEP_JOBS = 20
# Swings are classified fine at 30 fps (THETIS is 18), so 60 fps video is thinned out.
ANALYSIS_FPS = 30.0

# Landmarks sent to the page: the skeleton plus the nose.
JOINTS = sorted({0} | {j for edge in SKELETON_EDGES for j in edge})

CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
}

# extractor(video_path, model=..., on_progress=...) -> PoseSequence
Extractor = Callable[..., PoseSequence]


# ------------------------------------------------------------------ results
def label_key(stroke: str, side: str | None, spin: str | None) -> str:
    return "|".join(x or "" for x in (stroke, side, spin))


def label_options() -> list[dict]:
    """Every label the classifier can give, for the page's correction menus."""
    combos: list[tuple[str, str | None, str | None]] = []
    for side in SIDES:
        combos += [("groundstroke", side, spin) for spin in SPINS]
        combos.append(("volley", side, None))
    combos += [("serve", None, None), ("overhead", None, None)]
    return [
        {"key": label_key(*c), "stroke": c[0], "side": c[1], "spin": c[2], "label": shot_label(*c)}
        for c in combos
    ]


def _jsonable(x):
    """Plain JSON types, with NaN and infinity as null (browsers reject NaN)."""
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, (float, np.floating)):
        x = float(x)
        return x if math.isfinite(x) else None
    return x


def _frames(seq: PoseSequence) -> list[list[float | None]]:
    """Per frame: x0, y0, x1, y1, ... of JOINTS, as fractions of the frame size."""
    pts = seq.keypoints[:, JOINTS] / np.array([seq.width, seq.height], dtype=float)
    rows = np.round(pts.reshape(len(pts), -1), 4).tolist()
    return [[v if math.isfinite(v) else None for v in row] for row in rows]


def build_result(
    seq: PoseSequence,
    cfg: AnalysisConfig,
    source: str,
    truth: list[TruthShot] | None = None,
    impacts: list[sound.Impact] | None = None,
) -> dict:
    result = analyze_people([seq], cfg, impacts)[0]
    orient = result.orientation
    other_arm = "left" if orient.racket_arm == "right" else "right"
    shots = []
    for shot in result.shots:
        d = shot.to_dict()
        d["key"] = label_key(shot.stroke, shot.side, shot.spin)
        arm = orient.racket_arm if shot.features.hitting_wrist == "dominant" else other_arm
        d["wrist_joint"] = JOINTS.index(LANDMARKS[f"{arm}_wrist"])
        d["reasons"] = (
            learned.explain(shot.model_inputs, cfg)
            if shot.model_inputs is not None
            else explain_swing(shot.features, cfg)
        )
        shots.append(d)
    out = {
        "source": source,
        "fps": seq.fps,
        "width": seq.width,
        "height": seq.height,
        "num_frames": seq.num_frames,
        "duration_s": seq.duration_s,
        "orientation": orient.describe(),
        "view": None
        if result.view is None
        else result.view.describe() + ("，已自動校正視角" if result.view_corrected else ""),
        "racket_arm": orient.racket_arm,  # as the pose model labels it (mirrored video swaps it)
        "forehand_side": "right" if orient.forehand_sign > 0 else "left",  # side of the image
        "edges": [[JOINTS.index(a), JOINTS.index(b)] for a, b in SKELETON_EDGES],
        "frames": _frames(result.pose),
        "shots": shots,
        "label_options": label_options(),
        "settings": {"hand": cfg.handedness, "view": cfg.camera_view},
        "sound": result.sound,
        "ball": result.ball,
    }
    if truth is not None:
        out["truth"] = [
            {"time_s": t.time_s, "key": label_key(*t.label), "label": shot_label(*t.label)}
            for t in truth
        ]
        out["evaluation"] = evaluate(result.shots, truth).summary()
    return _jsonable(out)


def demo_result(hand: str = "right", view: str = "behind", seed: int = 0) -> dict:
    """The synthetic demo rally, analysed like a real video (by the rules it is drawn for)."""
    from ..synthetic import DEMO_RALLY, make_rally, rules_config

    seq, times = make_rally(DEMO_RALLY, handedness=hand, camera_view=view, seed=seed)
    truth = [TruthShot(t, *spec.truth) for t, spec in zip(times, DEMO_RALLY, strict=True)]
    cfg = rules_config(handedness=hand, camera_view="auto")
    return {**build_result(seq, cfg, "示範：合成骨架", truth), "demo": True}


_POINT_NAMES = ("0", "15", "30", "40")


def score_state(req: dict) -> dict:
    """Replay a sequence of point winners ("ABBA...") and describe the score."""
    best_of = int(req.get("best_of", 3))
    final_set = req.get("final_set", "tiebreak")
    if best_of not in (1, 3, 5):
        raise ValueError("best_of must be 1, 3 or 5")
    if final_set not in ("tiebreak", "match_tiebreak", "advantage"):
        raise ValueError("final_set must be tiebreak, match_tiebreak or advantage")
    names = (str(req.get("name_a") or "A")[:20], str(req.get("name_b") or "B")[:20])
    fmt = MatchFormat(
        sets_to_win=(best_of + 1) // 2, no_ad=bool(req.get("no_ad")), final_set=final_set
    )
    match = Match(fmt, first_server=1 if req.get("server") == "B" else 0, names=names)
    used = 0
    for ch in str(req.get("points", "")).upper():
        if ch not in "AB" or match.winner is not None:
            break
        match.point_won_by(0 if ch == "A" else 1)
        used += 1

    a, b = match.points
    if match.winner is not None:
        points = ["", ""]
    elif match.in_tiebreak:
        points = [str(a), str(b)]
    elif a >= 3 and b >= 3:
        points = ["40", "40"] if a == b else (["AD", ""] if a > b else ["", "AD"])
    else:
        points = [_POINT_NAMES[a], _POINT_NAMES[b]]
    return {
        "names": list(names),
        "sets": [list(s) for s in match.sets],
        "games": list(match.games),
        "points": points,
        "server": match.server,
        "winner": match.winner,
        "tiebreak": match.in_tiebreak,
        "text": match.score_text(),
        "points_used": used,
    }


# --------------------------------------------------------------------- jobs
@dataclass
class Job:
    id: str
    name: str
    status: str = "queued"  # queued, running, done, error
    done_frames: int = 0
    total_frames: int | None = None
    started: float | None = None
    error: str | None = None
    result: dict | None = None
    pose: PoseSequence | None = None  # kept so the page can re-analyse without re-extracting
    cfg: AnalysisConfig | None = None
    impacts: list[sound.Impact] | None = None  # from the video's soundtrack

    def reanalyze(self, hand: str) -> dict:
        """The result again with another racket arm (e.g. to swap forehand and backhand)."""
        if self.pose is None or self.cfg is None or self.result is None:
            raise ValueError("這個工作還沒分析完")
        self.cfg = self.cfg.with_overrides(handedness=hand)
        saved = self.result.get("saved_to")
        self.result = {
            **build_result(self.pose, self.cfg, self.name, impacts=self.impacts),
            "job_id": self.id,
        }
        if saved:
            self.result["saved_to"] = saved
        return self.result

    def to_dict(self) -> dict:
        eta = None
        if self.status == "running" and self.started and self.done_frames and self.total_frames:
            per_frame = (time.time() - self.started) / self.done_frames
            eta = per_frame * max(0, self.total_frames - self.done_frames)
        data = {
            "id": self.id,
            "name": self.name,
            "status": self.status,
            "done_frames": self.done_frames,
            "total_frames": self.total_frames,
            "eta_s": eta,
            "error": self.error,
        }
        if self.result is not None:
            data["result"] = self.result
        return data


def _default_extractor(path: Path, model: str, on_progress) -> PoseSequence:
    from ..video import extract_pose

    return extract_pose(
        path, model=model, progress=False, target_fps=ANALYSIS_FPS, on_progress=on_progress
    )


def _safe_stem(name: str) -> str:
    return re.sub(r"[^\w\-]+", "_", Path(name).stem)[:60] or "video"


def default_runs_dir() -> Path:
    return Path(os.environ.get("TENNIS_AI_RUNS", Path.home() / "tennis-data" / "ui-runs"))


class App:
    """Analysis jobs, run one at a time (pose extraction already uses every core)."""

    def __init__(self, extractor: Extractor | None = None, runs_dir: Path | None = None) -> None:
        self.extractor = extractor or _default_extractor
        self.runs_dir = runs_dir
        self.jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self._queue: queue.Queue = queue.Queue()
        # A daemon thread, so Ctrl+C does not wait for a running analysis.
        threading.Thread(target=self._worker, daemon=True).start()

    def submit(self, video: Path, name: str, cfg: AnalysisConfig, model: str) -> Job:
        job = Job(uuid.uuid4().hex[:12], name)
        with self._lock:
            self.jobs[job.id] = job
            for old in list(self.jobs)[:-KEEP_JOBS]:
                del self.jobs[old]
        self._queue.put((job, video, cfg, model))
        return job

    def _worker(self) -> None:
        while True:
            self._run(*self._queue.get())

    def _run(self, job: Job, video: Path, cfg: AnalysisConfig, model: str) -> None:
        job.status, job.started = "running", time.time()

        def progress(done: int, total: int | None) -> None:
            job.done_frames, job.total_frames = done, total

        try:
            seq = self.extractor(video, model=model, on_progress=progress)
            samples = sound.load_sound(video) if cfg.use_sound else None
            impacts = sound.impacts(samples) if samples is not None else None
            result = {**build_result(seq, cfg, job.name, impacts=impacts), "job_id": job.id}
            if self.runs_dir is not None:
                result["saved_to"] = str(self._save_run(job, seq, result))
            job.pose, job.cfg, job.impacts = seq, cfg, impacts
            job.result, job.status = result, "done"
        except Exception as exc:  # shown on the page
            job.error, job.status = f"{type(exc).__name__}: {exc}", "error"
        finally:
            video.unlink(missing_ok=True)

    def _save_run(self, job: Job, seq: PoseSequence, result: dict) -> Path:
        """Keep the pose (not the video) so the run can be re-analysed with `analyze-pose`."""
        assert self.runs_dir is not None
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        stem = self.runs_dir / f"{time.strftime('%Y%m%d-%H%M%S')}_{_safe_stem(job.name)}"
        pose_path = stem.with_name(stem.name + ".npz")
        seq.save(pose_path)
        summary = {
            k: v for k, v in result.items() if k not in ("frames", "label_options", "job_id")
        }
        stem.with_name(stem.name + ".json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return pose_path


# --------------------------------------------------------------------- HTTP
class Handler(BaseHTTPRequestHandler):
    app: App  # set by make_server
    server_version = "tennis-ai"

    def log_message(self, format: str, *args) -> None:
        pass  # errors are reported to the page instead

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            return self._file(STATIC_DIR / "index.html")
        if path.startswith("/static/"):
            return self._file(STATIC_DIR / path.removeprefix("/static/"))
        m = re.fullmatch(r"/api/jobs/([0-9a-f]+)", path)
        if m:
            job = self.app.jobs.get(m.group(1))
            if job is None:
                return self._json({"error": "找不到這個分析工作（伺服器可能重新啟動過）"}, 404)
            return self._json(job.to_dict())
        self._json({"error": "not found"}, 404)

    def do_POST(self) -> None:
        url = urlparse(self.path)
        try:
            if url.path == "/api/analyze":
                return self._analyze(parse_qs(url.query))
            if url.path == "/api/demo":
                req = self._read_json()
                hand, view = req.get("hand", "right"), req.get("view", "behind")
                if hand not in ("right", "left") or view not in ("behind", "front"):
                    raise ValueError("hand must be right/left, view behind/front")
                return self._json(demo_result(hand, view, int(req.get("seed", 0))))
            if url.path == "/api/score":
                return self._json(score_state(self._read_json()))
            m = re.fullmatch(r"/api/jobs/([0-9a-f]+)/reanalyze", url.path)
            if m:
                job = self.app.jobs.get(m.group(1))
                if job is None:
                    return self._json({"error": "找不到這個分析工作（伺服器可能重新啟動過）"}, 404)
                hand = self._read_json().get("hand")
                if hand not in ("right", "left", "auto"):
                    raise ValueError("hand must be right, left or auto")
                return self._json(job.reanalyze(hand))
            self._json({"error": "not found"}, 404)
        except ValueError as exc:
            self._json({"error": str(exc)}, 400)
        except Exception as exc:  # pragma: no cover - unexpected; still answer the page
            self._json({"error": f"{type(exc).__name__}: {exc}"}, 500)

    # ----------------------------------------------------------------- routes
    def _analyze(self, query: dict[str, list[str]]) -> None:
        def arg(name: str, default: str) -> str:
            return query.get(name, [default])[0]

        hand, view, model = arg("hand", "right"), arg("view", "auto"), arg("model", "full")
        if hand not in ("right", "left", "auto"):
            raise ValueError("hand must be right, left or auto")
        if view not in ("auto", "behind", "front"):
            raise ValueError("view must be auto, behind or front")
        if model not in ("lite", "full", "heavy"):
            raise ValueError("model must be lite, full or heavy")
        name = arg("name", "video")[:200]
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            raise ValueError("沒有收到影片")
        if length > MAX_UPLOAD_BYTES:
            raise ValueError("影片太大（上限 4 GB）")

        suffix = Path(name).suffix
        if not re.fullmatch(r"\.[A-Za-z0-9]{1,8}", suffix):
            suffix = ".mp4"
        fd, tmp = tempfile.mkstemp(prefix="tennis-ai-", suffix=suffix)
        try:
            with os.fdopen(fd, "wb") as fh:
                remaining = length
                while remaining:
                    chunk = self.rfile.read(min(remaining, 1 << 20))
                    if not chunk:
                        raise ValueError("上傳中斷了，請再試一次")
                    fh.write(chunk)
                    remaining -= len(chunk)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
        cfg = AnalysisConfig(handedness=hand, camera_view=view)
        job = self.app.submit(Path(tmp), name, cfg, model)
        self._json(job.to_dict(), 202)

    # ---------------------------------------------------------------- helpers
    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        if length > MAX_JSON_BYTES:
            raise ValueError("request too large")
        data = json.loads(self.rfile.read(length) or b"{}") if length else {}
        if not isinstance(data, dict):
            raise ValueError("expected a JSON object")
        return data

    def _file(self, path: Path) -> None:
        path = path.resolve()
        if not path.is_relative_to(STATIC_DIR.resolve()) or not path.is_file():
            return self._json({"error": "not found"}, 404)
        body = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", CONTENT_TYPES.get(path.suffix, "application/octet-stream"))
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, data: dict, status: int = 200) -> None:
        body = json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)


def make_server(host: str = "127.0.0.1", port: int = 8000, app: App | None = None):
    handler = type("BoundHandler", (Handler,), {"app": app or App()})
    server = ThreadingHTTPServer((host, port), handler)
    server.daemon_threads = True
    return server


def lan_addresses() -> list[str]:
    """This computer's private network addresses (what a phone on the same Wi-Fi uses)."""
    try:
        _, _, addresses = socket.gethostbyname_ex(socket.gethostname())
    except OSError:
        return []
    private = re.compile(r"^(10\.|192\.168\.|172\.(1[6-9]|2\d|3[01])\.)")
    return [a for a in addresses if private.match(a)]


def serve(
    port: int = 8000, lan: bool = False, open_browser: bool = True, save_runs: bool = True
) -> None:
    runs_dir = default_runs_dir() if save_runs else None
    try:
        server = make_server("0.0.0.0" if lan else "127.0.0.1", port, App(runs_dir=runs_dir))
    except OSError as exc:
        raise SystemExit(
            f"無法使用連接埠 {port}（{exc}）。換一個試試：tennis-ai ui --port {port + 1}"
        ) from exc
    port = server.server_address[1]
    url = f"http://127.0.0.1:{port}/"
    print(f"網球擊球分析介面：{url}　（瀏覽器沒有自動打開的話，手動開這個網址）")
    if lan:
        for address in lan_addresses():
            print(f"  手機（連同一個 Wi-Fi）打開：http://{address}:{port}/")
        print("  Windows 第一次會問要不要讓 Python 連線，選「私人網路」允許。")
    else:
        print("  想用手機打開的話，改用：tennis-ai ui --lan")
    if runs_dir is not None:
        print(f"  分析過的骨架資料存在 {runs_dir}（不想存就加 --no-save）")
    print()
    print("伺服器執行中：用網頁的期間，這個視窗不要關。")
    print("用完了再按 Ctrl+C（或直接關掉視窗）停止。", flush=True)
    if open_browser:
        threading.Timer(0.5, webbrowser.open, args=(url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n已結束。")
    finally:
        server.server_close()
