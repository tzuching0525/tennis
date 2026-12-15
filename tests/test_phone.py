"""The phone app (phone/) must analyse poses exactly like the Python package.

The JavaScript port runs in a headless Chromium browser (Edge or Chrome) on
the same pose sequences as tennis_ai.pipeline.analyze, and every shot is
compared; so are the crop helpers of video.py and the match scoring.
Skipped when no such browser is installed.
"""

from __future__ import annotations

import functools
import html
import json
import math
import os
import re
import shutil
import subprocess
import threading
from dataclasses import asdict
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

from tennis_ai import video
from tennis_ai.config import AnalysisConfig
from tennis_ai.pipeline import analyze
from tennis_ai.pose import LANDMARKS, PoseSequence
from tennis_ai.scoring import Match, MatchFormat
from tennis_ai.synthetic import DEMO_RALLY, SwingSpec, make_rally
from tennis_ai.view import turn

PHONE_DIR = Path(__file__).resolve().parents[1] / "phone"

BROWSER_CANDIDATES = [
    os.environ.get("TENNIS_AI_BROWSER", ""),
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
    shutil.which("google-chrome") or "",
    shutil.which("chromium") or "",
    shutil.which("microsoft-edge") or "",
]


def find_browser() -> str | None:
    return next((b for b in BROWSER_CANDIDATES if b and Path(b).exists()), None)


def _clean(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, np.generic):
        return _clean(value.item())
    return value


def fixture_case(name: str, seq: PoseSequence, cfg: AnalysisConfig) -> dict:
    """One pose sequence with what the Python pipeline makes of it."""
    result = analyze(seq, cfg)
    joints = {
        joint: {"x": seq.keypoints[:, i, 0].tolist(), "y": seq.keypoints[:, i, 1].tolist()}
        for joint, i in LANDMARKS.items()
    }
    world = None
    if seq.world is not None:
        world = {
            joint: {axis: seq.world[:, i, c].tolist() for c, axis in enumerate("xyz")}
            for joint, i in LANDMARKS.items()
        }
    shots = [
        {
            "contact_frame": s.contact_frame,
            "stroke": s.stroke,
            "side": s.side,
            "spin": s.spin,
            "confidence": s.confidence,
            "score": s.rating.score if s.rating else None,
            "swing_speed_ms": s.swing_speed_ms,
            "ball_speed_kmh": s.ball_speed_kmh,
            "model_inputs": s.model_inputs,
            "features": asdict(s.features),
        }
        for s in result.shots
    ]
    view = result.view
    return _clean(
        {
            "name": name,
            "fps": seq.fps,
            "width": seq.width,
            "height": seq.height,
            "n": seq.num_frames,
            "joints": joints,
            "world": world,
            "config": {
                "handedness": cfg.handedness,
                "camera_view": cfg.camera_view,
                "view_correction": cfg.view_correction,
                "classifier": cfg.classifier,
            },
            "expected": {
                "orientation": {
                    "racket_arm": result.orientation.racket_arm,
                    "forehand_sign": result.orientation.forehand_sign,
                },
                "view": None
                if view is None
                else {"yaw_deg": view.yaw_deg, "elev_deg": view.elev_deg},
                "view_corrected": result.view_corrected,
                "shots": shots,
            },
        }
    )


def run_parity(
    cases: list[dict],
    browser: str,
    workdir: Path,
    crops: list[dict] | None = None,
    scoring: list[dict] | None = None,
) -> dict:
    """Run phone/tests/parity.html on the cases; returns its report."""
    fixtures = workdir / "fixtures.json"
    data = {"cases": cases, "crops": crops or [], "scoring": scoring or []}
    fixtures.write_text(json.dumps(data), encoding="utf-8")

    class Handler(SimpleHTTPRequestHandler):
        def translate_path(self, path: str) -> str:
            if path.split("?")[0] == "/fixtures.json":
                return str(fixtures)
            return super().translate_path(path)

        def log_message(self, format: str, *args) -> None:
            pass

    server = ThreadingHTTPServer(
        ("127.0.0.1", 0), functools.partial(Handler, directory=str(PHONE_DIR))
    )
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        url = (
            f"http://127.0.0.1:{server.server_address[1]}/tests/parity.html?fixtures=/fixtures.json"
        )
        page = ""
        # Headless Edge now and then never exits at start-up: kill it and try again.
        for attempt in range(3):
            page = dump_dom(browser, url, workdir / f"browser-profile-{attempt}")
            if '<pre id="report">' in page and '<pre id="report">running' not in page:
                break
    finally:
        server.shutdown()
        server.server_close()
    match = re.search(r'<pre id="report">(.*?)</pre>', page, re.S)
    assert match, f"no report from the browser:\n{page[-2000:]}"
    return json.loads(html.unescape(match.group(1)))


def dump_dom(browser: str, url: str, profile: Path, timeout_s: float = 90) -> str:
    """The page's DOM once its scripts are done, or "" if the browser hangs."""
    proc = subprocess.Popen(
        [
            browser,
            "--headless=new",
            "--disable-gpu",
            "--no-first-run",
            f"--user-data-dir={profile}",
            "--virtual-time-budget=60000",
            "--dump-dom",
            url,
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    try:
        out, _ = proc.communicate(timeout=timeout_s)
        return out.decode("utf-8", "replace")
    except subprocess.TimeoutExpired:
        if os.name == "nt":  # also its renderer and GPU processes
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
        proc.kill()
        proc.communicate()
        return ""


def _synthetic_cases() -> list[dict]:
    cases = []
    for hand in ("right", "left"):
        for view in ("behind", "front"):
            for fps, noise in ((30, 1.5), (60, 3.0), (18, 4.0)):
                seq, _ = make_rally(
                    DEMO_RALLY, handedness=hand, camera_view=view, fps=fps, noise_px=noise, seed=fps
                )
                name = f"{hand}-{view}-{fps}fps-{noise}px"
                cases.append(fixture_case(name, seq, AnalysisConfig(handedness="auto")))
                cases.append(
                    fixture_case(
                        name + "-given-hand-rules",
                        seq,
                        AnalysisConfig(handedness=hand, classifier="rules"),
                    )
                )
    # Missing detections: whole frames and single joints.
    seq, _ = make_rally(DEMO_RALLY, seed=7)
    rng = np.random.default_rng(7)
    kp = seq.keypoints.copy()
    kp[rng.random(len(kp)) < 0.08] = np.nan
    kp[rng.random(len(kp)) < 0.05, LANDMARKS["right_wrist"]] = np.nan
    gaps = PoseSequence(kp, seq.fps, seq.width, seq.height)
    cases.append(fixture_case("missing-frames", gaps, AnalysisConfig(handedness="auto")))
    # With 3D landmarks, from a camera well off to the side: view correction.
    for yaw, mode, classifier in (
        (0, "auto", "learned"),
        (55, "auto", "learned"),
        (55, "off", "learned"),
        (-70, "on", "learned"),
        (55, "auto", "rules"),
    ):
        seq, _ = make_rally(DEMO_RALLY, seed=3)
        cases.append(
            fixture_case(
                f"3d-yaw{yaw}-{mode}-{classifier}",
                with_world(seq, yaw),
                AnalysisConfig(handedness="auto", view_correction=mode, classifier=classifier),
            )
        )
    # A slower swing shortly before an overhead one is a serve's preparation.
    specs = [
        SwingSpec("groundstroke", "forehand", "slice"),
        SwingSpec("overhead"),
        SwingSpec("groundstroke", "backhand", "slice"),
        SwingSpec("overhead"),
    ]
    seq, _ = make_rally(specs, interval_s=1.8, seed=9)
    for classifier in ("learned", "rules"):
        cases.append(
            fixture_case(
                f"serve-preparation-{classifier}",
                with_world(seq, 0),
                AnalysisConfig(handedness="auto", classifier=classifier),
            )
        )
    return cases


def with_world(seq: PoseSequence, yaw_deg: float) -> PoseSequence:
    """Made-up 3D landmarks: the image pose in metres with some depth, turned by yaw."""
    kp = seq.keypoints
    hips = (kp[:, LANDMARKS["left_hip"]] + kp[:, LANDMARKS["right_hip"]]) / 2
    t = np.arange(len(kp))[:, None]
    depth = 0.15 * np.sin(t / 7 + np.arange(kp.shape[1])[None, :])
    world = np.concatenate([(kp - hips[:, None, :]) / 180, depth[..., None]], axis=-1)
    world = turn(world, -yaw_deg)
    return PoseSequence(kp, seq.fps, seq.width, seq.height, world=world)


def _crop_cases() -> list[dict]:
    rng = np.random.default_rng(5)
    out = []
    for _ in range(40):
        w, h = int(rng.choice([640, 1280, 1920, 3840])), int(rng.choice([480, 720, 1080, 2160]))
        size = rng.uniform(20, 0.9 * min(w, h))
        centre = rng.uniform([0, 0], [w, h])
        points = centre + rng.uniform(-0.5, 0.5, (33, 2)) * size
        current = video._crop_around(points, w, h)
        moved = points + rng.uniform(-0.1, 0.1, 2) * size
        out.append(
            {
                "width": w,
                "height": h,
                "points": points.ravel().tolist(),
                "moved": moved.ravel().tolist(),
                "crop": video._crop_around(points, w, h),
                "crop_moved": video._crop_around(moved, w, h, current),
                "current": current,
                "tiles": video._search_tiles(w, h),
            }
        )
    return _clean(out)


def _scoring_cases() -> list[dict]:
    rng = np.random.default_rng(11)
    formats = [
        MatchFormat(),
        MatchFormat(sets_to_win=1, no_ad=True),
        MatchFormat(final_set="match_tiebreak"),
        MatchFormat(final_set="advantage", games_per_set=4, tiebreak_at=4),
    ]
    out = []
    for fmt in formats:
        for first in (0, 1):
            match = Match(fmt, first_server=first, names=("甲", "乙"))
            steps = []
            while match.winner is None and len(steps) < 600:
                if rng.random() < 0.05 and steps:
                    match.undo()
                    steps.append({"undo": True, "text": match.score_text()})
                else:
                    p = int(rng.random() < 0.45)
                    match.point_won_by(p)
                    steps.append({"point": p, "text": match.score_text()})
            out.append({"format": asdict(fmt), "first": first, "steps": steps})
    return out


@pytest.mark.skipif(find_browser() is None, reason="needs Edge or Chrome for headless JavaScript")
def test_phone_matches_python(tmp_path):
    cases = _synthetic_cases()
    report = run_parity(cases, find_browser(), tmp_path, _crop_cases(), _scoring_cases())
    assert "error" not in report, report.get("error")
    assert report["cases"] == len(cases)
    assert report["failures"] == []
    assert report["resampleFailures"] == []
    assert report["crops"] == 40 and report["cropFailures"] == []
    assert report["scoring"] == 8 and report["scoringFailures"] == []
    # The 3D cases really exercise the view correction.
    corrected = {c["name"]: c["expected"]["view_corrected"] for c in cases if c["world"]}
    assert corrected == {
        "3d-yaw0-auto-learned": False,
        "3d-yaw55-auto-learned": True,
        "3d-yaw55-off-learned": False,
        "3d-yaw-70-on-learned": True,
        "3d-yaw55-auto-rules": True,
        "serve-preparation-learned": False,
        "serve-preparation-rules": False,
    }
    # The swings before the overheads were dropped as their preparation.
    for c in cases:
        if c["name"].startswith("serve-preparation"):
            assert [s["stroke"] for s in c["expected"]["shots"]] == ["serve", "overhead"]
    # Both classifiers are compared, the learned one with the 3D wrist inputs too.
    shots = [s for c in cases for s in c["expected"]["shots"]]
    assert any(s["model_inputs"] is None for s in shots)
    racket_ms = [s["model_inputs"][-4] for s in shots if s["model_inputs"]]
    assert any(v is None for v in racket_ms) and any(v is not None for v in racket_ms)
