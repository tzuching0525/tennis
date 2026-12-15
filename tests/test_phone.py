"""The phone app (phone/) must analyse poses exactly like the Python package.

The JavaScript port runs in a headless Chromium browser (Edge or Chrome) on
the same pose sequences as tennis_ai.pipeline.analyze, and every shot is
compared; so are the crop helpers and the people tracker of video.py and
the match scoring.
Skipped when no such browser is installed.
"""

from __future__ import annotations

import functools
import json
import math
import os
import shutil
import subprocess
import threading
from dataclasses import asdict
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from browser_page import page_result

from tennis_ai import ball, sound, video
from tennis_ai.config import AnalysisConfig
from tennis_ai.pipeline import analyze, one_hit_at_a_time
from tennis_ai.pose import LANDMARKS, PoseSequence
from tennis_ai.scoring import Match, MatchFormat
from tennis_ai.synthetic import (
    DEMO_RALLY,
    SwingSpec,
    make_ball_frames,
    make_rally,
    make_soundtrack,
)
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


def fixture_case(
    name: str,
    seq: PoseSequence,
    cfg: AnalysisConfig,
    impacts: list[sound.Impact] | None = None,
    balls: list[ball.BallFrame] | None = None,
) -> dict:
    """One pose sequence (impact sounds, ball frames) with what the Python pipeline makes of it."""
    result = analyze(seq, cfg, impacts, balls)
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
            "ball_seen": s.ball_seen,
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
            "impacts": None if impacts is None else [asdict(i) for i in impacts],
            "balls": None
            if balls is None
            else [{"t": f.t, "blobs": [asdict(b) for b in f.blobs]} for f in balls],
            "config": {
                "handedness": cfg.handedness,
                "camera_view": cfg.camera_view,
                "view_correction": cfg.view_correction,
                "classifier": cfg.classifier,
                "use_sound": cfg.use_sound,
                "use_ball": cfg.use_ball,
                "ball_min_seen": cfg.ball_min_seen,
                "serve_routine_s": cfg.serve_routine_s,
                "serve_routine_ratio": cfg.serve_routine_ratio,
                "max_off_frame": cfg.max_off_frame,
                "serve_pause_ratio": cfg.serve_pause_ratio,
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
                "sound": result.sound,
                "ball": result.ball,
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
    sounds: list[dict] | None = None,
    files: list[dict] | None = None,
    boxes: list[dict] | None = None,
    blobs: list[dict] | None = None,
    people: dict | None = None,
) -> dict:
    """Run phone/tests/parity.html on the cases; returns its report.

    files: {"url": path under workdir, ...}: served as /files/<path>.
    """
    fixtures = workdir / "fixtures.json"
    data = {
        "cases": cases,
        "crops": crops or [],
        "scoring": scoring or [],
        "sounds": sounds or [],
        "files": files or [],
        "boxes": boxes or [],
        "blobs": blobs or [],
        "people": people or {"trackers": [], "on_court": [], "one_hit": []},
    }
    fixtures.write_text(json.dumps(data), encoding="utf-8")

    class Handler(SimpleHTTPRequestHandler):
        def translate_path(self, path: str) -> str:
            if path.split("?")[0] == "/fixtures.json":
                return str(fixtures)
            if path.startswith("/files/"):
                return str(workdir / path.split("?")[0][len("/files/") :])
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
        report = None
        # Headless Edge now and then never shows the page: try again.
        for attempt in range(3):
            report = page_result(browser, url, workdir / f"browser-profile-{attempt}", REPORT)
            if report is not None:
                break
    finally:
        server.shutdown()
        server.server_close()
    assert report is not None, "no report from the browser"
    return json.loads(report)


# The report once parity.html has written it.
REPORT = (
    "(() => { const r = document.getElementById('report'); "
    "return r && r.textContent !== 'running' ? r.textContent : null; })()"
)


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
    # Impact sounds: swings without one dropped; quiet bounces before serves.
    seq, _ = make_rally(DEMO_RALLY, seed=2)
    shots = analyze(seq, AnalysisConfig()).shots
    contacts = [s.time_s for s in shots]
    slowest = sorted(range(len(shots)), key=lambda k: shots[k].swing_speed_ms)[:2]
    heard = [sound.Impact(t + 0.12, -15.0 - k) for k, t in enumerate(contacts) if k not in slowest]
    on = AnalysisConfig(use_sound=True)
    cases.append(fixture_case("sound-confirms", seq, on, heard))
    cases.append(fixture_case("sound-partly", seq, on, heard[::3]))
    stray = [sound.Impact(c + 1.5, -15.0) for c in contacts]
    cases.append(fixture_case("sound-unrelated", seq, on, stray))
    cases.append(fixture_case("sound-off", seq, AnalysisConfig(), heard))
    # The ball seen leaving the racket: the same swings, by the ball instead.
    hit = [t for k, t in enumerate(contacts) if k not in slowest]
    still = [(80.0, 60.0), (1200.0, 650.0)]
    cases.append(
        fixture_case(
            "ball-confirms", seq, AnalysisConfig(), balls=make_ball_frames(seq, hit, still=still)
        )
    )
    cases.append(
        fixture_case("ball-partly", seq, AnalysisConfig(), balls=make_ball_frames(seq, hit[::4]))
    )
    gaps = [f for k, f in enumerate(make_ball_frames(seq, hit)) if k % 4 != 2]  # a busy phone
    cases.append(fixture_case("ball-gaps", seq, AnalysisConfig(), balls=gaps))
    cases.append(
        fixture_case(
            "ball-still", seq, AnalysisConfig(), balls=make_ball_frames(seq, [], still=still)
        )
    )
    cases.append(
        fixture_case(
            "ball-off", seq, AnalysisConfig(use_ball=False), balls=make_ball_frames(seq, hit)
        )
    )
    bounces = [SwingSpec("groundstroke", "forehand", "topspin"), SwingSpec("overhead")] * 3
    seq = with_world(make_rally(bounces, interval_s=3.0, seed=4)[0], 0)
    contacts = [s.time_s for s in analyze(seq, AnalysisConfig()).shots]
    practice = [sound.Impact(t + 0.05, -20.0 if k % 2 else -33.0) for k, t in enumerate(contacts)]
    cases.append(fixture_case("serve-practice-sound", seq, on, practice))
    served = make_ball_frames(seq, contacts[1::2])
    cases.append(fixture_case("serve-practice-ball", seq, AnalysisConfig(), balls=served))
    # The swings before the overheads as a serve's routine (here even though
    # they are as fast: the ratio is raised so the rule is exercised).
    cases.append(fixture_case("serve-routine", seq, AnalysisConfig(serve_routine_ratio=2.0)))
    # A slower swing between two overheads does or does not break the pause
    # before a serve.
    seq = with_world(make_rally([SwingSpec("serve"), *bounces[:2]], seed=5)[0], 0)
    cases.append(fixture_case("serve-pause", seq, AnalysisConfig(serve_pause_ratio=3.0)))
    cases.append(fixture_case("serve-no-pause", seq, AnalysisConfig(serve_pause_ratio=0.0)))
    # The player walks out of the picture: the swings with the hips well
    # outside it are dropped.
    seq, _ = make_rally(DEMO_RALLY, seed=2)
    walked = seq.keypoints.copy()
    walked[..., 0] += np.linspace(0.0, 1.0, seq.num_frames)[:, None] * seq.width
    walked = PoseSequence(walked, seq.fps, seq.width, seq.height)
    cases.append(fixture_case("off-frame", walked, AnalysisConfig()))
    seq, _ = make_rally(DEMO_RALLY, seed=2)
    turned = _turned_balls(seq, hit)
    cases.append(fixture_case("ball-turned", seq, AnalysisConfig(), balls=turned))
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


def _turned_balls(seq: PoseSequence, hits: list[float], fps: float = 30.0) -> list[ball.BallFrame]:
    """The ball coming to the racket and seen once more after each contact in
    hits, well off its path (a hard hit, blurred and then gone)."""
    out = []
    for k in range(int(seq.duration_s * fps)):
        t = k / fps
        blobs = []
        for c in hits:
            kc = math.floor(c * fps + 1e-9)  # the last ball frame before the hit
            f = min(round(c * seq.fps), seq.num_frames - 1)
            kp = seq.keypoints[f]
            torso = ball._hip_and_torso(kp)[2]
            wx, wy = kp[LANDMARKS["right_wrist"]]
            if kc - 9 <= k <= kc:  # coming in from the side at 15 torso lengths a second
                blobs.append(ball.Blob(wx + 15 * torso * (t - c), wy - torso, 0.12, 1.0))
            elif k == kc + 1:
                x = wx + 15 * torso * (kc / fps - c) + 0.5 * torso
                blobs.append(ball.Blob(x, wy - 3 * torso, 0.14, 1.6))
        out.append(ball.BallFrame(t, tuple(sorted(blobs, key=lambda b: (b.y, b.x)))))
    return out


def shots_of(cases: list[dict]) -> list[dict]:
    return [s for c in cases for s in c["expected"]["shots"]]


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


def _standing_pose() -> np.ndarray:
    """A standing person's 33 landmarks: hips at the origin, torso length 1."""
    seq, _ = make_rally([SwingSpec("groundstroke", "forehand", "topspin")], seed=1)
    kp = seq.keypoints[0]
    hips = (kp[LANDMARKS["left_hip"]] + kp[LANDMARKS["right_hip"]]) / 2
    return (kp - hips) / video._torso_size(kp)


class _Scene:
    """People moving about a 1280 x 720 frame, and a pretend pose model: it
    finds whoever is in the region asked about and big enough in it, now and
    then misses someone, and finds pieces of a big person in small tiles."""

    W, H = 1280, 720

    def __init__(self, seed: int) -> None:
        self.rng = np.random.default_rng(seed)
        self.pose = _standing_pose()
        # torso px, position at time 0, px/s, seconds on screen, seconds hidden
        self.people = [
            {"torso": 80.0, "at": (300, 520), "v": (60, 0), "on": (0, 9), "hidden": (1.5, 2.3)},
            {"torso": 36.0, "at": (700, 330), "v": (80, 5), "on": (0, 9), "hidden": None},
            {"torso": 20.0, "at": (500, 200), "v": (40, 0), "on": (0, 9), "hidden": None},
            {"torso": 40.0, "at": (1500, 385), "v": (-150, 0), "on": (1, 9), "hidden": None},
            # A shadow on the ground: the shape of a person, lying.
            {
                "torso": 30.0,
                "at": (700, 620),
                "v": (0, 0),
                "on": (0, 9),
                "hidden": None,
                "lying": True,
            },
        ]

    def where(self, q: dict, t: float) -> tuple[float, float]:
        return q["at"][0] + q["v"][0] * t, q["at"][1] + q["v"][1] * t

    def person(self, q: dict, t: float) -> video.Person:
        pose = self.pose[:, ::-1] * [-1, 1] if q.get("lying") else self.pose
        noise = self.rng.normal(0, 0.02, pose.shape)
        points = np.array(self.where(q, t)) + (pose + noise) * q["torso"]
        return points, np.full(33, 0.9), np.full((33, 3), np.nan)

    def detect(self, t: float, region: video.Box | None, most: int) -> list[video.Person]:
        x0, y0, w, h = (
            (0, 0, self.W, self.H) if region is None else (*region[:2], region[2], region[2])
        )
        out = []
        for q in self.people:
            hidden = q["hidden"] and q["hidden"][0] <= t <= q["hidden"][1]
            cx, cy = self.where(q, t)
            if hidden or not q["on"][0] <= t <= q["on"][1]:
                continue
            if not (x0 <= cx < x0 + w and y0 <= cy < y0 + h) or q["torso"] < 0.04 * max(w, h):
                continue
            if self.rng.random() < 0.05:
                continue
            out.append(self.person(q, t))
            big = q["torso"] > 0.4 * w
            if region is not None and big:  # a piece of them, as big as the tile
                piece = self.pose * 0.5 * w + [x0 + w / 2, y0 + h / 2]
                out.append((piece, np.full(33, 0.8), np.full((33, 3), np.nan)))
        out.sort(key=lambda p: -video._torso_size(p[0]))
        return out[:most]


def _person_json(person: video.Person) -> dict:
    return {"points": person[0].ravel().tolist(), "visibility": person[1].tolist()}


def _tracker_case(seed: int, frames: int = 120) -> dict:
    """The tracker's plan, what the pretend model found and the people of each
    frame, for the phone to replay."""
    scene = _Scene(seed)
    tracker = video.PeopleTracker(scene.W, scene.H)
    out = []
    for k in range(frames):
        t = k / 30
        follow, search = tracker.plan(t, everywhere=k == 0)
        followed = {slot: scene.detect(t, box, video.FOLLOW_POSES) for slot, box in follow}
        found = [(r, p) for r in search for p in scene.detect(t, r, video.MAX_PEOPLE)]
        here = tracker.update(t, followed, found)
        out.append(
            {
                "t": t,
                "follow": follow,
                "search": search,
                "followed": [
                    [slot, [_person_json(p) for p in ps]] for slot, ps in followed.items()
                ],
                "found": [[r, _person_json(p)] for r, p in found],
                "out": [[n, p[0].ravel().tolist()] for n, p in here],
            }
        )
    return {"width": scene.W, "height": scene.H, "frames": out, "confirmed": tracker.confirmed()}


def _people_cases() -> dict:
    trackers = [_tracker_case(seed) for seed in (1, 2)]
    rng = np.random.default_rng(23)
    on_court = []
    for _ in range(20):
        people = [
            (int(n), [float(x) for x in rng.uniform(10, 120, rng.integers(1, 200))])
            for n in rng.permutation(6)[: rng.integers(0, 6)] + 1
        ]
        dt = float(rng.choice([1 / 30, 1 / 15]))
        on_court.append(
            {
                "people": [{"number": n, "sizes": xs} for n, xs in people],
                "dt": dt,
                "expected": video._people_on_court(people, dt),
            }
        )
    one_hit = []
    cfg = AnalysisConfig()
    for _ in range(20):
        shots = [
            [
                SimpleNamespace(time_s=float(t), ball_seen=[True, False, None][rng.integers(0, 3)])
                for t in np.sort(rng.uniform(0, 6, rng.integers(0, 6)))
            ]
            for _ in range(rng.integers(1, 5))
        ]
        kept = one_hit_at_a_time(shots, cfg)
        one_hit.append(
            {
                "shots": [[{"t": s.time_s, "ball": s.ball_seen} for s in mine] for mine in shots],
                "expected": [
                    [mine.index(s) for s in k] for mine, k in zip(shots, kept, strict=True)
                ],
            }
        )
    return _clean({"trackers": trackers, "on_court": on_court, "one_hit": one_hit})


def test_the_tracker_follows_everyone_in_the_scene():
    """The pretend scene has what the phone's replay should cover: everyone
    found, the hidden one keeping their number, the shadow and the pieces of
    the big one never counted, someone walking in."""
    case = _tracker_case(1)
    numbers = {n for f in case["frames"] for n, _ in f["out"]}
    assert case["confirmed"] == sorted(numbers) and len(numbers) == 4
    scene = _Scene(1)

    def who(t: float, points: list[float]) -> int:
        hips = np.array(points).reshape(33, 2)[[23, 24]].mean(axis=0)  # where() is the hips
        return int(np.argmin([np.hypot(*(hips - scene.where(q, t))) for q in scene.people]))

    seen = {}
    for f in case["frames"]:
        for n, points in f["out"]:
            seen.setdefault(n, set()).add(who(f["t"], points))
    assert all(len(people) == 1 for people in seen.values()), seen
    assert sorted(q for people in seen.values() for q in people) == [0, 1, 2, 3]
    big = next(n for n, people in seen.items() if people == {0})
    before = [f["t"] for f in case["frames"] if any(n == big for n, _ in f["out"]) and f["t"] < 1.5]
    after = [f["t"] for f in case["frames"] if any(n == big for n, _ in f["out"]) and f["t"] > 2.3]
    assert before and after  # hidden for 0.8 s, then the same number again
    walked_in = next(n for n, people in seen.items() if people == {3})
    first = min(f["t"] for f in case["frames"] if any(n == walked_in for n, _ in f["out"]))
    assert first >= 1.0


def _box_json(box: ball.Box | None) -> dict | None:
    if box is None:
        return None
    w, h = box.size
    return {
        "x0": box.x0,
        "y0": box.y0,
        "width": box.width,
        "height": box.height,
        "scale": box.scale,
        "hipX": box.hip_x,
        "hipY": box.hip_y,
        "torso": box.torso,
        "w": w,
        "h": h,
    }


def _ball_box_cases() -> list[dict]:
    """Poses here and there in the frame, moved a little or a lot: the ball region."""
    rng = np.random.default_rng(17)
    seq, _ = make_rally([SwingSpec("groundstroke", "forehand", "topspin")], seed=1)
    base = seq.keypoints[0] - seq.keypoints[0][[23, 24]].mean(axis=0)
    base /= ball._hip_and_torso(seq.keypoints[0])[2]
    out = []
    for _ in range(40):
        w, h = int(rng.choice([640, 1280, 1920])), int(rng.choice([360, 720, 1080]))
        kp = base * rng.uniform(5, 150) + rng.uniform([0, 0], [w, h])
        current = ball.ball_box(kp, w, h)
        moved = kp * rng.uniform(0.75, 1.3) + rng.uniform(-1, 1, 2) * rng.uniform(0, 100)
        if rng.random() < 0.1:
            moved[rng.integers(0, 33)] = np.nan
        out.append(
            {
                "width": w,
                "height": h,
                "points": kp.ravel().tolist(),
                "moved": moved.ravel().tolist(),
                "box": _box_json(current),
                "box_moved": _box_json(ball.ball_box(moved, w, h, current)),
            }
        )
    return _clean(out)


def _blob_cases() -> list[dict]:
    """Scaled regions around a player with the ball blobs ball.py finds in them."""
    rng = np.random.default_rng(19)
    return _clean([_blob_case(torso_px, seed, rng) for torso_px, seed in ((24.0, 1), (70.0, 2))])


def _blob_case(torso_px: float, seed: int, rng: np.random.Generator) -> dict:
    """The region around a player, with a ball, a blurred ball, and yellow
    things that are not the ball (on the body, too big, too small, too long)."""
    import base64

    swing = SwingSpec("groundstroke", "forehand", "topspin")
    seq, _ = make_rally([swing], torso_px=torso_px, seed=seed)
    kp = seq.keypoints[0].copy()
    box = ball.ball_box(kp, seq.width, seq.height)
    w, h = box.size
    L = ball._hip_and_torso(kp)[2] * box.scale  # torso in region pixels

    def at(joint: str) -> tuple[float, float]:
        x, y = kp[LANDMARKS[joint]]
        return (x - box.x0) * box.scale - 0.5, (y - box.y0) * box.scale - 0.5

    lx, ly = at("left_hip")
    rx, ry = at("right_hip")
    hx, hy = (lx + rx) / 2, (ly + ry) / 2

    def scene() -> np.ndarray:
        img = np.empty((h, w, 3), np.int32)
        img[: h // 2] = (40, 60, 30)  # trees
        img[h // 2 :] = (60, 90, 150)  # court
        img[round(hy - 3.5 * L) : round(hy - 2.5 * L), : round(hx - 2 * L)] = (40, 60, 90)
        return np.clip(img + rng.integers(-12, 13, (h, w, 3)), 0, 255)

    def disc(img, x, y, r, colour=(215, 235, 90), mix=1.0, stretch=1.0):
        yy, xx = np.ogrid[:h, :w]
        inside = ((xx - x) / stretch) ** 2 + (yy - y) ** 2 <= r * r
        img[inside] = (mix * np.array(colour) + (1 - mix) * img[inside]).astype(np.int32)

    before, now, after = scene(), scene(), scene()
    disc(now, hx + 3 * L, hy - 3 * L, 0.07 * L)  # the ball
    disc(now, hx - 3 * L, hy - 3 * L, 0.09 * L, mix=0.5)  # blurred, over the fence
    disc(now, lx, ly, 0.07 * L)  # a logo on the shorts
    disc(now, hx - 3 * L, hy - 1 * L, 0.6 * L)  # too big
    disc(now, hx + 3 * L, hy - 1 * L, 0.025 * L)  # too small
    disc(now, hx - 3 * L, hy + 1.5 * L, 0.06 * L, stretch=7)  # a streak too long
    disc(now, hx + 3 * L, hy + 1.5 * L, 0.08 * L, stretch=3)  # a streak
    for img in (before, now, after):
        disc(img, hx + 3 * L, hy - 4.5 * L, 0.1 * L)  # a yellow sign, always there
    if seed == 2:
        kp[LANDMARKS["nose"]] = np.nan  # a missing joint
    before, now, after = (x.astype(np.uint8) for x in (before, now, after))

    def b64(img: np.ndarray) -> str:
        return base64.b64encode(img.tobytes()).decode()

    return {
        "points": kp.ravel().tolist(),
        "box": _box_json(box),
        "width": w,
        "height": h,
        "now": b64(now),
        "before": b64(before),
        "after": b64(after),
        "blobs": [asdict(b) for b in ball.find_blobs(now, box, kp)],
        "blobs_moved": [asdict(b) for b in ball.find_blobs(now, box, kp, before, after)],
    }


def _sound_cases() -> list[dict]:
    """Soundtracks with what sound.py hears in them."""
    out = []
    for seed, cracks, thumps in (
        (1, [(0.6, 0.5), (1.9, 0.2), (3.3, 0.6), (3.45, 0.4)], [(2.5, 0.6)]),
        (2, [], []),
        (3, [(0.05, 0.3), (4.9, 0.5)], []),
    ):
        x = make_soundtrack(5.0, cracks, thumps, sound.SAMPLE_RATE, seed)
        found = sound.impacts(x)
        times = [i.t for i in found]
        contacts = [t - 0.13 for t in times] + [4.0]
        delay = sound.sound_delay(contacts, times)
        at = [sound.at_contact(c, found, delay) for c in contacts]
        out.append(
            {
                "samples": x.tolist(),
                "impacts": [asdict(i) for i in found],
                "contacts": contacts,
                "delay": delay,
                "at": [None if i is None else asdict(i) for i in at],
            }
        )
    return out


def _sound_files(workdir: Path) -> list[dict]:
    """Video files with a soundtrack (MP4 and QuickTime, as an iPhone records),
    and one without: the phone must read the same impacts as ffmpeg."""
    if shutil.which("ffmpeg") is None:
        return []
    rate = 44100
    x16 = make_soundtrack(4.0, [(0.8, 0.5), (2.1, 0.4), (3.3, 0.6)], [(1.5, 0.5)], seed=5)
    x = np.interp(np.arange(4 * rate) / rate, np.arange(len(x16)) / sound.SAMPLE_RATE, x16)
    pcm = workdir / "sound.wav"
    import wave

    with wave.open(str(pcm), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(np.clip(x * 32767, -32768, 32767).astype("<i2").tobytes())
    black = ["-f", "lavfi", "-i", "color=black:s=64x64:r=30:d=4"]
    out = []
    for name, extra in (
        ("clip.mp4", ["-c:a", "aac", "-ac", "1"]),
        ("clip.mov", ["-c:a", "aac", "-ac", "2", "-ar", "48000"]),
        ("late.mov", ["-c:a", "aac", "-ac", "2"]),  # sound starts 0.3 s in (edit list)
        ("silent.mp4", ["-an"]),
    ):
        path = workdir / name
        audio_in = [] if name == "silent.mp4" else ["-i", str(pcm)]
        if name == "late.mov":
            audio_in = ["-itsoffset", "0.3", *audio_in]
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", *black, *audio_in, "-c:v", "libx264", "-pix_fmt",
             "yuv420p", *extra, "-shortest", str(path)],
            check=True,
        )  # fmt: skip
        samples = sound.load_sound(path)
        found = None if samples is None else sound.impacts(samples)
        out.append(
            {
                "url": f"/files/{name}",
                "impacts": None if found is None else [asdict(i) for i in found],
            }
        )
    return out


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
    sounds = _sound_cases()
    files = _sound_files(tmp_path)
    blobs = _blob_cases()
    people = _people_cases()
    report = run_parity(
        cases,
        find_browser(),
        tmp_path,
        _crop_cases(),
        _scoring_cases(),
        sounds,
        files,
        _ball_box_cases(),
        blobs,
        people,
    )
    assert "error" not in report, report.get("error")
    assert report["cases"] == len(cases)
    assert report["failures"] == []
    assert report["resampleFailures"] == []
    assert report["crops"] == 40 and report["cropFailures"] == []
    assert report["scoring"] == 8 and report["scoringFailures"] == []
    assert report["sounds"] == len(sounds) and report["soundFailures"] == []
    assert report["files"] == len(files) and report["fileFailures"] == []
    assert [len(f["impacts"] or []) for f in files] in ([], [3, 3, 3, 0])
    assert report["boxes"] == 40 and report["boxFailures"] == []
    assert report["blobs"] == len(blobs) and report["blobFailures"] == []
    assert report["trackers"] == 2 and report["trackerFailures"] == []
    assert report["onCourt"] == 20 and report["onCourtFailures"] == []
    assert report["oneHit"] == 20 and report["oneHitFailures"] == []
    # The checks are not trivial: people left out, swings dropped.
    assert any(len(c["expected"]) < len(c["people"]) for c in people["on_court"])
    dropped = [sum(map(len, c["shots"])) - sum(map(len, c["expected"])) for c in people["one_hit"]]
    assert any(dropped) and not all(dropped)
    # The regions hold the ball, and the blurred one is found only by how it changed.
    assert [len(b["blobs"]) for b in blobs] == [3, 3]
    assert [len(b["blobs_moved"]) for b in blobs] == [4, 4]
    # The ball cases drop the swings that sent no ball away; too few balls, or
    # only still ones, are ignored.
    seen = {c["name"]: c["expected"]["ball"] for c in cases if c["balls"] is not None}
    for name in ("ball-confirms", "ball-turned", "ball-gaps"):
        assert seen[name]["used"] and seen[name]["dropped"] == 2, name
    assert not seen["ball-partly"]["used"] and not seen["ball-still"]["used"]
    assert seen["ball-still"]["confirmed"] == 0 and seen["ball-off"] is None
    flags = [s["ball_seen"] for c in cases if c["balls"] for s in c["expected"]["shots"]]
    assert True in flags and False in flags and None in [s["ball_seen"] for s in shots_of(cases)]
    strokes = {c["name"]: [s["stroke"] for s in c["expected"]["shots"]] for c in cases}
    assert strokes["serve-routine"] == ["serve"] * 3
    assert strokes["serve-pause"] == ["serve", "groundstroke", "serve"]
    assert strokes["serve-no-pause"] == ["serve", "groundstroke", "overhead"]
    assert 0 < len(strokes["off-frame"]) < len(strokes["sound-off"])
    practice = next(c for c in cases if c["name"] == "serve-practice-ball")
    assert [s["stroke"] for s in practice["expected"]["shots"]] == ["serve"] * 3
    # The sound cases confirm some swings, ignore unrelated sounds, and drop
    # the quiet bounces before serves.
    checks = {c["name"]: c["expected"]["sound"] for c in cases if c["impacts"] is not None}
    assert checks["sound-confirms"]["used"] and checks["sound-confirms"]["dropped"] > 0
    assert not checks["sound-partly"]["used"] and not checks["sound-unrelated"]["used"]
    assert checks["sound-off"] is None
    practice = next(c for c in cases if c["name"] == "serve-practice-sound")
    assert [s["stroke"] for s in practice["expected"]["shots"]] == ["serve"] * 3
    # The 3D cases really exercise the view correction.
    corrected = {c["name"]: c["expected"]["view_corrected"] for c in cases if c["world"]}
    assert corrected == {
        "3d-yaw0-auto-learned": False,
        "3d-yaw55-auto-learned": True,
        "3d-yaw55-off-learned": False,
        "3d-yaw-70-on-learned": True,
        "3d-yaw55-auto-rules": True,
        "serve-practice-sound": False,
        "serve-practice-ball": False,
        "serve-routine": False,
        "serve-pause": False,
        "serve-no-pause": False,
        "serve-preparation-learned": False,
        "serve-preparation-rules": False,
    }
    # The swings before the overheads were dropped as their preparation; the
    # second overhead, 3.6 s after the first, is the next serve.
    for c in cases:
        if c["name"].startswith("serve-preparation"):
            assert [s["stroke"] for s in c["expected"]["shots"]] == ["serve", "serve"]
    # Both classifiers are compared, the learned one with the 3D wrist inputs too.
    shots = [s for c in cases for s in c["expected"]["shots"]]
    assert any(s["model_inputs"] is None for s in shots)
    racket_ms = [s["model_inputs"][-4] for s in shots if s["model_inputs"]]
    assert any(v is None for v in racket_ms) and any(v is not None for v in racket_ms)
