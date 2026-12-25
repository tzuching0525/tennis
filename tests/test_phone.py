"""The phone app (phone/) must analyse poses exactly like the Python package.

The JavaScript port runs in a headless Chromium browser (Edge or Chrome) on
the same pose sequences as tennis_ai.pipeline.analyze, and every shot is
compared; so are the shots of several people counted from the ball
(analyze_people), the ball candidates found in pictures (ball.py), the crop
helpers and the people tracker of video.py and the match scoring.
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
from dataclasses import asdict, replace
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from browser_page import page_result
from test_ball import in_two_pieces, serving, sideways_toss, standing, toss_in_pieces
from test_court import court_camera, court_picture, flight, not_a_court

from tennis_ai import ball, court, learned, sound, video
from tennis_ai.config import AnalysisConfig
from tennis_ai.pipeline import (
    Analysis,
    analyze,
    analyze_people,
    counted_hits,
    one_hit_at_a_time,
)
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


def test_the_shown_version_is_the_offline_copys():
    """app.js's APP_VERSION (shown in the settings) is the number of sw.js's
    VERSION: bump both, or the phone cannot tell the user which one it runs."""
    sw = (PHONE_DIR / "sw.js").read_text(encoding="utf-8")
    app = (PHONE_DIR / "app.js").read_text(encoding="utf-8")
    number = sw.split("const VERSION = 'tennis-phone-v", 1)[1].split("'", 1)[0]
    assert number.isdigit() and f"export const APP_VERSION = '{number}';" in app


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


def _pose_json(seq: PoseSequence) -> dict:
    """A pose sequence as parity.html reads it (joints by name, image pixels)."""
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
    return {
        "fps": seq.fps,
        "width": seq.width,
        "height": seq.height,
        "n": seq.num_frames,
        "joints": joints,
        "world": world,
    }


def _config_json(cfg: AnalysisConfig) -> dict:
    keys = (
        "handedness",
        "camera_view",
        "view_correction",
        "classifier",
        "use_sound",
        "use_ball",
        "ball_min_seen",
        "ball_swing_s",
        "serve_routine_s",
        "serve_routine_ratio",
        "max_off_frame",
        "serve_pause_ratio",
    )
    return {k: getattr(cfg, k) for k in keys}


def _expected(result: Analysis) -> dict:
    """What the Python pipeline made of a pose sequence."""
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
    return {
        "orientation": {
            "racket_arm": result.orientation.racket_arm,
            "forehand_sign": result.orientation.forehand_sign,
        },
        "view": None if view is None else {"yaw_deg": view.yaw_deg, "elev_deg": view.elev_deg},
        "view_corrected": result.view_corrected,
        "sound": result.sound,
        "ball": result.ball,
        "shots": shots,
    }


def fixture_case(
    name: str,
    seq: PoseSequence,
    cfg: AnalysisConfig,
    impacts: list[sound.Impact] | None = None,
    hits: list[float] | None = None,
    others: list[float] | None = None,
) -> dict:
    """One pose sequence (impact sounds, the times the ball was sent away, by
    them and by others) with what the Python pipeline makes of it."""
    result = analyze(seq, cfg, impacts, hits, others)
    return _clean(
        {
            "name": name,
            **_pose_json(seq),
            "impacts": None if impacts is None else [asdict(i) for i in impacts],
            "hits": hits,
            "others": others,
            "config": _config_json(cfg),
            "expected": _expected(result),
        }
    )


def _frames_json(frames: list[ball.BallFrame] | None) -> list[dict] | None:
    if frames is None:
        return None
    return [{"t": f.t, "blobs": [asdict(b) for b in f.blobs]} for f in frames]


def people_case(
    name: str,
    people: list[PoseSequence],
    cfg: AnalysisConfig,
    balls: list[ball.BallFrame] | None,
    ball_net: bool = False,
) -> dict:
    """Several people on court and the ball frames, with what analyze_people
    makes of them (the hits that count, ball.hits and counted_hits, and all
    of ball.hits; with ball_net, the frames are the ball net's: ball_path)."""
    people = [PoseSequence(p.keypoints, p.fps, p.width, p.height, world=p.world) for p in people]
    people[0].balls = balls
    people[0].ball_net = ball_net
    results = analyze_people(people, cfg)
    found = raw = None
    if balls is not None and cfg.use_ball and not ball_net:
        swings = [[s.time_s for s in analyze(p, cfg).shots] for p in people]
        raw = ball.hits(balls, people)
        found = counted_hits(raw, swings, cfg)[0]

    def listed(hits):
        if hits is None:
            return None
        return [
            {"t": h.t, "person": h.person, "reach": h.reach, "track": len(h.track), "size": h.size}
            for h in hits
        ]

    return _clean(
        {
            "name": name,
            "people": [_pose_json(p) for p in people],
            "balls": _frames_json(balls),
            "ball_net": ball_net,
            "config": _config_json(cfg),
            "expected": {
                "people": [_expected(r) for r in results],
                "hits": listed(found),
                "raw": listed(raw),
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
    pictures: list[dict] | None = None,
    ball_people: list[dict] | None = None,
    people: dict | None = None,
    videos: list[dict] | None = None,
    courts: list[dict] | None = None,
    bounces: list[dict] | None = None,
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
        "pictures": pictures or [],
        "ball_people": ball_people or [],
        "people": people or {"trackers": [], "on_court": [], "one_hit": []},
        "videos": videos or [],
        "courts": courts or [],
        "bounces": bounces or [],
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
    # Shots counted from the ball: one at each time it was sent away (here a
    # little before the swings' contacts), one without a swing near it too.
    hit = [t - 0.1 for k, t in enumerate(contacts) if k not in slowest]
    cases.append(fixture_case("ball-hits", seq, AnalysisConfig(), hits=hit))
    rules = AnalysisConfig(classifier="rules")
    cases.append(fixture_case("ball-hits-rules", seq, rules, hits=hit[::2]))
    between = [0.2, hit[0], (hit[1] + hit[2]) / 2]
    cases.append(fixture_case("ball-hit-without-swing", seq, AnalysisConfig(), hits=between))
    cases.append(fixture_case("ball-no-hits", seq, AnalysisConfig(), hits=[]))
    # An overhead soon after someone else sent the ball is no serve.
    seq, _ = make_rally([SwingSpec("serve"), SwingSpec("groundstroke", "forehand", "topspin")])
    hit = [s.time_s for s in analyze(seq, AnalysisConfig()).shots]
    for name, lob in (("ball-in-play", hit[0] - 1.0), ("ball-not-in-play", hit[0] - 3.0)):
        cases.append(fixture_case(name, seq, AnalysisConfig(), hits=hit, others=[lob]))
    bounces = [SwingSpec("groundstroke", "forehand", "topspin"), SwingSpec("overhead")] * 3
    seq = with_world(make_rally(bounces, interval_s=3.0, seed=4)[0], 0)
    contacts = [s.time_s for s in analyze(seq, AnalysisConfig()).shots]
    practice = [sound.Impact(t + 0.05, -20.0 if k % 2 else -33.0) for k, t in enumerate(contacts)]
    cases.append(fixture_case("serve-practice-sound", seq, on, practice))
    cases.append(fixture_case("serve-practice-ball", seq, AnalysisConfig(), hits=contacts[1::2]))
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
    joined = []
    for _ in range(30):
        people = []
        for n in rng.permutation(6)[: rng.integers(0, 7)] + 1:
            t0, frames = float(rng.uniform(0, 6)), int(rng.integers(0, 40))
            x, y, size = rng.uniform(100, 1100), rng.uniform(100, 600), rng.uniform(10, 60)
            vx = rng.uniform(-100, 100)
            seen = [
                (t0 + k / 30, float(x + vx * k / 30), float(y), float(size * rng.uniform(0.8, 1.2)))
                for k in range(frames)
            ]
            people.append((int(n), seen))
        joined.append(
            {
                "people": [{"number": n, "seen": [list(s) for s in seen]} for n, seen in people],
                "expected": sorted([a, b] for a, b in video._joined(people).items()),
            }
        )
    return _clean(
        {"trackers": trackers, "on_court": on_court, "one_hit": one_hit, "joined": joined}
    )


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


def _ball_people_cases() -> list[dict]:
    """People on court and the ball sent away by them: the shots counted from
    the ball, or from the motion when it is seen too little."""
    near, _ = make_rally(DEMO_RALLY, seed=2)
    far = PoseSequence(near.keypoints * 0.5 + (-50.0, 20.0), near.fps, near.width, near.height)
    a = [s.time_s for s in analyze(near, AnalysisConfig()).shots]
    b = [s.time_s for s in analyze(far, AnalysisConfig()).shots]
    frames = make_ball_frames(near, a[::2], still=[(80.0, 60.0), (1200.0, 650.0)])
    other = make_ball_frames(far, b[1::2], leave_torso_per_s=20.0)
    both = [ball.BallFrame(f.t, f.blobs + g.blobs) for f, g in zip(frames, other, strict=False)]
    few = make_ball_frames(near, a[:1])
    specs = [SwingSpec("groundstroke", "forehand", "topspin"), SwingSpec("overhead")] * 3
    server, _ = make_rally(specs, interval_s=3.0, seed=4)
    serves = [s.time_s for s in analyze(server, AnalysisConfig()).shots][1::2]
    practice = make_ball_frames(
        server, serves, tossed=[t - 0.8 for t in serves], bounced=[t - 2.5 for t in serves]
    )
    gaps = [f for k, f in enumerate(both) if k % 4 != 2]  # a busy phone
    # The second swing's ball seen only leaving slowly (hit away from the camera).
    away = make_ball_frames(near, a[2:], away=a[1:2])
    # Balls of another court passing the near player between the swings: far
    # away (a few pixels), or most of the hits.
    between = [(x + y) / 2 for x, y in zip(a, a[1:], strict=False)]
    passing = make_ball_frames(near, between)
    # The other player much smaller: on the far side (where they are is not used).
    small = PoseSequence(near.keypoints * 0.4 + (-50.0, 20.0), near.fps, near.width, near.height)
    c = [s.time_s for s in analyze(small, AnalysisConfig()).shots]
    sent = make_ball_frames(small, c[1::2], leave_torso_per_s=20.0)
    rally = [ball.BallFrame(f.t, f.blobs + g.blobs) for f, g in zip(frames, sent, strict=False)]
    # For the ball net: the near player's ball leaving as fast as the far one's
    # (a real ball gets away from the follow-through at once).
    quick = make_ball_frames(
        near, a[::2], still=[(80.0, 60.0), (1200.0, 650.0)], leave_torso_per_s=20.0
    )
    quick_both = [
        ball.BallFrame(f.t, f.blobs + g.blobs) for f, g in zip(quick, other, strict=False)
    ]
    quick_gaps = [f for k, f in enumerate(quick_both) if k % 4 != 2]
    quick_rally = [
        ball.BallFrame(f.t, f.blobs + g.blobs) for f, g in zip(quick, sent, strict=False)
    ]
    # The ball followed for the first hits only: then the players walk about.
    then_none = [f if f.t < 11.0 else ball.BallFrame(f.t, ()) for f in quick_both]

    def plus(frames, area):
        return [
            ball.BallFrame(f.t, f.blobs + tuple(replace(q, area=area) for q in g.blobs))
            for f, g in zip(frames, passing, strict=False)
        ]

    cfg = AnalysisConfig()
    return [
        people_case("two-people-passing", [near, far], cfg, plus(both, 1.0)),
        people_case("two-people-mostly-passing", [near, far], cfg, plus(few, 40.0)),
        people_case("two-people", [near, far], cfg, both),
        people_case("two-people-far", [near, small], cfg, rally),
        people_case("two-people-gaps", [near, far], cfg, gaps),
        people_case("two-people-few", [near, far], cfg, few),
        people_case("two-people-off", [near, far], AnalysisConfig(use_ball=False), both),
        people_case("two-people-no-balls", [near, far], cfg, None),
        people_case("serve-practice", [server], cfg, practice),
        people_case("hit-away", [near], cfg, away),
        # A toss seen slanted (the camera turning) and a ball seen in two pieces.
        people_case("toss-sideways", [standing()], cfg, sideways_toss(standing())),
        people_case("in-two-pieces", [standing()], cfg, in_two_pieces(standing())),
        # A toss lost from sight on the way: before a serve (above the head) or not.
        people_case("toss-in-pieces", [serving(True)], cfg, toss_in_pieces(serving(True))),
        people_case(
            "toss-in-pieces-low", [serving(False)], cfg, toss_in_pieces(serving(False), 8.0)
        ),
        # The ball net's frames (the phone app's): the swings checked against the ball's path.
        people_case("net-two-people", [near, far], cfg, quick_both, ball_net=True),
        people_case("net-two-people-far", [near, small], cfg, quick_rally, ball_net=True),
        people_case("net-gaps", [near, far], cfg, quick_gaps, ball_net=True),
        people_case("net-few", [near, far], cfg, few, ball_net=True),
        people_case("net-passing", [near, far], cfg, plus(quick_both, 1.0), ball_net=True),
        people_case("net-one-side", [near], cfg, quick, ball_net=True),
        people_case("net-hit-away", [near], cfg, away, ball_net=True),
        people_case("net-rally-then-none", [near, far], cfg, then_none, ball_net=True),
    ]


def _disc(img: np.ndarray, x: float, y: float, r: float, colour, mix: float = 1.0) -> None:
    """A disc, its edge smoothed (4 x 4 samples a pixel)."""
    h, w = img.shape[:2]
    x0, x1 = max(0, math.floor(x - r - 1)), min(w, math.ceil(x + r + 2))
    y0, y1 = max(0, math.floor(y - r - 1)), min(h, math.ceil(y + r + 2))
    if x0 >= x1 or y0 >= y1:
        return
    sub = (np.arange(4) + 0.5) / 4
    ys = np.arange(y0, y1)[:, None, None, None] + sub[None, None, :, None]
    xs = np.arange(x0, x1)[None, :, None, None] + sub[None, None, None, :]
    cover = (((xs - x - 0.5) ** 2 + (ys - y - 0.5) ** 2) <= r * r).mean(axis=(2, 3))
    a = (mix * cover)[..., None]
    img[y0:y1, x0:x1] = (1 - a) * img[y0:y1, x0:x1] + a * np.array(colour, float)


def _pictures(seed: int, w: int, h: int, moving: bool) -> list[np.ndarray]:
    """Frames of a court (trees and a fence above it, lines on it) filmed by a
    camera that sways or not: a yellow ball flying, a far white one, a player
    (too big to be the ball) and specks of noise that come and go."""
    rng = np.random.default_rng(seed)
    pad = 12
    scene = np.empty((h + 2 * pad, w + 2 * pad, 3))
    top = round(0.35 * (h + 2 * pad))
    scene[:top] = (45, 70, 40)
    scene[top:] = (70, 120, 150)
    scene[round(0.65 * h) : round(0.65 * h) + 2, :] = 235
    scene[top:, w // 3 : w // 3 + 2] = 235
    scene += rng.normal(0, 6, scene.shape)
    frames = []
    for k in range(12):
        dx, dy = (round(3 * math.sin(k / 2)), round(2 * math.cos(k / 3))) if moving else (0, 0)
        img = scene[pad + dy : pad + dy + h, pad + dx : pad + dx + w].copy()
        _disc(img, 0.2 * w + 7 * k, 0.6 * h - 4 * k + 0.4 * k * k, 3.0, (210, 232, 85))
        _disc(img, 0.7 * w - 2 * k, 0.2 * h + k, 1.7, (245, 250, 245))
        px = 0.55 * w + 3 * k
        img[round(0.45 * h) : round(0.75 * h), round(px) : round(px) + 14] = (230, 225, 220)
        for _ in range(6):
            _disc(img, rng.uniform(0, w), rng.uniform(0, h), 1.2, (255, 255, 200), mix=0.8)
        img += rng.normal(0, 2, img.shape)
        frames.append(np.clip(np.rint(img), 0, 255).astype(np.uint8))
    return frames


def _picture_cases() -> list[dict]:
    """Ball candidates of drawn pictures (ball.candidates), and the ball
    frames a BallFinder makes of them."""
    import base64

    out = []
    for seed, (w, h), moving in ((1, (320, 240), True), (2, (180, 320), False)):
        frames = _pictures(seed, w, h, moving)
        finder = ball.BallFinder(w, h)
        for k, img in enumerate(frames):
            finder.add(k / 30, img)
        found = finder.finish()
        court = finder.court
        out.append(
            {
                "width": w,
                "height": h,
                "frames": [base64.b64encode(f.tobytes()).decode() for f in frames],
                "court": court.tolist(),
                "candidates": [
                    list(c) for c in ball.candidates(frames[6], frames[3], frames[9], court)
                ],
                "found": _frames_json(found),
            }
        )
    return _clean(out)


def _court_cases() -> list[dict]:
    """Courts found in drawn pictures (court.find_court), and a room with none."""
    import base64

    pictures = [
        court_picture(1, 480, 270),
        court_picture(4, 270, 480, back=4.0, height=4.0, aim=0.0, focal=0.8),
        court_picture(5, 640, 360, side=2.0, focal=1.3, height=8.0),
        not_a_court(2, 480, 270),
    ]
    out = []
    for img in pictures:
        h, w = img.shape[:2]
        found = court.find_court(img)
        out.append(
            {
                "width": w,
                "height": h,
                "picture": base64.b64encode(img.tobytes()).decode(),
                "expected": found,
            }
        )
    return _clean(out)


def _bounce_cases() -> list[dict]:
    """Bounces in drawn ball paths (ball.bounces): seen whole, in two pieces,
    near a hit, too far out, and two shots one after the other."""
    p, hom = court_camera(1280, 720)
    path = flight(p, (1.0, -11.0, 1.0), (2.0, 8.0), 0.9)
    back = flight(p, (-2.0, 12.5, 1.2), (-1.0, -5.0), 1.0, start=1.6)
    far = flight(p, (1.0, -11.0, 1.0), (2.0, court.HALF_LENGTH + 3), 0.9)
    out = []
    for tracks, hits in (
        ([path], []),
        ([path[:26], path[29:]], []),
        ([path], [0.95]),
        ([far], []),
        ([path, back], [0.0, 1.6]),
        ([path[:25]], []),
    ):
        found = ball.bounces(tracks, hom, hits)
        out.append(
            {
                "tracks": tracks,
                "H": hom,
                "hits": hits,
                "expected": [[b.t, b.x, b.y, *b.court, b.turn] for b in found],
            }
        )
    return _clean(out)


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


def _video_files(workdir: Path) -> list[dict]:
    """Video files whose frames are known (a white square moving one way),
    as a phone records them: H.264 with B-frames in MP4 and QuickTime, turned
    (a phone held upright), and HEVC (decoded where the browser can)."""
    if shutil.which("ffmpeg") is None:
        return []
    w, h, fps, n = 160, 96, 30, 24
    frames = np.zeros((n, h, w, 3), np.uint8)
    spots = []
    for i in range(n):
        x, y = 10 + 5 * i, 30 + i
        frames[i, y : y + 8, x : x + 8] = 255
        spots.append((x + 4.0, y + 4.0))
    raw = workdir / "frames.rgb"
    raw.write_bytes(frames.tobytes())
    source = [
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{w}x{h}",
        "-r",
        str(fps),
        "-i",
        str(raw),
    ]
    h264 = ["-c:v", "libx264", "-crf", "8", "-bf", "2", "-g", "10", "-pix_fmt", "yuv420p"]
    hevc = ["-c:v", "libx265", "-crf", "8", "-tag:v", "hvc1", "-pix_fmt", "yuv420p",
            "-x265-params", "log-level=error"]  # fmt: skip
    # Fragmented MP4 (as MediaRecorder writes it, from a real-time encoder: no
    # B-frames): data offsets from each moof, or given in full.
    live = ["-c:v", "libx264", "-crf", "8", "-bf", "0", "-g", "10", "-pix_fmt", "yuv420p"]
    frag = ["-movflags", "frag_keyframe+empty_moov+default_base_moof"]
    frag_offsets = ["-movflags", "frag_keyframe+empty_moov"]
    # (name, encoder, counter-clockwise turn, how the file is written)
    made = [("plain.mp4", h264, 0, []), ("plain.mov", h264, 0, []), ("upright.mov", h264, 90, []),
            ("upside.mp4", h264, 180, []), ("left.mp4", h264, 270, []), ("hevc.mov", hevc, 90, []),
            ("frag.mp4", live, 0, frag), ("frag-offsets.mp4", live, 90, frag_offsets)]  # fmt: skip
    out = []
    for name, codec, ccw, mux in made:
        flat = workdir / f"flat-{name}"
        subprocess.run(["ffmpeg", "-v", "error", "-y", *source, *codec, str(flat)], check=True)
        path = workdir / name
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-display_rotation:v:0", str(ccw), "-i", str(flat),
             "-c", "copy", *mux, str(path)],
            check=True,
        )  # fmt: skip
        cw = (360 - ccw) % 360

        def upright(x, y, cw=cw):
            return {0: (x, y), 90: (h - y, x), 180: (w - x, h - y), 270: (y, w - x)}[cw]

        width, height = (h, w) if cw in (90, 270) else (w, h)
        out.append(
            {
                "url": f"/files/{name}",
                "fps": fps,
                "width": width,
                "height": height,
                "decodable": "hevc" not in name,
                "frames": [{"t": i / fps, "spot": upright(*spots[i])} for i in range(n)],
            }
        )
    return out


@pytest.mark.skipif(find_browser() is None, reason="needs Edge or Chrome for headless JavaScript")
@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg to make the videos")
def test_phone_decodes_video_files(tmp_path):
    videos = _video_files(tmp_path)
    report = run_parity([], find_browser(), tmp_path, videos=videos)
    assert "error" not in report, report.get("error")
    assert report["videoFailures"] == [], report["videoFailures"]
    assert len(report["videos"]) == len(videos)
    assert all(r["decoded"] for r in report["videos"] if "hevc" not in r["url"])
    assert {r["turn"] for r in report["videos"] if r["decoded"]} >= {0, 90, 180, 270}
    # Around 0.4 s: one group of frames from a key frame (every 10th) to the next.
    assert all(r["spanFrames"] <= 10 for r in report["videos"] if r["decoded"])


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
    pictures = _picture_cases()
    ball_people = _ball_people_cases()
    people = _people_cases()
    courts = _court_cases()
    bounces = _bounce_cases()
    report = run_parity(
        cases,
        find_browser(),
        tmp_path,
        _crop_cases(),
        _scoring_cases(),
        sounds,
        files,
        pictures,
        ball_people,
        people,
        courts=courts,
        bounces=bounces,
    )
    assert "error" not in report, report.get("error")
    assert report["cases"] == len(cases)
    assert report["courts"] == len(courts) and report["courtFailures"] == []
    assert [c["expected"]["found"] for c in courts] == [True, True, True, False]
    assert report["bounces"] == len(bounces) and report["bounceFailures"] == []
    assert [len(c["expected"]) for c in bounces] == [1, 1, 0, 0, 2, 0]
    assert report["failures"] == []
    assert report["resampleFailures"] == []
    assert report["crops"] == 40 and report["cropFailures"] == []
    assert report["scoring"] == 8 and report["scoringFailures"] == []
    assert report["sounds"] == len(sounds) and report["soundFailures"] == []
    assert report["files"] == len(files) and report["fileFailures"] == []
    assert [len(f["impacts"] or []) for f in files] in ([], [3, 3, 3, 0])
    assert report["pictures"] == len(pictures) and report["pictureFailures"] == []
    assert report["ballPeople"] == len(ball_people) and report["ballPeopleFailures"] == []
    # Where the players are and when the other hit reach the stroke type, but
    # not where the one on the far side is.
    everyone = [p for c in ball_people for p in c["expected"]["people"]]
    inputs = [[s["model_inputs"] for s in p["shots"]] for p in everyone]
    known = [[[v is not None for v in x[-3:]] for x in p] for p in inputs]
    assert any(k[2] for p in known for k in p)
    assert any(p and all(k[:2] == [True, True] for k in p) for p in known)
    assert any(p and all(k[:2] == [False, False] for k in p) for p in known)
    assert report["trackers"] == 2 and report["trackerFailures"] == []
    assert report["onCourt"] == 20 and report["onCourtFailures"] == []
    assert report["oneHit"] == 20 and report["oneHitFailures"] == []
    assert report["joined"] == 30 and report["joinedFailures"] == []
    # The checks are not trivial: people left out, swings dropped.
    assert any(len(c["expected"]) < len(c["people"]) for c in people["on_court"])
    dropped = [sum(map(len, c["shots"])) - sum(map(len, c["expected"])) for c in people["one_hit"]]
    assert any(dropped) and not all(dropped)
    joins = [len(c["expected"]) for c in people["joined"]]
    assert any(joins) and not all(joins)
    # The pictures: the yellow ball and the far white one found in every frame
    # that has frames to compare with, the yellow one a likely ball.
    for pic in pictures:
        w, h = pic["width"], pic["height"]
        seen = [(k, f["blobs"]) for k, f in enumerate(pic["found"]) if f["blobs"]]
        assert [k for k, _ in seen] == list(range(3, 9))
        for k, blobs in seen:
            yellow = (0.2 * w + 7 * k, 0.6 * h - 4 * k + 0.4 * k * k)
            white = (0.7 * w - 2 * k, 0.2 * h + k)
            assert any(math.dist((b["x"], b["y"]), yellow) < 3 and b["score"] > 3 for b in blobs)
            assert any(math.dist((b["x"], b["y"]), white) < 1 for b in blobs)
    # The people: their shots counted from the ball, by the motion when it was
    # seen too little or not looked for.
    checks = {c["name"]: c["expected"]["people"][0]["ball"] for c in ball_people}
    assert checks["two-people"]["used"] and checks["two-people-gaps"]["used"]
    assert not checks["two-people-few"]["used"] and checks["two-people-few"]["hits"] == 1
    assert checks["two-people-off"] is None and checks["two-people-no-balls"] is None
    assert checks["two-people-passing"]["used"]
    assert checks["two-people-passing"]["hits"] == checks["two-people"]["hits"]
    assert checks["two-people-passing"]["with_swing"] < checks["two-people"]["with_swing"]
    mostly = checks["two-people-mostly-passing"]
    assert not mostly["used"] and mostly["with_swing"] < 0.15 and mostly["hits"] > 3
    two = next(c for c in ball_people if c["name"] == "two-people")
    assert {h["person"] for h in two["expected"]["hits"]} == {0, 1}
    away = next(c for c in ball_people if c["name"] == "hit-away")
    assert (
        len(away["expected"]["people"][0]["shots"])
        == away["expected"]["people"][0]["ball"]["hits"] + 1
    )
    assert any(
        c["expected"]["people"][0]["ball"].get("back")
        for c in ball_people
        if c["expected"]["people"][0]["ball"]
    )
    # With the ball net's frames: the swings confirmed where the ball left the
    # hand; the other side's hits added between two of one side's, only where
    # the ball was followed in between (hardly at all when it was seen once).
    net = {c["name"]: c["expected"]["people"][0]["ball"] for c in ball_people if c["ball_net"]}
    assert len(net) == 8 and all(b["used"] and b["finder"] == "net" for b in net.values())
    assert net["net-two-people"]["kept"] == 12 and net["net-two-people"]["hits"] == 12
    assert net["net-two-people-far"]["back"] == []
    # Swings with the ball nowhere seen: counted near the rally's hits only.
    assert net["net-rally-then-none"]["kept"] == 5
    # (one of the ten gaps has too little of the ball in it: the hit timed early)
    assert 9 <= len(net["net-one-side"]["back"]) <= 10 and len(net["net-few"]["back"]) <= 1
    serves = next(c for c in ball_people if c["name"] == "serve-practice")
    assert [s["stroke"] for s in serves["expected"]["people"][0]["shots"]] == ["serve"] * 3
    flags = [s["ball_seen"] for c in cases for s in c["expected"]["shots"]]
    assert True in flags and None in flags
    without = next(c for c in cases if c["name"] == "ball-hit-without-swing")
    assert len(without["expected"]["shots"]) == 3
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
    k = learned.INPUTS.index("racket_wrist_ms")
    racket_ms = [s["model_inputs"][k] for s in shots if s["model_inputs"]]
    assert any(v is None for v in racket_ms) and any(v is not None for v in racket_ms)
