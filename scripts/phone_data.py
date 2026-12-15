"""Re-run the analysis on a phone app's "下載分析資料" file, to see why a video went wrong.

The file holds what the phone saw, without any picture: each player's 13
joints in each analysed frame (image pixels, and MediaPipe's 3D landmarks), the
yellow spots near them that might be the ball, the shots it found and the
user's corrections. The poses are put on an even time grid as the phone does
(analysis.js resample), then analysed by the Python pipeline. Files of version
1 have one player; those of version 2 a list of them ("players").

Usage:
  python scripts/phone_data.py FILE [--balls]   # --balls: what was seen near each swing
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from tennis_ai import ball
from tennis_ai.config import AnalysisConfig
from tennis_ai.pipeline import analyze
from tennis_ai.pose import LANDMARKS, NUM_LANDMARKS, PoseSequence, clean_pose

MAX_GAP_S = 0.25  # analysis.js resample: interpolate across gaps up to this long


def players(path: Path) -> int:
    """How many players the file has."""
    data = json.loads(path.read_text(encoding="utf-8"))
    return len(data["players"]) if "players" in data else 1


def load(path: Path, player: int = 1) -> tuple[PoseSequence, list[ball.BallFrame] | None, dict]:
    """A player's pose on the phone's time grid, their ball frames, and the
    file's contents (with that player's frames, balls and shots at the top, as
    in a file of version 1)."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("kind") != "tennis-phone-analysis":
        raise ValueError(f"{path} is not a phone analysis file")
    if "players" in data:
        mine = data["players"][player - 1]
        data = {
            **data,
            **{k: mine.get(k) for k in ("frames", "balls", "ball", "sound")},
            "shots": [s for s in data["shots"] if s.get("p", 1) == player],
        }
    fps, joints = data["fps"], data["joints"]
    index = [LANDMARKS[name] for name in joints]
    frames = [(t, pts, world) for t, pts, world in data["frames"] if pts is not None]
    n = int(math.floor(data["duration"] * fps + 1e-9)) + 1
    kp = np.full((n, NUM_LANDMARKS, 2), np.nan)
    has_world = any(w is not None for _, _, w in frames)
    world = np.full((n, NUM_LANDMARKS, 3), np.nan) if has_world else None

    def arr(values, dims):
        return np.array([np.nan if v is None else v for v in values], float).reshape(-1, dims)

    j = 0
    for i in range(n):
        t = i / fps
        while j + 1 < len(frames) and frames[j + 1][0] <= t:
            j += 1
        if not frames:
            break
        (ta, pa, wa), b = frames[j], frames[j + 1] if j + 1 < len(frames) else None
        if abs(ta - t) < 1e-6:
            u = 0.0
        elif b is not None and ta <= t <= b[0] and b[0] - ta <= MAX_GAP_S:
            u = (t - ta) / (b[0] - ta)
        else:
            continue
        p0 = arr(pa, 2)
        kp[i, index] = p0 if u == 0 else p0 + (arr(b[1], 2) - p0) * u
        if world is not None and wa is not None and (u == 0 or b[2] is not None):
            w0 = arr(wa, 3)
            world[i, index] = w0 if u == 0 else w0 + (arr(b[2], 3) - w0) * u
    seq = PoseSequence(kp, fps, data["width"], data["height"], world=world)
    balls = None
    if data.get("balls") is not None:
        balls = [
            ball.BallFrame(t, tuple(ball.Blob(x, y, size, aspect) for x, y, size, aspect in blobs))
            for t, blobs in data["balls"]
        ]
    return seq, balls, data


def config(data: dict) -> AnalysisConfig:
    c = data.get("config", {})
    keys = ("handedness", "view_correction", "use_sound", "use_ball")
    return AnalysisConfig().with_overrides(**{k: c[k] for k in keys if k in c})


def ball_report(seq: PoseSequence, balls: list[ball.BallFrame], t: float) -> str:
    """The moving blobs and ball paths around a swing at t seconds."""
    w = ball._window(balls, clean_pose(seq), t)
    moving = ball._moving(w)
    tracks = ball._tracks(moving, w.torso, w.t)
    seen = sum(1 for b in moving if b)
    gaps = sum(1 for a, b in zip(w.t, w.t[1:], strict=False) if b - a > ball.MAX_STEP_S)
    paths = [
        f"{w.t[tr[0][0]] - t:+.2f}..{w.t[tr[-1][0]] - t:+.2f}s ({len(tr)} frames)" for tr in tracks
    ]
    return (
        f"{len(w.t)} frames ({gaps} gaps), moving spots in {seen}; paths: {', '.join(paths) or '-'}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("file", type=Path)
    parser.add_argument("--balls", action="store_true", help="what was seen near each swing")
    args = parser.parse_args()
    for player in range(1, players(args.file) + 1):
        report(args.file, player, args.balls)


def report(path: Path, player: int, near_balls: bool) -> None:
    seq, balls, data = load(path, player)
    cfg = config(data)
    if "players" in data:
        print(f"player {player} of {len(data['players'])}:")
    result = analyze(seq, cfg, balls=balls)
    print(
        f"{data['name']}: {data['width']}x{data['height']}, {data['duration']:.1f} s, "
        f"{len(data['frames'])} analysed frames, {seq.fps} fps"
    )
    print(f"  ball {result.ball}; sound on the phone {data.get('sound')}")
    phone = {round(s["t"], 2): s for s in data["shots"]}
    for shot in result.shots:
        mine = phone.get(round(shot.time_s, 2))
        fixed = f" -> user: {mine['fixed']}" if mine and mine.get("fixed") else ""
        line = f"  {shot.time_s:6.2f}s {shot.label():8} ball={shot.ball_seen}{fixed}"
        if mine is None:
            line += "  (not on the phone)"
        print(line)
        if near_balls and balls is not None:
            print("          " + ball_report(seq, balls, shot.time_s))
    missing = sorted(set(phone) - {round(s.time_s, 2) for s in result.shots})
    if missing:
        print("  on the phone only:", missing)


if __name__ == "__main__":
    main()
