"""Evaluate the stroke classifier on a sample of the THETIS dataset.

THETIS (Gourgari et al., CVPRW 2013): 55 players x 12 tennis strokes x 3
repetitions, filmed indoors from the front with a Kinect (640x480, ~18 fps,
mirrored), swings without a ball. https://github.com/THETIS-dataset/dataset
No license is stated, so the videos are only downloaded for local evaluation
and are never committed to this repository.

Usage:
  python scripts/thetis.py download --data DIR --subjects 1-55 --seqs 1
  python scripts/thetis.py pose --data DIR            # MediaPipe -> DIR/pose (cached)
  python scripts/thetis.py evaluate --data DIR [--subjects 1-27]
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

REPO = "THETIS-dataset/dataset"
API = f"https://api.github.com/repos/{REPO}/contents/VIDEO_RGB"
RAW = f"https://raw.githubusercontent.com/{REPO}/main/VIDEO_RGB"

# THETIS folder -> what our classifier should say: (stroke, side, spin).
# "drive" = flat or topspin. THETIS keeps slices in their own classes, so the
# other groundstrokes are drives; but it does not say flat vs topspin reliably
# (its "flat" forehands are mostly swung low-to-high), so both count as right.
TRUTH: dict[str, tuple[str, str | None, str | None]] = {
    "forehand_flat": ("groundstroke", "forehand", "drive"),
    "forehand_openstands": ("groundstroke", "forehand", "drive"),
    "forehand_slice": ("groundstroke", "forehand", "slice"),
    "backhand": ("groundstroke", "backhand", "drive"),
    "backhand2hands": ("groundstroke", "backhand", "drive"),
    "backhand_slice": ("groundstroke", "backhand", "slice"),
    "forehand_volley": ("volley", "forehand", None),
    "backhand_volley": ("volley", "backhand", None),
    "flat_service": ("serve", None, None),
    "kick_service": ("serve", None, None),
    "slice_service": ("serve", None, None),
    "smash": ("overhead", None, None),
}


def parse_range(text: str) -> list[int]:
    """'1-5,9,20-24:2' -> [1, 2, 3, 4, 5, 9, 20, 22, 24]  (a-b:step)."""
    out: list[int] = []
    for part in text.split(","):
        span, _, step = part.partition(":")
        if "-" in span:
            a, b = span.split("-")
            out += range(int(a), int(b) + 1, int(step or 1))
        elif span:
            out.append(int(span))
    return out


def subject_of(name: str) -> int:
    return int(name.split("_")[0][1:])


def seq_of(name: str) -> int:
    return int(Path(name).stem.split("_")[-1][1:])


def cmd_download(args: argparse.Namespace) -> None:
    from concurrent.futures import ThreadPoolExecutor

    subjects, seqs = set(parse_range(args.subjects)), set(parse_range(args.seqs))
    video_dir = Path(args.data) / "video"
    jobs: list[tuple[str, Path]] = []
    for folder in TRUTH:
        with urllib.request.urlopen(f"{API}/{folder}") as resp:
            listing = json.load(resp)
        names = sorted(
            f["name"]
            for f in listing
            if f["name"].endswith(".avi")
            and subject_of(f["name"]) in subjects
            and seq_of(f["name"]) in seqs
        )
        (video_dir / folder).mkdir(parents=True, exist_ok=True)
        jobs += [(f"{RAW}/{folder}/{n}", video_dir / folder / n) for n in names]

    def fetch(job: tuple[str, Path]) -> None:
        url, target = job
        if target.exists():
            return
        tmp = target.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(target)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, _ in enumerate(pool.map(fetch, jobs), 1):
            print(f"\rdownload {i}/{len(jobs)}", end="", flush=True)
    print(f"\n{len(jobs)} clips in {video_dir}")


def cmd_pose(args: argparse.Namespace) -> None:
    from tennis_ai.video import extract_pose

    data = Path(args.data)
    subjects = set(parse_range(args.subjects)) if args.subjects else None
    videos = sorted(
        (
            v
            for v in (data / "video").glob("*/*.avi")
            if subjects is None or subject_of(v.name) in subjects
        ),
        key=lambda v: (subject_of(v.name), v.parent.name),  # all classes early on
    )
    for i, video in enumerate(videos, 1):
        out = data / "pose" / video.parent.name / (video.stem + ".npz")
        if out.exists():
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        try:
            extract_pose(video, model=args.model, progress=False).save(out)
        except Exception as exc:  # keep going; report the clip
            print(f"\nfailed: {video.name}: {exc}", file=sys.stderr)
        print(f"\rpose {i}/{len(videos)}", end="", flush=True)
    print()


def judge(truth: tuple, shot) -> dict[str, bool | None]:
    """Per-attribute correctness; None where THETIS has no answer."""
    t_stroke, t_side, t_spin = truth
    overhead = {"serve", "overhead"}
    if t_stroke in overhead:
        # One isolated swing per clip: serve and smash both look like an overhead
        # with nothing before it, so we only check that it is overhead-type.
        return {"stroke": shot.stroke in overhead, "side": None, "spin": None}
    result: dict[str, bool | None] = {"stroke": shot.stroke == t_stroke}
    result["side"] = None if t_side is None or shot.side is None else shot.side == t_side
    if t_spin is None or shot.stroke != "groundstroke":
        result["spin"] = None
    elif t_spin == "drive":
        result["spin"] = shot.spin in ("flat", "topspin")
    else:
        result["spin"] = shot.spin == t_spin
    return result


# One-handed strokes where the racket arm clearly moves fastest.
_HANDEDNESS_CLUES = {
    "forehand_flat",
    "forehand_openstands",
    "forehand_slice",
    "flat_service",
    "kick_service",
    "slice_service",
}


def racket_arm_per_player(paths: list[Path]) -> dict[int, str]:
    """Each player's racket arm (as the pose model labels it), voted over their
    forehands and serves: like an app asking the user once for their hand."""
    from tennis_ai.config import AnalysisConfig
    from tennis_ai.pose import PoseSequence
    from tennis_ai.swing import detect_orientation

    votes: dict[int, Counter] = defaultdict(Counter)
    auto = AnalysisConfig(handedness="auto")
    for path in paths:
        if path.parent.name in _HANDEDNESS_CLUES:
            arm = detect_orientation(PoseSequence.load(path), auto).racket_arm
            votes[subject_of(path.name)][arm] += 1
    return {s: c.most_common(1)[0][0] for s, c in votes.items()}


def cmd_evaluate(args: argparse.Namespace) -> None:
    from tennis_ai.config import AnalysisConfig
    from tennis_ai.pipeline import analyze_pose
    from tennis_ai.pose import PoseSequence

    subjects = set(parse_range(args.subjects)) if args.subjects else None
    paths = [
        p
        for p in sorted((Path(args.data) / "pose").glob("*/*.npz"))
        if subjects is None or subject_of(p.name) in subjects
    ]
    arms = racket_arm_per_player(paths) if args.hand == "player" else {}
    if arms:
        print("每位球員的持拍手（骨架標記）：", dict(Counter(arms.values())), "\n")

    per_class: dict[str, Counter] = defaultdict(Counter)
    scores: dict[str, list[bool]] = defaultdict(list)
    extra = missed = clips = 0
    failures: list[str] = []

    for path in paths:
        folder = path.parent.name
        hand = arms.get(subject_of(path.name), "auto") if args.hand == "player" else args.hand
        cfg = AnalysisConfig(handedness=hand, camera_view=args.view)
        clips += 1
        shots = analyze_pose(PoseSequence.load(path), cfg)
        if not shots:
            missed += 1
            per_class[folder]["(沒偵測到)"] += 1
            failures.append(f"{folder}/{path.stem}: 沒偵測到")
            continue
        extra += len(shots) - 1
        main = max(shots, key=lambda s: s.features.peak_speed)
        per_class[folder][main.label("zh")] += 1
        verdict = judge(TRUTH[folder], main)
        for key, ok in verdict.items():
            if ok is not None:
                scores[key].append(ok)
        if not all(v in (True, None) for v in verdict.values()):
            failures.append(f"{folder}/{path.stem}: 判成 {main.label('zh')}")

    print(f"片段 {clips} 段；沒偵測到 {missed} 段；多偵測 {extra} 拍\n")
    names = {
        "stroke": "擊球類型 (發球/高壓 vs 落地球 vs 截擊)",
        "side": "正拍 vs 反拍",
        "spin": "切削 vs 非切削 (平擊/上旋)",
    }
    for key in ("stroke", "side", "spin"):
        vals = scores[key]
        if vals:
            print(f"{names[key]:34s} {sum(vals) / len(vals):6.1%}  ({sum(vals)}/{len(vals)})")
    print("\n各類別的判斷結果：")
    for folder in TRUTH:
        if per_class[folder]:
            dist = ", ".join(f"{k} {v}" for k, v in per_class[folder].most_common())
            print(f"  {folder:20s} → {dist}")
    if args.show_failures:
        print("\n錯誤清單：")
        for line in failures:
            print("  " + line)


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="command", required=True)

    sp = sub.add_parser("download")
    sp.add_argument("--data", required=True)
    sp.add_argument("--subjects", default="1-55")
    sp.add_argument("--seqs", default="1")
    sp.add_argument("--workers", type=int, default=8, help="parallel downloads")
    sp.set_defaults(func=cmd_download)

    sp = sub.add_parser("pose")
    sp.add_argument("--data", required=True)
    sp.add_argument("--model", default="full", choices=["lite", "full", "heavy"])
    sp.add_argument("--subjects", help="only these players, e.g. 1-27")
    sp.set_defaults(func=cmd_pose)

    sp = sub.add_parser("evaluate")
    sp.add_argument("--data", required=True)
    sp.add_argument("--subjects", help="only these players, e.g. 1-27")
    sp.add_argument(
        "--hand",
        default="player",
        choices=["player", "auto", "right", "left"],
        help="player: decide once per player from their forehands and serves",
    )
    sp.add_argument("--view", default="auto", choices=["auto", "behind", "front"])
    sp.add_argument("--show-failures", action="store_true")
    sp.set_defaults(func=cmd_evaluate)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
