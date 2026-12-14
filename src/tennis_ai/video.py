"""Video files: pose extraction with MediaPipe, and annotated output.

Needs the optional "vision" dependencies:  pip install -e .[vision]
"""

from __future__ import annotations

import os
import sys
import urllib.request
from collections.abc import Callable, Iterable
from pathlib import Path

import numpy as np

from .pose import LANDMARKS, NUM_LANDMARKS, SKELETON_EDGES, PoseSequence

MODEL_URLS = {
    variant: (
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
        f"pose_landmarker_{variant}/float16/latest/pose_landmarker_{variant}.task"
    )
    for variant in ("lite", "full", "heavy")
}


def _require_vision():
    try:
        import cv2
        import mediapipe as mp
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise SystemExit(
            "Video analysis needs OpenCV and MediaPipe: pip install -e .[vision]"
        ) from exc
    return cv2, mp


def model_cache_dir() -> Path:
    return Path(os.environ.get("TENNIS_AI_CACHE", Path.home() / ".cache" / "tennis_ai"))


def load_model(variant: str = "full") -> bytes:
    """Model bytes, downloaded once into the cache folder."""
    if variant not in MODEL_URLS:
        raise ValueError(f"model must be one of {sorted(MODEL_URLS)}")
    path = model_cache_dir() / f"pose_landmarker_{variant}.task"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading pose model ({variant}) ...", file=sys.stderr)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(MODEL_URLS[variant], tmp)
        tmp.replace(path)
    # Pass bytes, not a path: MediaPipe's native loader mishandles non-ASCII paths on Windows.
    return path.read_bytes()


def _torso_size(points: np.ndarray) -> float:
    shoulders = (points[LANDMARKS["left_shoulder"]] + points[LANDMARKS["right_shoulder"]]) / 2
    hips = (points[LANDMARKS["left_hip"]] + points[LANDMARKS["right_hip"]]) / 2
    return float(np.linalg.norm(shoulders - hips))


_TORSO = [11, 12, 23, 24]


def _pick_player(
    candidates: list[tuple[np.ndarray, np.ndarray]], previous: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray] | None:
    """Choose the tracked player.

    With a recent position: the person nearest to it, or nobody if everyone is
    far away (the player was missed and only the opponent was found).
    Without one: the largest person, i.e. the one nearest the camera.
    """
    if previous is None:
        return max(candidates, key=lambda c: _torso_size(c[0]))
    prev_center = previous[_TORSO].mean(axis=0)
    best = min(candidates, key=lambda c: np.linalg.norm(c[0][_TORSO].mean(axis=0) - prev_center))
    jump = np.linalg.norm(best[0][_TORSO].mean(axis=0) - prev_center)
    return best if jump <= 3.0 * max(_torso_size(previous), 1.0) else None


ProgressCallback = Callable[[int, int | None], None]


def extract_pose(
    video_path: str | Path,
    model: str = "full",
    max_people: int = 2,
    max_frames: int | None = None,
    progress: bool = True,
    target_fps: float | None = None,
    on_progress: ProgressCallback | None = None,
) -> PoseSequence:
    """Run MediaPipe pose on the frames and keep one player (the nearest one).

    target_fps: process only every n-th frame so that roughly this rate is
    left (a 60 fps phone video at target 30 takes half the time).
    on_progress(frames_done, frames_total_or_None) is called every few frames.
    """
    cv2, mp = _require_vision()
    from mediapipe.tasks.python import BaseOptions, vision

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")
    source_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    stride = 1
    if target_fps and source_fps > 1.25 * target_fps:
        stride = round(source_fps / target_fps)
    fps = source_fps / stride
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or None
    if total:
        total = -(-total // stride)
        if max_frames is not None:
            total = min(total, max_frames)
    # Taken from the first frame: phone videos come out rotated, and the size
    # OpenCV reports for them is the one before rotation.
    width = height = 0

    options = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_buffer=load_model(model)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=max_people,
    )
    frames_kp: list[np.ndarray] = []
    frames_vis: list[np.ndarray] = []
    previous: np.ndarray | None = None
    missed = 0
    forget_after = round(fps * 0.5)  # re-acquire the nearest player after this many misses
    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        i = 0
        while max_frames is None or i < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if not width:
                height, width = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = landmarker.detect_for_video(image, int(round(i * 1000.0 / fps)))
            kp = np.full((NUM_LANDMARKS, 2), np.nan)
            vis = np.zeros(NUM_LANDMARKS)
            if result.pose_landmarks:
                candidates = [
                    (
                        np.array([[lm.x * width, lm.y * height] for lm in person]),
                        np.array([lm.visibility or 0.0 for lm in person]),
                    )
                    for person in result.pose_landmarks
                ]
                picked = _pick_player(candidates, previous)
                if picked is not None:
                    kp, vis = picked
                    previous, missed = kp, 0
            if not np.isfinite(kp).all():
                missed += 1
                if missed > forget_after:
                    previous = None
            frames_kp.append(kp)
            frames_vis.append(vis)
            i += 1
            for _ in range(stride - 1):
                cap.grab()
            if i % 10 == 0 and on_progress is not None:
                on_progress(i, total)
            if progress and i % 30 == 0:
                done = f"{i}/{total}" if total else str(i)
                print(f"\r  pose: frame {done}", end="", file=sys.stderr, flush=True)
    cap.release()
    if progress:
        print(file=sys.stderr)
    if not frames_kp:
        raise ValueError(f"No frames could be read from {video_path}")
    return PoseSequence(np.stack(frames_kp), fps, width, height, np.stack(frames_vis))


def write_annotated_video(
    video_path: str | Path,
    out_path: str | Path,
    pose: PoseSequence,
    shots: Iterable,
    label_hold_s: float = 1.2,
) -> None:
    """Copy the video with the skeleton and each shot's label drawn on it."""
    cv2, _ = _require_vision()
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")
    writer = cv2.VideoWriter(
        str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), pose.fps, (pose.width, pose.height)
    )
    hold = round(label_hold_s * pose.fps)
    labels: dict[int, str] = {}
    for shot in shots:
        score = shot.rating.score if shot.rating and shot.rating.score is not None else None
        text = shot.label("en") + (f"  {score:.0f}" if score is not None else "")
        for f in range(shot.contact_frame, shot.contact_frame + hold):
            labels[f] = text

    i = 0
    while True:
        ok, frame = cap.read()
        if not ok or i >= pose.num_frames:
            break
        pts = pose.keypoints[i]
        for a, b in SKELETON_EDGES:
            if np.isfinite(pts[[a, b]]).all():
                pa, pb = tuple(int(v) for v in pts[a]), tuple(int(v) for v in pts[b])
                cv2.line(frame, pa, pb, (0, 255, 0), 2)
        if i in labels:
            cv2.putText(frame, labels[i], (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 6)
            cv2.putText(frame, labels[i], (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 255, 255), 2)
        writer.write(frame)
        i += 1
    cap.release()
    writer.release()
