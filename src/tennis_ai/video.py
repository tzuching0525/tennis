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

from .ball import BallFinder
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
    candidates: list[Person], previous: np.ndarray | None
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


# The pose model shrinks the whole frame before looking for people, so a player
# who fills only a small part of it (a court filmed from behind the baseline)
# is found badly or not at all. Such a player is analysed on a square crop
# around their last position instead, and found in the first place by
# searching overlapping tiles.
CROP_SCALE = 2.2  # crop side / player's size: room for the arms and for moving
CROP_LIFT = 0.1  # the crop sits this much (of its side) higher: arms go up, not down
CROP_MARGIN = 0.12  # move the crop once the player comes this close to its edge
FULL_FRAME_SHARE = 0.75  # no crop when it would cover this much of the frame anyway
CROP_TRACKING = True  # VIDEO mode on the crop (temporal smoothing); else one image at a time
TILE_SHARE = 0.6  # search tiles, as a share of the frame's shorter side
SEARCH_EVERY_S = 0.5  # how often to search the tiles while nobody is found

Box = tuple[int, int, int]  # x0, y0, side: a square region of the frame
# (33, 2) pixel coordinates, (33,) visibility, (33, 3) 3D landmarks in metres
Person = tuple[np.ndarray, np.ndarray, np.ndarray]


def _extent(points: np.ndarray) -> tuple[float, float, float, float] | None:
    ok = np.isfinite(points).all(axis=1)
    if ok.sum() < 4:
        return None
    (x0, y0), (x1, y1) = points[ok].min(axis=0), points[ok].max(axis=0)
    return float(x0), float(y0), float(x1), float(y1)


def _crop_around(
    points: np.ndarray, width: int, height: int, current: Box | None = None
) -> Box | None:
    """A square around the player, or None when the full frame does as well.

    The current crop is kept while the player stays well inside it and about
    the same size: a still crop lets the pose model smooth over time.
    """
    ext = _extent(points)
    if ext is None:
        return None
    x0, y0, x1, y1 = ext
    side = max(x1 - x0, y1 - y0, 1.0) * CROP_SCALE
    if side >= FULL_FRAME_SHARE * min(width, height):
        return None
    side = max(side, 64.0)
    if current is not None:
        cx, cy, cs = current
        m = CROP_MARGIN * cs
        inside = cx + m <= x0 and x1 <= cx + cs - m and cy + m <= y0 and y1 <= cy + cs - m
        if inside and 0.75 < side / cs < 1.33:
            return current
    centre_y = (y0 + y1) / 2 - CROP_LIFT * side
    return round((x0 + x1 - side) / 2), round(centre_y - side / 2), round(side)


def _search_tiles(width: int, height: int) -> list[Box]:
    """Overlapping squares covering the frame."""
    side = round(TILE_SHARE * min(width, height))

    def starts(length: int) -> list[int]:
        out = list(range(0, max(length - side, 0) + 1, max(side // 2, 1)))
        if out[-1] < length - side:
            out.append(length - side)
        return out

    return [(x, y, side) for y in starts(height) for x in starts(width)]


def _cut(rgb: np.ndarray, box: Box) -> np.ndarray:
    """The box's pixels, black where it reaches past the frame edge."""
    x0, y0, side = box
    h, w = rgb.shape[:2]
    out = np.zeros((side, side, 3), dtype=rgb.dtype)
    ax0, ay0, ax1, ay1 = max(x0, 0), max(y0, 0), min(x0 + side, w), min(y0 + side, h)
    if ax1 > ax0 and ay1 > ay0:
        out[ay0 - y0 : ay1 - y0, ax0 - x0 : ax1 - x0] = rgb[ay0:ay1, ax0:ax1]
    return out


def _people(result, x0: float, y0: float, sx: float, sy: float) -> list[Person]:
    """Detected people in frame pixels (the image was the region x0, y0, sx by sy)."""
    worlds = result.pose_world_landmarks or []
    return [
        (
            np.array([[x0 + lm.x * sx, y0 + lm.y * sy] for lm in person]),
            np.array([lm.visibility or 0.0 for lm in person]),
            np.array([[lm.x, lm.y, lm.z] for lm in worlds[k]])
            if k < len(worlds)
            else np.full((NUM_LANDMARKS, 3), np.nan),
        )
        for k, person in enumerate(result.pose_landmarks)
    ]


ProgressCallback = Callable[[int, int | None], None]


def extract_pose(
    video_path: str | Path,
    model: str = "full",
    max_people: int = 2,
    max_frames: int | None = None,
    progress: bool = True,
    target_fps: float | None = None,
    on_progress: ProgressCallback | None = None,
    find_ball: bool = True,
) -> PoseSequence:
    """Run MediaPipe pose on the frames and keep one player (the nearest one).

    A player who looks small in the frame is followed on a zoomed-in crop.
    With find_ball, the ball is looked for around the player as well
    (PoseSequence.balls, see ball.py).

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

    model_bytes = load_model(model)

    def options(mode) -> vision.PoseLandmarkerOptions:
        return vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=model_bytes),
            running_mode=mode,
            num_poses=max_people,
        )

    frames_kp: list[np.ndarray] = []
    frames_vis: list[np.ndarray] = []
    frames_world: list[np.ndarray] = []
    previous: np.ndarray | None = None
    missed = 0
    forget_after = round(fps * 0.5)  # re-acquire the nearest player after this many misses
    search_every = max(1, round(fps * SEARCH_EVERY_S))
    crop: Box | None = None
    balls: BallFinder | None = None
    crop_mode = vision.RunningMode.VIDEO if CROP_TRACKING else vision.RunningMode.IMAGE
    with (
        vision.PoseLandmarker.create_from_options(options(vision.RunningMode.VIDEO)) as tracker,
        vision.PoseLandmarker.create_from_options(options(crop_mode)) as crop_tracker,
        vision.PoseLandmarker.create_from_options(options(vision.RunningMode.IMAGE)) as finder,
    ):

        def in_box(rgb: np.ndarray, box: Box, timestamp_ms: int | None = None) -> list[Person]:
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=_cut(rgb, box))
            if timestamp_ms is None:
                result = finder.detect(image)
            elif CROP_TRACKING:
                result = crop_tracker.detect_for_video(image, timestamp_ms)
            else:
                result = crop_tracker.detect(image)
            return _people(result, box[0], box[1], box[2], box[2])

        i = 0
        while max_frames is None or i < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if not width:
                height, width = frame.shape[:2]
                balls = BallFinder(width, height) if find_ball else None
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            timestamp_ms = int(round(i * 1000.0 / fps))
            crop = _crop_around(previous, width, height, crop) if previous is not None else None
            people = in_box(rgb, crop, timestamp_ms) if crop else []
            if not people:
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                result = tracker.detect_for_video(image, timestamp_ms)
                people = _people(result, 0, 0, width, height)
            if not people and previous is None and i % search_every == 0:
                for tile in _search_tiles(width, height):
                    people += in_box(rgb, tile)
            kp = np.full((NUM_LANDMARKS, 2), np.nan)
            vis = np.zeros(NUM_LANDMARKS)
            world = np.full((NUM_LANDMARKS, 3), np.nan)
            picked = _pick_player(people, previous) if people else None
            if picked is not None:
                kp, vis, world = picked
                previous, missed = kp, 0
            if not np.isfinite(kp).all():
                missed += 1
                if missed > forget_after:
                    previous = None
            frames_kp.append(kp)
            frames_vis.append(vis)
            frames_world.append(world)
            if balls is not None:
                balls.add(i / fps, rgb, kp)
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
    return PoseSequence(
        np.stack(frames_kp),
        fps,
        width,
        height,
        np.stack(frames_vis),
        np.stack(frames_world),
        balls.finish() if balls is not None else None,
    )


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
