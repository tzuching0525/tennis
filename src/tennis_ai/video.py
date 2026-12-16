"""Video files: pose extraction with MediaPipe, and annotated output.

Needs the optional "vision" dependencies:  pip install -e .[vision]
"""

from __future__ import annotations

import math
import os
import sys
import urllib.request
from collections.abc import Callable, Iterable
from pathlib import Path

import numpy as np

from .ball import BallFinder
from .pose import NUM_LANDMARKS, SKELETON_EDGES, PoseSequence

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


# Plain float arithmetic in the same order as pose-engine.js, which must
# give the same answers to the last bit.
def _torso_size(points: np.ndarray) -> float:
    p = points.tolist()
    dx = (p[11][0] + p[12][0]) / 2 - (p[23][0] + p[24][0]) / 2
    dy = (p[11][1] + p[12][1]) / 2 - (p[23][1] + p[24][1]) / 2
    return math.sqrt(dx * dx + dy * dy)


_TORSO = [11, 12, 23, 24]


def _torso_centre(points: np.ndarray) -> tuple[float, float]:
    p = points.tolist()
    return (
        (p[11][0] + p[12][0] + p[23][0] + p[24][0]) / 4,
        (p[11][1] + p[12][1] + p[23][1] + p[24][1]) / 4,
    )


def _near(points: np.ndarray, previous: np.ndarray, elapsed: float = 0.0) -> bool:
    """Could be the same person elapsed seconds later: of about the same size,
    and within MAX_JUMP torso lengths (more after a while: RUN_SPEED)."""
    size, prev_size = max(_torso_size(points), 1.0), max(_torso_size(previous), 1.0)
    return (
        _distance(points, previous) <= (MAX_JUMP + RUN_SPEED * elapsed) * prev_size
        and 1 / MAX_GROWTH <= size / prev_size <= MAX_GROWTH
    )


# Everyone on court (up to MAX_PEOPLE) is followed, each on a square crop
# around them: the pose model shrinks the whole frame before looking for
# people, so a player who fills only a small part of it (the far side of the
# court) is found badly or not at all. People are found in the first place by
# searching the whole frame and overlapping tiles of two sizes: all of them at
# the start, then a few each frame.
MAX_PEOPLE = 4
CROP_SCALE = 2.2  # crop side / player's size: room for the arms and for moving
CROP_LIFT = 0.1  # the crop sits this much (of its side) higher: arms go up, not down
CROP_MARGIN = 0.12  # move the crop once the player comes this close to its edge
FULL_FRAME_SHARE = 0.75  # no crop (the whole frame) when it is this much of the frame's
# longer side anyway (in a wide, low frame the crop may be taller than the frame:
# black above and below, the player still large for the pose model)
SCAN_SHARES = (0.6, 0.3)  # search tiles, as shares of the frame's shorter side
SCAN_EVERY = 2  # while someone is followed, one search region every this many frames ...
SCAN_PER_FRAME_IDLE = 4  # ... and this many each frame while nobody is
FORGET_AFTER_S = 0.5  # a person not found for this long is no longer followed, but keeps
# their number when found again of the same size near enough to where they were
RUN_SPEED = 10.0  # torso lengths a second: how far someone not seen for a while may be
REFIND_S = 3.0  # someone lost is looked for around where they were for this long
CONFIRM_FRAMES = 3  # found this many times (not only by the search) to count as a person
SAME_PERSON = 0.5  # torso lengths: two people this close together are one
MAX_JUMP = 3.0  # torso lengths a person can be from where they were last found ...
MAX_GROWTH = 2.0  # ... looking at most this much bigger or smaller
REFIND_SCALE = 2.0  # ... in a square this much bigger than their crop
SEARCH_TORSO_MAX = 0.4  # a torso longer than this share of a tile is a piece of someone
FOLLOW_POSES = 2  # people looked for in a crop: the one followed and someone next to them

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
    """A square around the player, or None when the whole frame does as well.

    The current crop is kept while the player stays well inside it and about
    the same size: a still crop lets the pose model smooth over time.
    """
    ext = _extent(points)
    if ext is None:
        return None
    x0, y0, x1, y1 = ext
    side = max(x1 - x0, y1 - y0, 1.0) * CROP_SCALE
    if side >= FULL_FRAME_SHARE * max(width, height):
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


def _search_tiles(width: int, height: int, share: float = SCAN_SHARES[0]) -> list[Box]:
    """Overlapping squares covering the frame."""
    side = round(share * min(width, height))

    def starts(length: int) -> list[int]:
        out = list(range(0, max(length - side, 0) + 1, max(side // 2, 1)))
        if out[-1] < length - side:
            out.append(length - side)
        return out

    return [(x, y, side) for y in starts(height) for x in starts(width)]


def _whole_person(person: Person, region: Box | None) -> bool:
    """A person standing, not a piece of someone cut by a search tile (the
    torso inside it, seen, and not too big for it) or a shadow on the ground
    (shoulders not above the hips)."""
    points = person[0]
    if not np.isfinite(points[_TORSO]).all() or _torso_seen(person) < 0.5:
        return False
    shoulders_y = (float(points[11, 1]) + float(points[12, 1])) / 2
    hips_y = (float(points[23, 1]) + float(points[24, 1])) / 2
    if hips_y - shoulders_y < 0.5 * _torso_size(points):
        return False
    if region is None:
        return True
    x0, y0, side = region
    cx, cy = _torso_centre(points)
    inside = x0 <= cx <= x0 + side and y0 <= cy <= y0 + side
    return inside and _torso_size(points) <= SEARCH_TORSO_MAX * side


class Track:
    """A person on court: number, last pose, crop, and which follower (a pose
    model instance kept for them, slot) follows them (None when lost)."""

    def __init__(self, number: int, points: np.ndarray, t: float, slot: int) -> None:
        self.number, self.points, self.slot = number, points, slot
        self.box: Box | None = None
        self.last_found = t
        self.hits = 1


class PeopleTracker:
    """Who is on court, frame by frame; the pose model is run elsewhere.

    plan() says where to look: a crop for each person followed (slot, box) and
    the search regions (a box, or None for the whole frame). update() takes
    what was found there and returns the people in this frame. Everything is
    done the same way by the phone app (phone/core/pose-engine.js).
    """

    def __init__(self, width: int, height: int, max_people: int = MAX_PEOPLE) -> None:
        self.width, self.height, self.max_people = width, height, max_people
        self.regions: list[Box | None] = [None]
        for share in SCAN_SHARES:
            self.regions += _search_tiles(width, height, share)
        self.next_region = 0
        self.frames = 0
        self.tracks: list[Track] = []
        self.numbers = 0

    def followed(self) -> list[Track]:
        return [tr for tr in self.tracks if tr.slot is not None]

    def confirmed(self) -> list[int]:
        """Numbers of the people found often enough to be people."""
        return [tr.number for tr in self.tracks if tr.hits >= CONFIRM_FRAMES]

    def plan(
        self, t: float, everywhere: bool = False
    ) -> tuple[list[tuple[int, Box | None]], list[Box | None]]:
        """Where to look: (slot, crop or None for the whole frame) for each
        person followed, and the search regions (None: the whole frame)."""
        self.frames += 1
        follow: list[tuple[int, Box | None]] = []
        for tr in self.followed():
            tr.box = _crop_around(tr.points, self.width, self.height, tr.box)
            follow.append((tr.slot, tr.box))
        if everywhere:
            return follow, list(self.regions)
        if len(follow) >= self.max_people:
            return follow, []
        # Around those just lost (hidden behind someone, or missed), then the
        # regions in turn.
        search: list[Box | None] = []
        for tr in self.tracks:
            if tr.slot is None and t - tr.last_found <= REFIND_S:
                box = _crop_around(tr.points, self.width, self.height)
                if box is None:
                    search.append(None)
                else:
                    x0, y0, side = box
                    wide = round(REFIND_SCALE * side)
                    search.append((x0 + (side - wide) // 2, y0 + (side - wide) // 2, wide))
        n = SCAN_PER_FRAME_IDLE if not follow else 1 if self.frames % SCAN_EVERY == 0 else 0
        n = min(n, len(self.regions))
        search += [self.regions[(self.next_region + k) % len(self.regions)] for k in range(n)]
        self.next_region = (self.next_region + n) % len(self.regions)
        return follow, search

    def update(
        self, t: float, followed: dict[int, list[Person]], found: list[tuple[Box | None, Person]]
    ) -> list[tuple[int, Person]]:
        """followed: what each slot's crop gave; found: what the search gave.
        Returns (number, person) of everyone found in this frame."""
        out: dict[int, Person] = {}
        # Each person followed is the one in their crop nearest to where they
        # were (if near enough and of their size), the nearest pairs first: one
        # missed in their crop does not take the person next to them, who is
        # nearer to where someone else was.
        pairs = [
            (_distance(person[0], tr.points), tr.number, tr, person)
            for tr in self.followed()
            for person in followed.get(tr.slot, [])
            if _near(person[0], tr.points)
        ]
        pairs.sort(key=lambda x: x[:2])
        taken: list[np.ndarray] = []
        for _, number, tr, person in pairs:
            if number in out or any(_same_person(person[0], q, SAME_PERSON) for q in taken):
                continue
            taken.append(person[0])
            tr.points, tr.last_found = person[0], t
            tr.hits += 1
            out[number] = person
        # People found by the search who are not followed yet: those found in
        # the most regions first (a real person is found in several of the
        # overlapping tiles, a mistake in one), then the largest.
        for person in _by_support([p for r, p in found if _whole_person(p, r)]):
            points = person[0]
            if any(_same_person(points, tr.points, SAME_PERSON) for tr in self.followed()):
                continue
            free = sorted(set(range(self.max_people)) - {tr.slot for tr in self.followed()})
            if not free:
                break
            lost = [
                tr
                for tr in self.tracks
                if tr.slot is None
                and tr.hits >= CONFIRM_FRAMES
                and _near(points, tr.points, t - tr.last_found)
            ]
            if lost:
                tr = min(lost, key=lambda tr: _distance(points, tr.points))
                tr.slot, tr.points, tr.last_found, tr.box = free[0], points, t, None
            else:
                self.numbers += 1
                tr = Track(self.numbers, points, t, free[0])
                self.tracks.append(tr)
            out[tr.number] = person
        for tr in self.followed():
            if t - tr.last_found > FORGET_AFTER_S:
                tr.slot = None
        # Someone never found again after the search found them was not a person.
        self.tracks = [tr for tr in self.tracks if tr.slot is not None or tr.hits >= CONFIRM_FRAMES]
        return sorted(out.items())


def _by_support(people: list[Person]) -> list[Person]:
    """One of each person found more than once (the one seen best), those
    found most often first, then the largest."""
    groups: list[list[Person]] = []
    for person in sorted(people, key=lambda p: -_torso_size(p[0])):
        for group in groups:
            if _same_person(person[0], group[0][0], SAME_PERSON):
                group.append(person)
                break
        else:
            groups.append([person])
    groups.sort(key=lambda g: (-len(g), -_torso_size(g[0][0])))
    return [max(g, key=_torso_seen) for g in groups]


def _torso_seen(person: Person) -> float:
    v = person[1].tolist()
    return (v[11] + v[12] + v[23] + v[24]) / 4


def _distance(a: np.ndarray, b: np.ndarray) -> float:
    (ax, ay), (bx, by) = _torso_centre(a), _torso_centre(b)
    return math.sqrt((ax - bx) * (ax - bx) + (ay - by) * (ay - by))


def _same_person(a: np.ndarray, b: np.ndarray, torsos: float) -> bool:
    return _distance(a, b) < torsos * max(_torso_size(a), _torso_size(b), 1.0)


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


def extract_people(
    video_path: str | Path,
    model: str = "full",
    max_people: int = MAX_PEOPLE,
    max_frames: int | None = None,
    progress: bool = True,
    target_fps: float | None = None,
    on_progress: ProgressCallback | None = None,
    find_ball: bool = True,
) -> list[PoseSequence]:
    """Run MediaPipe pose on the frames and follow everyone on court (up to
    max_people), each on a crop around them (see PeopleTracker).

    Returns one sequence per person found for at least MIN_PERSON_S, the one
    who looks largest (nearest the camera) first; frames where they were not
    found are NaN. With find_ball, the ball is looked for in the whole picture
    as well (the same PoseSequence.balls for everyone, see ball.py).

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

    def options(mode, num_poses: int) -> vision.PoseLandmarkerOptions:
        return vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=model_bytes),
            running_mode=mode,
            num_poses=num_poses,
        )

    # Per person number: frame index -> (points, visibility, world).
    found: dict[int, dict[int, Person]] = {}
    ball_finder: BallFinder | None = None
    tracker: PeopleTracker | None = None
    followers = [
        vision.PoseLandmarker.create_from_options(options(vision.RunningMode.VIDEO, FOLLOW_POSES))
        for _ in range(max_people)
    ]
    try:
        with vision.PoseLandmarker.create_from_options(
            options(vision.RunningMode.IMAGE, max_people)
        ) as finder:
            i = 0
            while max_frames is None or i < max_frames:
                ok, frame = cap.read()
                if not ok:
                    break
                if not width:
                    height, width = frame.shape[:2]
                    tracker = PeopleTracker(width, height, max_people)
                    ball_finder = BallFinder(width, height) if find_ball else None
                assert tracker is not None
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                timestamp_ms = int(round(i * 1000.0 / fps))
                follow, search = tracker.plan(i / fps, everywhere=i == 0)
                in_crops: dict[int, list[Person]] = {}
                for slot, box in follow:
                    if box is None:
                        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                        result = followers[slot].detect_for_video(image, timestamp_ms)
                        in_crops[slot] = _people(result, 0, 0, width, height)
                    else:
                        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=_cut(rgb, box))
                        result = followers[slot].detect_for_video(image, timestamp_ms)
                        in_crops[slot] = _people(result, box[0], box[1], box[2], box[2])
                searched: list[tuple[Box | None, Person]] = []
                for region in search:
                    if region is None:
                        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                        people = _people(finder.detect(image), 0, 0, width, height)
                    else:
                        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=_cut(rgb, region))
                        people = _people(finder.detect(image), *region, region[2])
                    searched += [(region, p) for p in people]
                here = dict(tracker.update(i / fps, in_crops, searched))
                for number, person in here.items():
                    found.setdefault(number, {})[i] = person
                if ball_finder is not None:
                    ball_finder.add(i / fps, rgb)
                i += 1
                for _ in range(stride - 1):
                    cap.grab()
                if i % 10 == 0 and on_progress is not None:
                    on_progress(i, total)
                if progress and i % 30 == 0:
                    done = f"{i}/{total}" if total else str(i)
                    print(f"\r  pose: frame {done}", end="", file=sys.stderr, flush=True)
    finally:
        for follower in followers:
            follower.close()
    cap.release()
    if progress:
        print(file=sys.stderr)
    if not i:
        raise ValueError(f"No frames could be read from {video_path}")
    assert tracker is not None
    balls = ball_finder.finish() if ball_finder is not None else None
    seen = [
        (
            n,
            [
                (f / fps, *_torso_centre(q[0]), _torso_size(q[0]))
                for f, q in sorted(found[n].items())
            ],
        )
        for n in tracker.confirmed()
        if found.get(n)
    ]
    for later, earlier in _joined(seen).items():
        found[earlier].update(found.pop(later))
    counted = [(n, found[n]) for n in tracker.confirmed() if n in found]
    on_court = _people_on_court(
        [(n, [_torso_size(p[0]) for p in frames.values()]) for n, frames in counted], 1 / fps
    )
    out = []
    for number in on_court:
        frames = found[number]
        kp = np.full((i, NUM_LANDMARKS, 2), np.nan)
        vis = np.zeros((i, NUM_LANDMARKS))
        world = np.full((i, NUM_LANDMARKS, 3), np.nan)
        for f, (points, visibility, w) in frames.items():
            kp[f], vis[f], world[f] = points, visibility, w
        out.append(
            PoseSequence(
                kp,
                fps,
                width,
                height,
                vis,
                world,
                balls,
            )
        )
    return out


MIN_PERSON_S = 1.0  # people found for less time than this (in all) are left out ...
MIN_PRESENCE = (
    0.25  # ... and those found for less than this share of the time the most seen one was
)


JOIN_S = REFIND_S  # someone lost, found again this soon as someone new ...
JOIN_OVERLAP_S = 0.2  # ... (or seen twice at once this long, a bad pose next to them) ...
JOIN_FRAMES = 15  # ... looking about the same size (over this many frames) ...
# ... where they could have run to (MAX_JUMP, RUN_SPEED): the same person


def _joined(people: list[tuple[int, list[tuple[float, float, float, float]]]]) -> dict[int, int]:
    """Numbers of people the tracker lost and then took for someone new: later
    number -> the earlier one's. people: (number, [(t, torso centre x, y,
    torso length)] in time order) of everyone it counted. The two were seen
    together for at most JOIN_OVERLAP_S, the later one was first found within
    JOIN_S of the earlier one's last time, where they could have run to,
    about their size."""
    joined: dict[int, int] = {}
    groups: list[list] = []  # [number, last t, x, y, torso lengths]
    for number, seen in sorted((q for q in people if q[1]), key=lambda q: (q[1][0][0], q[0])):
        t, x, y, _ = seen[0]
        head = max(_middle([s for *_, s in seen[:JOIN_FRAMES]]), 1.0)
        best = None
        for g in groups:
            gap = t - g[1]
            if gap < -JOIN_OVERLAP_S or gap > JOIN_S:
                continue
            tail = max(_middle(g[4][-JOIN_FRAMES:]), 1.0)
            d = math.hypot(x - g[2], y - g[3])
            if not 1 / MAX_GROWTH <= head / tail <= MAX_GROWTH:
                continue
            if d > (MAX_JUMP + RUN_SPEED * max(gap, 0.0)) * tail:
                continue
            if best is None or d < best[0]:
                best = (d, g)
        if best is None:
            groups.append([number, seen[-1][0], seen[-1][1], seen[-1][2], [s for *_, s in seen]])
            continue
        g = best[1]
        joined[number] = g[0]
        g[1], g[2], g[3] = seen[-1][0], seen[-1][1], seen[-1][2]
        g[4] += [s for *_, s in seen]
    return joined


def _middle(xs: list[float]) -> float:
    """The median (the upper middle one of an even count), as pose-engine.js has it."""
    return sorted(xs)[len(xs) // 2]


def _people_on_court(people: list[tuple[int, list[float]]], dt: float) -> list[int]:
    """Numbers of the people on court, of (number, torso lengths in the frames
    they were found in): found for MIN_PERSON_S and MIN_PRESENCE of the time
    the most seen one was (not someone passing by), the most seen and largest
    first: the time counts more than the size (someone in front of the camera
    half the time, looking twice as large, comes after a player seen all along)."""
    most = max((len(sizes) for _, sizes in people), default=0)
    kept = [
        (number, len(sizes) * math.sqrt(sorted(sizes)[len(sizes) // 2]))
        for number, sizes in people
        if len(sizes) * dt >= MIN_PERSON_S and len(sizes) >= MIN_PRESENCE * most
    ]
    return [number for number, _ in sorted(kept, key=lambda x: (-x[1], x[0]))]


def extract_pose(video_path: str | Path, **kwargs) -> PoseSequence:
    """The main player: of the people extract_people finds, the one found in
    the most frames. Raises ValueError when nobody was found."""
    people = extract_people(video_path, **kwargs)
    if not people:
        raise ValueError(f"Nobody was found in {video_path}")
    return max(
        people, key=lambda seq: int(np.isfinite(seq.keypoints).all(axis=2).any(axis=1).sum())
    )


def write_annotated_video(
    video_path: str | Path,
    out_path: str | Path,
    pose: PoseSequence | list[PoseSequence],
    shots: Iterable | list[list],
    label_hold_s: float = 1.2,
) -> None:
    """Copy the video with the skeleton and each shot's label drawn on it.

    pose and shots: one player's, or lists of several players' (numbered on
    the picture, each in their own colour).
    """
    cv2, _ = _require_vision()
    poses = pose if isinstance(pose, list) else [pose]
    shot_lists = shots if isinstance(pose, list) else [list(shots)]
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")
    first = poses[0]
    writer = cv2.VideoWriter(
        str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), first.fps, (first.width, first.height)
    )
    hold = round(label_hold_s * first.fps)
    labels: dict[int, list[str]] = {}
    for k, player_shots in enumerate(shot_lists):
        for shot in player_shots:
            score = shot.rating.score if shot.rating and shot.rating.score is not None else None
            text = shot.label("en") + (f"  {score:.0f}" if score is not None else "")
            if len(poses) > 1:
                text = f"P{k + 1} {text}"
            for f in range(shot.contact_frame, shot.contact_frame + hold):
                labels.setdefault(f, []).append(text)
    colours = [(0, 255, 0), (240, 200, 70), (30, 160, 255), (180, 90, 240)]  # BGR

    i = 0
    while True:
        ok, frame = cap.read()
        if not ok or i >= first.num_frames:
            break
        for k, seq in enumerate(poses):
            pts = seq.keypoints[i]
            colour = colours[k % len(colours)]
            for a, b in SKELETON_EDGES:
                if np.isfinite(pts[[a, b]]).all():
                    pa, pb = tuple(int(v) for v in pts[a]), tuple(int(v) for v in pts[b])
                    cv2.line(frame, pa, pb, colour, 2)
            if len(poses) > 1 and np.isfinite(pts[0]).all():
                at = (int(pts[0][0]) - 8, int(pts[0][1]) - 16)
                cv2.putText(frame, str(k + 1), at, cv2.FONT_HERSHEY_SIMPLEX, 0.9, colour, 2)
        for row, text in enumerate(labels.get(i, [])):
            at = (30, 60 + 50 * row)
            cv2.putText(frame, text, at, cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 6)
            cv2.putText(frame, text, at, cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 255, 255), 2)
        writer.write(frame)
        i += 1
    cap.release()
    writer.release()
