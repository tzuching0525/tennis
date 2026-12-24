"""Pose sequences in the MediaPipe 33-landmark layout, plus clean-up helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.signal import savgol_filter

NUM_LANDMARKS = 33

# MediaPipe names sides from the person's own point of view.
LANDMARKS: dict[str, int] = {
    "nose": 0,
    "left_shoulder": 11,
    "right_shoulder": 12,
    "left_elbow": 13,
    "right_elbow": 14,
    "left_wrist": 15,
    "right_wrist": 16,
    "left_hip": 23,
    "right_hip": 24,
    "left_knee": 25,
    "right_knee": 26,
    "left_ankle": 27,
    "right_ankle": 28,
}

SKELETON_EDGES: list[tuple[int, int]] = [
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
    (11, 23),
    (12, 24),
    (23, 24),
    (23, 25),
    (25, 27),
    (24, 26),
    (26, 28),
]


@dataclass
class PoseSequence:
    """Keypoints of one player over time.

    keypoints: (T, 33, 2) image pixels, x to the right and y downwards.
               Missing detections are NaN.
    world: (T, 33, 3) MediaPipe's 3D estimate in metres, hips at the origin,
           axes as the camera's (x right, y down, z away from the camera).
    """

    keypoints: np.ndarray
    fps: float
    width: int
    height: int
    visibility: np.ndarray | None = None  # (T, 33), 0..1
    world: np.ndarray | None = None  # (T, 33, 3) metres
    balls: list | None = None  # ball.BallFrame of the analysed frames, when looked for
    ball_net: bool = False  # the balls are the trained ball net's (the phone app's), see ball_path

    def __post_init__(self) -> None:
        self.keypoints = np.asarray(self.keypoints, dtype=np.float64)
        if self.keypoints.ndim != 3 or self.keypoints.shape[1:] != (NUM_LANDMARKS, 2):
            raise ValueError(
                f"keypoints must be (T, {NUM_LANDMARKS}, 2), got {self.keypoints.shape}"
            )
        if self.fps <= 0:
            raise ValueError("fps must be positive")
        if self.visibility is not None:
            self.visibility = np.asarray(self.visibility, dtype=np.float64)
        if self.world is not None:
            self.world = np.asarray(self.world, dtype=np.float64)
            if self.world.shape != (self.keypoints.shape[0], NUM_LANDMARKS, 3):
                raise ValueError(f"world must be (T, {NUM_LANDMARKS}, 3), got {self.world.shape}")

    @property
    def num_frames(self) -> int:
        return self.keypoints.shape[0]

    @property
    def duration_s(self) -> float:
        return self.num_frames / self.fps

    def joint(self, name: str) -> np.ndarray:
        """(T, 2) trajectory of one landmark."""
        return self.keypoints[:, LANDMARKS[name], :]

    def save(self, path: str | Path) -> None:
        np.savez_compressed(
            path,
            keypoints=self.keypoints,
            visibility=self.visibility if self.visibility is not None else np.empty(0),
            world=self.world if self.world is not None else np.empty(0),
            fps=self.fps,
            width=self.width,
            height=self.height,
            **self._ball_arrays(),
        )

    def _ball_arrays(self) -> dict:
        if self.balls is None:
            return {}
        from .ball import frames_to_array

        times, rows = frames_to_array(self.balls)
        return {"ball_frames": times, "ball_candidates": rows}

    @classmethod
    def load(cls, path: str | Path) -> PoseSequence:
        with np.load(path) as data:
            vis = data["visibility"]
            world = data["world"] if "world" in data else np.empty(0)
            balls = None
            if "ball_frames" in data:  # (files with ball_times are from an older ball finder)
                from .ball import frames_from_array

                balls = frames_from_array(data["ball_frames"], data["ball_candidates"])
            return cls(
                keypoints=data["keypoints"],
                fps=float(data["fps"]),
                width=int(data["width"]),
                height=int(data["height"]),
                visibility=vis if vis.size else None,
                world=world if world.size else None,
                balls=balls,
            )


def true_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """[start, stop) index pairs of consecutive True values."""
    padded = np.concatenate([[0], mask.astype(np.int8), [0]])
    edges = np.flatnonzero(np.diff(padded))
    return list(zip(edges[0::2].tolist(), edges[1::2].tolist(), strict=True))


def fill_gaps(x: np.ndarray, max_gap: int) -> np.ndarray:
    """Linearly interpolate interior NaN runs no longer than max_gap samples."""
    out = x.copy()
    n = len(out)
    for start, stop in true_runs(np.isnan(out)):
        if start == 0 or stop == n or stop - start > max_gap:
            continue
        out[start:stop] = np.interp(
            np.arange(start, stop), [start - 1, stop], [out[start - 1], out[stop]]
        )
    return out


def smooth_valid_runs(x: np.ndarray, window: int, polyorder: int = 2) -> np.ndarray:
    """Savitzky-Golay smoothing applied separately to each run without NaNs."""
    out = x.copy()
    for start, stop in true_runs(~np.isnan(x)):
        length = stop - start
        w = min(window, length if length % 2 == 1 else length - 1)
        if w > polyorder + 1:
            out[start:stop] = savgol_filter(x[start:stop], w, polyorder)
    return out


def clean_pose(
    seq: PoseSequence, max_gap_s: float = 0.25, smoothing_window_s: float = 0.15
) -> PoseSequence:
    """Fill short detection gaps and smooth jitter."""
    max_gap = max(1, round(max_gap_s * seq.fps))
    # At low frame rates (e.g. 18 fps) a swing is only a few frames: smooth less.
    window = max(3, round(smoothing_window_s * seq.fps))
    if window % 2 == 0:
        window += 1
    kp = seq.keypoints.copy()
    for j in range(NUM_LANDMARKS):
        for c in range(2):
            kp[:, j, c] = smooth_valid_runs(fill_gaps(kp[:, j, c], max_gap), window)
    world = None
    if seq.world is not None:
        world = seq.world.copy()
        for j in LANDMARKS.values():  # only the analysed joints
            for c in range(3):
                world[:, j, c] = smooth_valid_runs(fill_gaps(world[:, j, c], max_gap), window)
    return PoseSequence(kp, seq.fps, seq.width, seq.height, seq.visibility, world)
