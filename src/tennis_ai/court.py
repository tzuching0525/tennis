"""Court dimensions and the image <-> court-plane mapping (homography).

Court coordinates, in metres:
* origin at the centre of the net
* x across the court, positive to the right as seen from the near baseline
* y along the court, negative on the near (camera) side, positive on the far side
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HALF_LENGTH = 11.885  # net to baseline
SINGLES_HALF_WIDTH = 4.115
DOUBLES_HALF_WIDTH = 5.485
SERVICE_LINE = 6.40  # net to service line
NET_HEIGHT_CENTER = 0.914

COURT_KEYPOINTS: dict[str, tuple[float, float]] = {
    "near_left_doubles": (-DOUBLES_HALF_WIDTH, -HALF_LENGTH),
    "near_right_doubles": (DOUBLES_HALF_WIDTH, -HALF_LENGTH),
    "far_left_doubles": (-DOUBLES_HALF_WIDTH, HALF_LENGTH),
    "far_right_doubles": (DOUBLES_HALF_WIDTH, HALF_LENGTH),
    "near_left_singles": (-SINGLES_HALF_WIDTH, -HALF_LENGTH),
    "near_right_singles": (SINGLES_HALF_WIDTH, -HALF_LENGTH),
    "far_left_singles": (-SINGLES_HALF_WIDTH, HALF_LENGTH),
    "far_right_singles": (SINGLES_HALF_WIDTH, HALF_LENGTH),
    "near_service_left": (-SINGLES_HALF_WIDTH, -SERVICE_LINE),
    "near_service_right": (SINGLES_HALF_WIDTH, -SERVICE_LINE),
    "near_service_t": (0.0, -SERVICE_LINE),
    "far_service_left": (-SINGLES_HALF_WIDTH, SERVICE_LINE),
    "far_service_right": (SINGLES_HALF_WIDTH, SERVICE_LINE),
    "far_service_t": (0.0, SERVICE_LINE),
    "near_center_mark": (0.0, -HALF_LENGTH),
    "far_center_mark": (0.0, HALF_LENGTH),
}


def _normalize(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Hartley normalisation: centre at origin, mean distance sqrt(2)."""
    mean = pts.mean(axis=0)
    dist = np.linalg.norm(pts - mean, axis=1).mean()
    s = np.sqrt(2) / dist if dist > 0 else 1.0
    t = np.array([[s, 0, -s * mean[0]], [0, s, -s * mean[1]], [0, 0, 1]])
    homog = np.column_stack([pts, np.ones(len(pts))]) @ t.T
    return homog, t


def _apply(h: np.ndarray, pts: np.ndarray) -> np.ndarray:
    pts = np.atleast_2d(np.asarray(pts, dtype=np.float64))
    homog = np.column_stack([pts, np.ones(len(pts))]) @ h.T
    return homog[:, :2] / homog[:, 2:3]


@dataclass
class Homography:
    """Maps image pixels to court metres (on the ground plane) and back."""

    matrix: np.ndarray  # 3x3, image -> court

    @classmethod
    def from_points(cls, image_pts: np.ndarray, court_pts: np.ndarray) -> Homography:
        """Direct linear transform from >= 4 point pairs (least squares if more)."""
        src = np.asarray(image_pts, dtype=np.float64)
        dst = np.asarray(court_pts, dtype=np.float64)
        if src.shape != dst.shape or src.shape[0] < 4 or src.shape[1] != 2:
            raise ValueError("Need at least 4 matching (x, y) point pairs")
        src_n, t_src = _normalize(src)
        dst_n, t_dst = _normalize(dst)
        rows = []
        for (x, y, _), (u, v, _) in zip(src_n, dst_n, strict=True):
            rows.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
            rows.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
        _, _, vt = np.linalg.svd(np.asarray(rows))
        h_n = vt[-1].reshape(3, 3)
        h = np.linalg.inv(t_dst) @ h_n @ t_src
        return cls(h / h[2, 2])

    @classmethod
    def from_named_points(cls, image_points: dict[str, tuple[float, float]]) -> Homography:
        """Build from {court keypoint name: (x_px, y_px)}; names from COURT_KEYPOINTS."""
        unknown = set(image_points) - set(COURT_KEYPOINTS)
        if unknown:
            raise ValueError(f"Unknown court keypoints: {sorted(unknown)}")
        names = list(image_points)
        return cls.from_points(
            np.array([image_points[n] for n in names]),
            np.array([COURT_KEYPOINTS[n] for n in names]),
        )

    @classmethod
    def from_calibration_file(cls, path: str | Path) -> Homography:
        """JSON: {"points": {"near_left_singles": [x_px, y_px], ...}} with >= 4 entries."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_named_points({k: tuple(v) for k, v in data["points"].items()})

    def image_to_court(self, pts: np.ndarray) -> np.ndarray:
        return _apply(self.matrix, pts)

    def court_to_image(self, pts: np.ndarray) -> np.ndarray:
        return _apply(np.linalg.inv(self.matrix), pts)


def is_in_court(xy: tuple[float, float], singles: bool = True, margin: float = 0.0) -> bool:
    """True if a bounce at xy is on or inside the lines (line counts as in)."""
    half_w = SINGLES_HALF_WIDTH if singles else DOUBLES_HALF_WIDTH
    return abs(xy[0]) <= half_w + margin and abs(xy[1]) <= HALF_LENGTH + margin


def is_in_service_box(xy: tuple[float, float], target_side: int, box: str | None = None) -> bool:
    """Bounce inside a service box on the half with sign(y) == target_side.

    box: "left" / "right" (as seen from the near baseline) or None for either box.
    """
    x, y = xy
    if y * target_side < 0 or abs(y) > SERVICE_LINE or abs(x) > SINGLES_HALF_WIDTH:
        return False
    if box == "left":
        return x <= 0
    if box == "right":
        return x >= 0
    return True
