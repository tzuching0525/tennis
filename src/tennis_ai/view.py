"""Seeing the player from a standard viewpoint, whatever the camera angle.

The stroke features are measured in the picture, so they assume the camera
looks at the player from in front or from behind, roughly level. From the
side the forehand/backhand call becomes a coin toss, and from high up the
stroke type suffers (THETIS players at simulated angles: forehand/backhand
78% from the front, 49% side-on; stroke type 76% level, 59% from 40 degrees
up).

MediaPipe also estimates every landmark in 3D: metres, hips at the origin,
axes as the camera's (x right, y down, z away from the camera). That skeleton
is turned so that the trunk stands upright and the player's stance (the hip
and shoulder lines, over the whole clip) runs across the picture, then
projected back onto the image at the player's size and position.

On the same simulated angles this keeps the frontal accuracy at any yaw and
up to 40 degrees of elevation. How much less exact MediaPipe's depth is in a
real side-on video has not been measured yet.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .pose import LANDMARKS, PoseSequence

_LS, _RS = LANDMARKS["left_shoulder"], LANDMARKS["right_shoulder"]
_LH, _RH = LANDMARKS["left_hip"], LANDMARKS["right_hip"]


@dataclass(frozen=True)
class View:
    """Where the camera is, seen from the player's stance."""

    yaw_deg: float  # stance line in the ground plane: 0 across the picture, +-90 side-on
    elev_deg: float  # > 0: the camera looks down on the player

    @property
    def side_on_deg(self) -> float:
        return abs(self.yaw_deg)

    def describe(self) -> str:
        return f"相機偏離正面/背面約 {self.side_on_deg:.0f}°，俯角約 {self.elev_deg:.0f}°"


def _trunk(world: np.ndarray) -> np.ndarray:
    return (world[:, _LS] + world[:, _RS]) / 2 - (world[:, _LH] + world[:, _RH]) / 2


def level(world: np.ndarray, elev_deg: float) -> np.ndarray:
    """Undo a camera that looks down by elev_deg (a turn about the x axis)."""
    e = np.radians(elev_deg)
    x, y, z = world[..., 0], world[..., 1], world[..., 2]
    return np.stack([x, y * np.cos(e) + z * np.sin(e), -y * np.sin(e) + z * np.cos(e)], axis=-1)


def turn(world: np.ndarray, yaw_deg: float) -> np.ndarray:
    """Turn about the vertical axis: a line at angle a in the ground plane ends at a - yaw."""
    a = np.radians(yaw_deg)
    x, y, z = world[..., 0], world[..., 1], world[..., 2]
    return np.stack([x * np.cos(a) + z * np.sin(a), y, -x * np.sin(a) + z * np.cos(a)], axis=-1)


def estimate_view(world: np.ndarray | None) -> View | None:
    """The camera angle, from the trunk's tilt and the stance's direction."""
    if world is None:
        return None
    trunk = _trunk(world)
    ok = np.isfinite(trunk).all(axis=1)
    if ok.sum() < 3:
        return None
    u = trunk[ok] / np.linalg.norm(trunk[ok], axis=1, keepdims=True)
    u = np.median(u, axis=0)
    elev = -float(np.degrees(np.arctan2(u[2], -u[1])))
    upright = level(world, elev)
    lines = np.concatenate([upright[:, _RH] - upright[:, _LH], upright[:, _RS] - upright[:, _LS]])
    a = np.arctan2(lines[:, 2], lines[:, 0])
    a = a[np.isfinite(a)]
    # A line has no direction: average the doubled angles.
    yaw = float(np.degrees(np.arctan2(np.mean(np.sin(2 * a)), np.mean(np.cos(2 * a))) / 2))
    return View(yaw, elev)


def standard_view(seq: PoseSequence, view: View) -> PoseSequence:
    """The sequence as a level camera square to the player's stance would see it."""
    if seq.world is None:
        return seq
    kp = seq.keypoints
    torso_px = np.nanmedian(np.linalg.norm(_trunk(kp), axis=1))
    torso_m = np.nanmedian(np.linalg.norm(_trunk(seq.world), axis=1))
    if not (np.isfinite(torso_px) and np.isfinite(torso_m)) or torso_m <= 0:
        return seq
    w = turn(level(seq.world, view.elev_deg), view.yaw_deg)
    hips = (kp[:, _LH] + kp[:, _RH]) / 2
    projected = (torso_px / torso_m) * w[..., :2] + hips[:, None, :]
    return PoseSequence(projected, seq.fps, seq.width, seq.height, seq.visibility, seq.world)


def needs_correction(view: View, min_side_on_deg: float, min_elev_deg: float) -> bool:
    return view.side_on_deg >= min_side_on_deg or abs(view.elev_deg) >= min_elev_deg
