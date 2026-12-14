"""Ball speed from where and when the ball was hit and where and when it bounced.

A phone at 30-60 fps cannot see the ball's depth directly, but the bounce point
lies on the ground, so a court homography gives its true position. Given the
hit point, the bounce point and the flight time, we solve for the launch
velocity of a ball that flies under gravity, air drag and (optionally) a
Magnus force from spin. The launch speed is what a radar gun would report.

The flight time is only known to within about one frame at each end, so
`estimate_speed` also returns the range that +/- one frame gives.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import root

G = 9.81

# Rough lift coefficients (positive = downward Magnus force, as with topspin).
SPIN_LIFT: dict[str | None, float] = {
    None: 0.0,
    "flat": 0.0,
    "topspin": 0.15,
    "slice": -0.10,
    "lob": 0.0,
}

DEFAULT_CONTACT_HEIGHT: dict[str, float] = {
    "groundstroke": 1.0,
    "volley": 1.1,
    "serve": 2.7,
    "overhead": 2.6,
}


@dataclass(frozen=True)
class BallParams:
    mass: float = 0.0577  # kg
    diameter: float = 0.067  # m
    drag_coefficient: float = 0.55
    air_density: float = 1.2  # kg/m^3

    @property
    def _k(self) -> float:
        area = math.pi * (self.diameter / 2) ** 2
        return 0.5 * self.air_density * area / self.mass

    def drag_k(self) -> float:
        """Drag deceleration = drag_k * v^2."""
        return self._k * self.drag_coefficient

    def lift_k(self, lift_coefficient: float) -> float:
        return self._k * lift_coefficient


def _derivative(state: np.ndarray, kd: float, kl: float) -> np.ndarray:
    _, _, vx, vz = state
    v = math.hypot(vx, vz)
    ax = -kd * v * vx + kl * v * vz
    az = -kd * v * vz - kl * v * vx - G
    return np.array([vx, vz, ax, az])


def _rk4_step(state: np.ndarray, dt: float, kd: float, kl: float) -> np.ndarray:
    k1 = _derivative(state, kd, kl)
    k2 = _derivative(state + 0.5 * dt * k1, kd, kl)
    k3 = _derivative(state + 0.5 * dt * k2, kd, kl)
    k4 = _derivative(state + dt * k3, kd, kl)
    return state + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)


def fly(
    v_horizontal: float,
    v_vertical: float,
    height: float,
    duration: float,
    lift_coefficient: float = 0.0,
    params: BallParams | None = None,
    dt: float = 1e-3,
) -> np.ndarray:
    """State [horizontal distance, height, vx, vz] after `duration` seconds."""
    params = params or BallParams()
    kd, kl = params.drag_k(), params.lift_k(lift_coefficient)
    steps = max(1, math.ceil(duration / dt))
    h = duration / steps
    state = np.array([0.0, height, v_horizontal, v_vertical])
    for _ in range(steps):
        state = _rk4_step(state, h, kd, kl)
    return state


def fly_until_ground(
    speed: float,
    angle_deg: float,
    height: float,
    lift_coefficient: float = 0.0,
    params: BallParams | None = None,
    dt: float = 1e-3,
    max_time: float = 10.0,
) -> tuple[float, float]:
    """Simulate a shot until it lands. Returns (flight time s, distance m)."""
    params = params or BallParams()
    kd, kl = params.drag_k(), params.lift_k(lift_coefficient)
    a = math.radians(angle_deg)
    state = np.array([0.0, height, speed * math.cos(a), speed * math.sin(a)])
    t = 0.0
    while t < max_time:
        nxt = _rk4_step(state, dt, kd, kl)
        if nxt[1] <= 0.0:
            frac = state[1] / (state[1] - nxt[1])
            return t + frac * dt, float(state[0] + frac * (nxt[0] - state[0]))
        state, t = nxt, t + dt
    raise ValueError("Ball did not land within max_time")


@dataclass(frozen=True)
class SpeedEstimate:
    launch_kmh: float  # speed off the racket (what a radar gun reads)
    launch_angle_deg: float
    bounce_kmh: float  # speed just before the bounce
    average_kmh: float  # ground distance / flight time
    distance_m: float
    flight_time_s: float
    low_kmh: float | None = None  # launch speed if the flight took one frame longer
    high_kmh: float | None = None  # ... or one frame shorter

    def to_dict(self) -> dict:
        return {k: (round(v, 2) if isinstance(v, float) else v) for k, v in self.__dict__.items()}


def solve_launch(
    distance_m: float,
    flight_time_s: float,
    contact_height_m: float = 1.0,
    lift_coefficient: float = 0.0,
    params: BallParams | None = None,
) -> tuple[float, float, np.ndarray]:
    """Launch velocity (vx, vz) that lands `distance_m` away after `flight_time_s`."""
    if distance_m <= 0 or flight_time_s <= 0:
        raise ValueError("distance and flight time must be positive")
    params = params or BallParams()
    t = flight_time_s
    guess = np.array([distance_m / t, (0.5 * G * t * t - contact_height_m) / t])

    def residual(v: np.ndarray) -> np.ndarray:
        end = fly(v[0], v[1], contact_height_m, t, lift_coefficient, params)
        return np.array([end[0] - distance_m, end[1]])

    sol = root(residual, guess, method="hybr")
    if not sol.success or np.max(np.abs(residual(sol.x))) > 1e-3:
        raise ValueError(f"No trajectory fits {distance_m:.2f} m in {t:.3f} s")
    vx, vz = sol.x
    return float(vx), float(vz), fly(vx, vz, contact_height_m, t, lift_coefficient, params)


def estimate_speed(
    distance_m: float,
    flight_time_s: float,
    contact_height_m: float = 1.0,
    spin: str | None = None,
    fps: float | None = None,
    params: BallParams | None = None,
) -> SpeedEstimate:
    cl = SPIN_LIFT.get(spin, 0.0)
    vx, vz, end = solve_launch(distance_m, flight_time_s, contact_height_m, cl, params)

    low = high = None
    if fps:
        frame = 1.0 / fps
        try:
            lx, lz, _ = solve_launch(
                distance_m, flight_time_s + frame, contact_height_m, cl, params
            )
            low = math.hypot(lx, lz) * 3.6
        except ValueError:
            pass
        if flight_time_s - frame > 0:
            try:
                hx, hz, _ = solve_launch(
                    distance_m, flight_time_s - frame, contact_height_m, cl, params
                )
                high = math.hypot(hx, hz) * 3.6
            except ValueError:
                pass

    return SpeedEstimate(
        launch_kmh=math.hypot(vx, vz) * 3.6,
        launch_angle_deg=math.degrees(math.atan2(vz, vx)),
        bounce_kmh=math.hypot(end[2], end[3]) * 3.6,
        average_kmh=distance_m / flight_time_s * 3.6,
        distance_m=distance_m,
        flight_time_s=flight_time_s,
        low_kmh=low,
        high_kmh=high,
    )


def estimate_shot_speed(
    hit_xy: tuple[float, float],
    bounce_xy: tuple[float, float],
    hit_time_s: float,
    bounce_time_s: float,
    stroke: str = "groundstroke",
    spin: str | None = None,
    contact_height_m: float | None = None,
    fps: float | None = None,
) -> SpeedEstimate:
    """Speed of a shot from court positions (metres) of the hit and the bounce."""
    distance = math.dist(hit_xy, bounce_xy)
    height = (
        contact_height_m
        if contact_height_m is not None
        else DEFAULT_CONTACT_HEIGHT.get(stroke, 1.0)
    )
    return estimate_speed(distance, bounce_time_s - hit_time_s, height, spin, fps)
