"""Horizon capture sink and dual partition counters (P6.4).

Many-body capture films (1,000 pulsars against TON 618) live or die
on accounting, truth rule T6.5: the capture radius is declared in
Schwarzschild radii, and swallowed + survived equals the total on
every frame. ``capture_radius_rs = 1.0`` is the horizon itself;
``2.598`` is the relativistic capture cross-section (the shadow
radius, 3*sqrt(3)/2 r_s), the impact parameter below which a photon
or a near-light-speed particle is captured. The spec must say which
one it used; this module refuses silent defaults in film code by
requiring the value at construction.

Captured tracers freeze at the capture sphere: the crossing time and
position are interpolated between the bracketing frames, the tracer
is reported at r = r_capture for that frame, and ``visible`` goes
false afterwards (the renderer's hide_render / zero-scale flag).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

SHADOW_RADIUS_RS = 3.0 * math.sqrt(3.0) / 2.0  # 2.598...


@dataclass
class CaptureResult:
    swallowed_count: np.ndarray   # (frames,) int
    survived_count: np.ndarray    # (frames,) int
    capture_time: np.ndarray      # (n,) nan when never captured
    capture_frame: np.ndarray     # (n,) first swallowed frame, -1 if never
    frozen_pos: np.ndarray        # (frames, n, 3) positions to draw
    visible: np.ndarray           # (frames, n) bool

    @property
    def total(self) -> int:
        return int(self.swallowed_count[0] + self.survived_count[0])

    def check_conservation(self) -> None:
        if not np.all(self.swallowed_count + self.survived_count
                      == self.total):
            raise AssertionError("swallowed + survived != total (T6.5)")
        if np.any(np.diff(self.swallowed_count) < 0):
            raise AssertionError("swallowed_count must not decrease")


@dataclass(frozen=True)
class CaptureSink:
    """Declared capture sphere, in Schwarzschild radii."""

    capture_radius_rs: float
    rs_units: float = 1.0  # scene/sim units per Schwarzschild radius

    def __post_init__(self) -> None:
        if self.capture_radius_rs <= 0 or self.rs_units <= 0:
            raise ValueError("capture radius and rs_units must be positive")

    @property
    def capture_radius(self) -> float:
        return self.capture_radius_rs * self.rs_units

    @property
    def declaration(self) -> str:
        if abs(self.capture_radius_rs - 1.0) < 1e-9:
            kind = "the horizon itself"
        elif abs(self.capture_radius_rs - SHADOW_RADIUS_RS) < 0.01:
            kind = "the relativistic capture cross-section (shadow radius)"
        else:
            kind = "a declared capture sphere"
        return (f"capture_radius_rs = {self.capture_radius_rs:.3f} "
                f"({kind})")

    def apply(self, times: np.ndarray, positions: np.ndarray,
              center: np.ndarray | None = None) -> CaptureResult:
        """Apply the sink to trajectories of shape (frames, n, 3).

        ``center`` is the black-hole position per frame, shape
        (frames, 3), or a fixed (3,) point; default the origin.
        Positions are in the same units as ``rs_units``.
        """
        t = np.asarray(times, dtype=np.float64)
        pos = np.asarray(positions, dtype=np.float64)
        if pos.ndim != 3 or pos.shape[2] != 3 or pos.shape[0] != len(t):
            raise ValueError("positions must be (frames, n, 3) matching times")
        frames, n, _ = pos.shape
        if center is None:
            ctr = np.zeros((frames, 3))
        else:
            ctr = np.asarray(center, dtype=np.float64)
            if ctr.shape == (3,):
                ctr = np.broadcast_to(ctr, (frames, 3)).copy()
            elif ctr.shape != (frames, 3):
                raise ValueError("center must be (3,) or (frames, 3)")
        rel = pos - ctr[:, None, :]
        radius = np.linalg.norm(rel, axis=2)
        r_cap = self.capture_radius

        capture_time = np.full(n, np.nan)
        capture_frame = np.full(n, -1, dtype=int)
        frozen = pos.copy()
        visible = np.ones((frames, n), dtype=bool)
        for i in range(n):
            inside = np.nonzero(radius[:, i] <= r_cap)[0]
            if len(inside) == 0:
                continue
            f = int(inside[0])
            capture_frame[i] = f
            if f == 0:
                capture_time[i] = float(t[0])
                cross_rel = rel[0, i]
            else:
                r0, r1 = radius[f - 1, i], radius[f, i]
                frac = 0.0 if r0 == r1 else (r0 - r_cap) / (r0 - r1)
                frac = min(max(frac, 0.0), 1.0)
                capture_time[i] = float(t[f - 1] + frac * (t[f] - t[f - 1]))
                cross_rel = rel[f - 1, i] + frac * (rel[f, i] - rel[f - 1, i])
            # Freeze exactly on the capture sphere along the crossing
            # direction, then hide from the next frame on.
            norm = float(np.linalg.norm(cross_rel))
            direction = cross_rel / norm if norm > 0 else np.array([1.0, 0, 0])
            frozen[f, i] = ctr[f] + direction * r_cap
            if f + 1 < frames:
                frozen[f + 1:, i] = frozen[f, i]
                visible[f + 1:, i] = False
        swallowed = np.array([
            int(np.sum((capture_frame >= 0) & (capture_frame <= f)))
            for f in range(frames)], dtype=int)
        result = CaptureResult(
            swallowed_count=swallowed,
            survived_count=n - swallowed,
            capture_time=capture_time,
            capture_frame=capture_frame,
            frozen_pos=frozen,
            visible=visible,
        )
        result.check_conservation()
        return result


def simulate_capture_ensemble(
    n: int = 1000,
    seed: int = 618,
    capture_radius_rs: float = SHADOW_RADIUS_RS,
    frames: int = 240,
    duration: float = 220.0,
    start_radius_rs: float = 45.0,
    speed_min_c: float = 0.30,
    speed_max_c: float = 0.60,
    impact_param_max_rs: float = 9.0,
) -> dict:
    """Seeded pulsar swarm thrown at a black hole, in r_s units.

    Newtonian test particles around a point mass with mu = c^2 r_s/2
    (c = 1, r_s = 1, so mu = 0.5), captured by the declared sink.
    This is a declared model, not a geodesic integration: the sink
    radius carries the relativistic capture cross-section, and the
    film SCRIPT must say so. Starts are staggered on a shell so the
    counters climb through the film instead of jumping at frame 0.
    Returns trajectories plus the CaptureResult and final counters.
    """
    if n < 1 or frames < 2:
        raise ValueError("need n >= 1 and frames >= 2")
    rng = np.random.default_rng(seed)
    mu = 0.5
    dirs = rng.normal(size=(n, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    pos = dirs * start_radius_rs
    # Tangential direction per particle for the impact parameter.
    helper = np.where(np.abs(dirs[:, 2:3]) > 0.9,
                      np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]))
    tang = np.cross(helper, dirs)
    tang /= np.linalg.norm(tang, axis=1, keepdims=True)
    impact = impact_param_max_rs * np.sqrt(rng.random(n))
    speed = rng.uniform(speed_min_c, speed_max_c, size=n)
    vel = (-speed[:, None] * dirs
           + (speed * impact / start_radius_rs)[:, None] * tang)
    # Stagger: hold each particle at its start until its release time
    # by integrating only released, uncaptured particles each step.
    release = rng.uniform(0.0, 0.25 * duration, size=n)
    times = np.linspace(0.0, duration, frames)
    traj = np.empty((frames, n, 3))
    vel_traj = np.empty((frames, n, 3))
    sink = CaptureSink(capture_radius_rs=capture_radius_rs, rs_units=1.0)
    captured = np.zeros(n, dtype=bool)
    substeps = 16
    for f in range(frames):
        traj[f] = pos
        vel_traj[f] = vel
        if f == frames - 1:
            break
        dt_frame = float(times[f + 1] - times[f])
        for s in range(substeps):
            t_now = times[f] + dt_frame * s / substeps
            active = (release <= t_now) & ~captured
            if not np.any(active):
                continue
            dt = dt_frame / substeps
            r = np.linalg.norm(pos, axis=1)
            acc = -mu * pos / np.maximum(r, 1e-9)[:, None] ** 3
            vel[active] += 0.5 * dt * acc[active]
            pos[active] += dt * vel[active]
            r = np.linalg.norm(pos, axis=1)
            acc = -mu * pos / np.maximum(r, 1e-9)[:, None] ** 3
            vel[active] += 0.5 * dt * acc[active]
            captured |= np.linalg.norm(pos, axis=1) <= sink.capture_radius
    result = sink.apply(times, traj)
    return {
        "times": times,
        "positions": traj,
        "velocities": vel_traj,
        "capture": result,
        "sink": sink,
        "seed": seed,
        "swallowed_final": int(result.swallowed_count[-1]),
        "survived_final": int(result.survived_count[-1]),
    }
