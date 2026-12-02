"""Smooth Star Clock time-rate curves integrated per frame."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

# 8-point Gauss-Legendre nodes and weights on [-1, 1]
_GL_NODES, _GL_WEIGHTS = np.polynomial.legendre.leggauss(8)


def _eval_rate_segment(t: float, t0: float, t1: float, r0: float, r1: float) -> float:
    if t1 <= t0 or r0 == r1:
        return r0
    u = max(0.0, min(1.0, (t - t0) / (t1 - t0)))
    s = u * u * (3.0 - 2.0 * u)
    if r0 > 0.0 and r1 > 0.0:
        return float(np.exp(np.log(r0) + s * (np.log(r1) - np.log(r0))))
    return float(r0 + s * (r1 - r0))


def evaluate_rate(t: float, knots: list[tuple[float, float, str]]) -> tuple[float, str]:
    """Evaluate smooth instantaneous clock rate (yr/s) and label at time t (seconds)."""
    if t <= knots[0][0]:
        return knots[0][1], knots[0][2]
    for idx in range(len(knots) - 1):
        t0, r0, lbl0 = knots[idx]
        t1, r1, _ = knots[idx + 1]
        if t <= t1:
            return _eval_rate_segment(t, t0, t1, r0, r1), lbl0
    return knots[-1][1], knots[-1][2]


def _integrate_rate_interval(
    a: float,
    b: float,
    knots: list[tuple[float, float, str]],
) -> float:
    if b <= a:
        return 0.0
    # Split at any knot boundary strictly inside (a, b) for exact quadrature
    splits = [a]
    for t_k, _, _ in knots:
        if a < t_k < b:
            splits.append(t_k)
    splits.append(b)

    total = 0.0
    for seg_idx in range(len(splits) - 1):
        s0 = splits[seg_idx]
        s1 = splits[seg_idx + 1]
        half = 0.5 * (s1 - s0)
        mid = 0.5 * (s0 + s1)
        for node, weight in zip(_GL_NODES, _GL_WEIGHTS):
            t_eval = mid + half * float(node)
            rate, _ = evaluate_rate(t_eval, knots)
            total += float(weight) * rate * half
    return total


def build_time_curve(
    duration_sec: float,
    fps: int,
    start_yr: float,
    clock_schedule: Sequence[Any],
) -> dict[str, Any]:
    """Build exact per-frame simulated year timestamps and clock rates from a schedule."""
    if duration_sec <= 0.0:
        raise ValueError("duration_sec must be positive")
    if fps <= 0:
        raise ValueError("fps must be positive")
    if not clock_schedule:
        raise ValueError("clock_schedule cannot be empty")

    knots: list[tuple[float, float, str]] = []
    for item in clock_schedule:
        if isinstance(item, dict):
            knots.append(
                (float(item["t_sec"]), float(item["rate_yr_per_sec"]), str(item["label"]))
            )
        else:
            knots.append(
                (float(item.t_sec), float(item.rate_yr_per_sec), str(item.label))
            )

    for idx in range(len(knots) - 1):
        if knots[idx + 1][0] < knots[idx][0]:
            raise ValueError("clock_schedule t_sec must be non-decreasing")
    if knots[0][0] > 0.0:
        raise ValueError("clock_schedule must start at t_sec = 0.0")
    if knots[-1][0] + 1e-6 < duration_sec:
        raise ValueError("clock_schedule must cover the full duration_sec")

    num_frames = int(round(duration_sec * fps))
    t_sec = np.arange(num_frames, dtype=np.float64) / float(fps)
    t_yr = np.empty(num_frames, dtype=np.float64)
    rates = np.empty(num_frames, dtype=np.float64)
    labels: list[str] = []

    t_yr[0] = float(start_yr)
    r0, lbl0 = evaluate_rate(0.0, knots)
    rates[0] = r0
    labels.append(lbl0)

    for frame in range(1, num_frames):
        dt_yr = _integrate_rate_interval(float(t_sec[frame - 1]), float(t_sec[frame]), knots)
        t_yr[frame] = t_yr[frame - 1] + dt_yr
        r_f, lbl_f = evaluate_rate(float(t_sec[frame]), knots)
        rates[frame] = r_f
        labels.append(lbl_f)

    return {
        "frame": np.arange(num_frames, dtype=np.int64),
        "t_sec": t_sec,
        "t_yr": t_yr,
        "rate_yr_per_sec": rates,
        "clock_labels": labels,
    }
