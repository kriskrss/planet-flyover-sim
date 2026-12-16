"""Unit tests for the black hole swap orbit statistics."""

from __future__ import annotations

import math

import numpy as np

from sim_core.black_hole_swap import orbit_swap_stats, schwarzschild_radius_km
from sim_core.constants import DAYS_PER_JULIAN_YR, G_AU_YR_MSUN

EARTH_MASS_MSUN = 1.0 / 332946.0487


def _circular_orbit(
    n_days: int, radius_au: float, period_days: float, phase: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    """Analytic circular orbit states in the equatorial plane."""
    t = np.arange(n_days, dtype=np.float64)
    theta = phase + 2.0 * math.pi * t / period_days
    pos = np.stack(
        [radius_au * np.cos(theta), radius_au * np.sin(theta), np.zeros(n_days)],
        axis=-1,
    )
    speed = 2.0 * math.pi * radius_au / (period_days / DAYS_PER_JULIAN_YR)
    vel = np.stack(
        [-speed * np.sin(theta), speed * np.cos(theta), np.zeros(n_days)],
        axis=-1,
    )
    return pos, vel


def test_schwarzschild_radius_for_one_solar_mass() -> None:
    rs = schwarzschild_radius_km(1.0)
    assert abs(rs - 2.95) < 0.02


def test_unchanged_orbit_measures_equal_and_uncounted() -> None:
    n_days = 2923
    swap_idx = n_days // 2
    pos, vel = _circular_orbit(n_days, 1.0, DAYS_PER_JULIAN_YR)
    # Match the circular speed to the integrator's gravitational
    # constant so the osculating axis lands on 1 AU.
    speed = math.sqrt(G_AU_YR_MSUN * (1.0 + EARTH_MASS_MSUN) / 1.0)
    theta = 2.0 * math.pi * np.arange(n_days) / DAYS_PER_JULIAN_YR
    vel = np.stack(
        [-speed * np.sin(theta), speed * np.cos(theta), np.zeros(n_days)], axis=-1
    )
    pos = pos[:, None, :]
    vel = vel[:, None, :]
    t_days = np.arange(n_days, dtype=np.float64)
    stats = orbit_swap_stats(
        t_days, pos, vel, np.array([EARTH_MASS_MSUN]), ["Earth"], swap_idx
    )
    earth = stats["per_planet"]["Earth"]
    assert abs(earth["a_before_au"] - 1.0) < 1e-3
    assert abs(earth["a_after_au"] - 1.0) < 1e-3
    assert abs(earth["period_before_days"] - DAYS_PER_JULIAN_YR) < 1.0
    assert abs(earth["period_after_days"] - DAYS_PER_JULIAN_YR) < 1.0
    assert abs(earth["sweep_period_before_days"] - DAYS_PER_JULIAN_YR) < 1.0
    assert abs(earth["sweep_period_after_days"] - DAYS_PER_JULIAN_YR) < 1.0
    assert earth["changed"] is False
    assert stats["changed_count"] == 0


def test_stepped_orbit_is_counted_as_changed() -> None:
    n_days = 2923
    swap_idx = n_days // 2
    pos_e, vel_e = _circular_orbit(n_days, 1.0, DAYS_PER_JULIAN_YR)
    speed_e = math.sqrt(G_AU_YR_MSUN * (1.0 + EARTH_MASS_MSUN))
    theta_e = 2.0 * math.pi * np.arange(n_days) / DAYS_PER_JULIAN_YR
    vel_e = np.stack(
        [-speed_e * np.sin(theta_e), speed_e * np.cos(theta_e), np.zeros(n_days)],
        axis=-1,
    )
    # Second planet: a clean circular orbit at 1.5 AU before the
    # swap, and a clean circular orbit at 1.7 AU after it.
    pos_m = np.zeros((n_days, 3), dtype=np.float64)
    vel_m = np.zeros((n_days, 3), dtype=np.float64)
    for sl, radius in ((slice(0, swap_idx), 1.5), (slice(swap_idx, None), 1.7)):
        m = sl.stop - sl.start if sl.stop is not None else n_days - sl.start
        idx = np.arange(sl.start, sl.start + m, dtype=np.float64)
        period = DAYS_PER_JULIAN_YR * radius**1.5
        theta = 2.0 * math.pi * idx / period
        speed = math.sqrt(G_AU_YR_MSUN * (1.0 + EARTH_MASS_MSUN) / radius)
        pos_m[sl] = np.stack(
            [radius * np.cos(theta), radius * np.sin(theta), np.zeros(m)], axis=-1
        )
        vel_m[sl] = np.stack(
            [-speed * np.sin(theta), speed * np.cos(theta), np.zeros(m)], axis=-1
        )
    pos = np.stack([pos_e, pos_m], axis=1)
    vel = np.stack([vel_e, vel_m], axis=1)
    t_days = np.arange(n_days, dtype=np.float64)
    stats = orbit_swap_stats(
        t_days,
        pos,
        vel,
        np.array([EARTH_MASS_MSUN, EARTH_MASS_MSUN]),
        ["Earth", "Mars"],
        swap_idx,
    )
    assert stats["per_planet"]["Earth"]["changed"] is False
    assert stats["per_planet"]["Mars"]["changed"] is True
    assert stats["changed_count"] == 1
    mars = stats["per_planet"]["Mars"]
    assert abs(mars["a_before_au"] - 1.5) < 0.01
    assert abs(mars["a_after_au"] - 1.7) < 0.01
