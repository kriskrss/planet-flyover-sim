"""Unit tests for the Betelgeuse companion orbit geometry."""

from __future__ import annotations

import math

import numpy as np

from sim_core.betelgeuse_companion import companion_stats, rotate_to_behind_start
from sim_core.kepler_orbit import propagate_kepler

# The published set used in the film spec: period 2,110 days
# (MacLeod et al. 2025), orbit at 2.3 stellar radii, Betelgeuse
# radius about 700 Suns (NSF NOIRLab).
PERIOD_DAYS = 2110.0
PERIOD_YR = PERIOD_DAYS / 365.25
R_SUN_AU = 695700.0 / 149597870.7
STAR_RADIUS_AU = 700.0 * R_SUN_AU
A_AU = 2.3 * STAR_RADIUS_AU
IMPLIED_MASS = A_AU**3 / PERIOD_YR**2


def _orbit(n_frames: int = 900):
    t_yr = np.arange(n_frames) / 30.0 * (PERIOD_YR / 30.0)
    frame = propagate_kepler(
        semi_major_au=A_AU,
        eccentricity=0.0,
        period_yr=PERIOD_YR,
        central_mass_msun=IMPLIED_MASS,
        t_yr=t_yr,
    )
    pos, vel = rotate_to_behind_start(frame["pos_au"], frame["vel_au_yr"])
    return frame, pos, vel, t_yr * 365.25


def test_separation_and_surface_gap() -> None:
    assert abs(STAR_RADIUS_AU - 3.26) < 0.01
    assert abs(A_AU - 7.49) < 0.01
    # About 4 AU above the surface, inside the atmosphere.
    assert abs((A_AU - STAR_RADIUS_AU) - 4.23) < 0.01


def test_starts_behind_and_crosses_in_front_at_half_period() -> None:
    frame, pos, vel, days = _orbit()
    # Frame 0 sits directly behind the star on the far side (+y).
    assert abs(pos[0, 0]) < 1e-9
    assert abs(pos[0, 1] - A_AU) < 1e-9
    stats = companion_stats(
        pos,
        vel,
        days,
        semi_major_au=A_AU,
        period_days=PERIOD_DAYS,
        mu=float(frame["mu"]),
    )
    assert abs(stats["front_crossing_day"] - PERIOD_DAYS / 2.0) < 3.0
    assert abs(stats["front_crossing_frac"] - 0.5) < 0.01
    assert stats["energy_drift_max"] < 1e-9
    assert stats["angmom_drift_max"] < 1e-9


def test_one_orbit_returns_to_start() -> None:
    t_yr = np.array([0.0, PERIOD_YR])
    frame = propagate_kepler(
        semi_major_au=A_AU,
        eccentricity=0.0,
        period_yr=PERIOD_YR,
        central_mass_msun=IMPLIED_MASS,
        t_yr=t_yr,
    )
    pos, _vel = rotate_to_behind_start(frame["pos_au"], frame["vel_au_yr"])
    assert np.allclose(pos[0], pos[1], atol=1e-9)
    # Circular speed from the period and separation.
    speed = 2.0 * math.pi * A_AU / PERIOD_YR
    assert abs(float(frame["speed_kms"][0]) - speed * 4.74047) < 0.1
