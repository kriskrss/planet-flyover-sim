"""Unit tests for the venus_days bake's pure helpers (sim_core/venus_days.py)."""

from __future__ import annotations

import numpy as np

from sim_core.orientation import (
    sidereal_period_days,
    solar_day_days,
    spin_vector,
)
from sim_core.venus_days import (
    in_plane_sep_deg,
    meridian_dir_ecl,
    stamp_t_sec,
    subsolar_lon_at,
)
from sim_core.catalogues import JPLEphemeris
from sim_core.constants import default_data_dir

# The film's start: the solar noon of 3 September 2026, solved from
# DE421 plus the IAU prime-meridian rate (see the probe in the bake).
START_JD = 2461287.417279
SPIN_PERIOD_DAYS = 243.018484
ORBIT_PERIOD_DAYS = 224.6998


def test_sidereal_period_is_retrograde() -> None:
    p = sidereal_period_days("Venus")
    assert p < 0.0
    assert abs(abs(p) - SPIN_PERIOD_DAYS) < 0.01


def test_spin_vector_opposes_pole() -> None:
    from sim_core.orientation import pole_vector

    spin = spin_vector("Venus", START_JD)
    pole = pole_vector("Venus", START_JD)
    assert float(np.dot(spin, pole)) < -0.999


def test_solar_day_relation() -> None:
    mean_solar = abs(float(solar_day_days("Venus", ORBIT_PERIOD_DAYS)))
    expect = 1.0 / (1.0 / SPIN_PERIOD_DAYS + 1.0 / ORBIT_PERIOD_DAYS)
    assert abs(mean_solar - expect) < 1e-6
    assert abs(mean_solar - 116.75) < 0.01


def test_meridian_returns_after_one_spin() -> None:
    m0 = meridian_dir_ecl(np.array([START_JD]))[0]
    m1 = meridian_dir_ecl(np.array([START_JD + SPIN_PERIOD_DAYS]))[0]
    assert float(np.dot(m0, m1)) > 0.999999
    m_half = meridian_dir_ecl(np.array([START_JD + 0.5 * SPIN_PERIOD_DAYS]))[0]
    assert float(np.dot(m0, m_half)) < -0.999


def test_start_jd_is_solar_noon() -> None:
    jpl = JPLEphemeris(default_data_dir() / "de421.bsp")
    try:
        lon = subsolar_lon_at(jpl, START_JD)
    finally:
        jpl.close()
    assert abs(lon) < 0.01


def test_in_plane_sep_deg_wraps() -> None:
    a = np.array([1.0, 0.0, 0.0])
    b = np.array([np.cos(np.radians(350.0)), np.sin(np.radians(350.0)), 0.0])
    assert abs(float(in_plane_sep_deg(a, b)[()]) - 10.0) < 1e-9
    c = np.array([np.cos(np.radians(10.0)), np.sin(np.radians(10.0)), 0.0])
    assert abs(float(in_plane_sep_deg(a, c)[()]) - (-10.0)) < 1e-9


def test_stamp_times() -> None:
    days_per_sec = SPIN_PERIOD_DAYS / 30.0
    assert abs(stamp_t_sec(116.73, days_per_sec) - 14.41) < 0.01
    assert abs(stamp_t_sec(ORBIT_PERIOD_DAYS, days_per_sec) - 27.74) < 0.01
    assert abs(stamp_t_sec(SPIN_PERIOD_DAYS, days_per_sec) - 30.0) < 1e-9
