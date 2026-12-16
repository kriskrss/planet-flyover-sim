"""Unit tests for the uranus_daylight bake's pure helpers (sim_core/uranus_daylight.py)."""

from __future__ import annotations

import numpy as np

from sim_core.orientation import axial_tilt_deg, pole_vector, sidereal_period_days
from sim_core.uranus_daylight import pole_dir_ecl, pole_state_days, stamp_t_sec
from sim_core.seasons import ecliptic_rotate

# The film's start: the equinox of 27 January 1966, solved from DE421
# plus the IAU pole (see the probe: subsolar latitude 0.00 degrees).
START_JD = 2439152.7059
# The film's end: the equinox of 1 February 2050.
END_JD = 2469839.2154
ORBIT_PERIOD_DAYS = 30686.5094
# Middle equinox: 7 December 2007.
EQ_MID_JD = 2454441.6835
# Southern solstice: 28 September 1985. Northern solstice: 11 April 2030.
SOL_SOUTH_JD = 2446336.9354
SOL_NORTH_JD = 2462602.7142


def test_axial_tilt_is_97_77_degrees() -> None:
    tilt = axial_tilt_deg("Uranus", START_JD)
    assert abs(tilt - 97.77) < 0.05


def test_sidereal_spin_is_17h14m_retrograde() -> None:
    p = sidereal_period_days("Uranus")
    assert p < 0.0
    assert abs(abs(p) * 24.0 - 17.24) < 0.01


def test_pole_is_fixed_in_space() -> None:
    p0 = pole_dir_ecl(START_JD)
    p1 = pole_dir_ecl(START_JD + ORBIT_PERIOD_DAYS)
    assert float(np.dot(p0, p1)) > 0.999999
    assert abs(float(np.linalg.norm(p0)) - 1.0) < 1e-9


def test_pole_lies_near_the_orbit_plane() -> None:
    # The spin vector is 97.77 deg from the ecliptic north, and the
    # spin vector is the negative of the IAU pole for a retrograde
    # rotator, so the pole itself sits 180 - 97.77 = 82.23 deg from
    # ecliptic north: 7.77 deg out of the orbit plane.
    p = pole_dir_ecl(START_JD)
    assert abs(abs(float(p[2])) - np.cos(np.radians(82.23))) < 0.01


def test_pole_state_days_counts_from_the_last_equinox() -> None:
    crossings = np.array([START_JD, EQ_MID_JD, END_JD])
    dirs = np.array([-1, 1, -1])
    # Just after the opening equinox the north pole is in darkness.
    north, days = pole_state_days(crossings, dirs, np.array([START_JD + 100.0]))
    assert bool(north[0]) is False
    assert abs(float(days[0]) - 100.0) < 1e-9
    # Just after the middle equinox the north pole is in daylight,
    # counted from that equinox.
    north, days = pole_state_days(crossings, dirs, np.array([EQ_MID_JD + 500.0]))
    assert bool(north[0]) is True
    assert abs(float(days[0]) - 500.0) < 1e-9
    # At the opening equinox itself the counter reads zero.
    north, days = pole_state_days(crossings, dirs, np.array([START_JD]))
    assert abs(float(days[0])) < 1e-9


def test_orbit_period_is_84_years() -> None:
    assert abs((END_JD - START_JD) - ORBIT_PERIOD_DAYS) < 0.01
    assert abs(ORBIT_PERIOD_DAYS / 365.25 - 84.02) < 0.01


def test_stamp_times() -> None:
    days_per_sec = ORBIT_PERIOD_DAYS / 30.0
    assert abs(stamp_t_sec(SOL_SOUTH_JD - START_JD, days_per_sec) - 7.02) < 0.05
    assert abs(stamp_t_sec(EQ_MID_JD - START_JD, days_per_sec) - 14.95) < 0.05
    assert abs(stamp_t_sec(SOL_NORTH_JD - START_JD, days_per_sec) - 22.93) < 0.05
    assert abs(stamp_t_sec(ORBIT_PERIOD_DAYS, days_per_sec) - 30.0) < 1e-9


def test_pole_daylight_spans_are_about_42_years() -> None:
    south_years = (EQ_MID_JD - START_JD) / 365.25
    north_years = (END_JD - EQ_MID_JD) / 365.25
    assert abs(south_years - 41.86) < 0.05
    assert abs(north_years - 42.16) < 0.05


def test_ecliptic_pole_matches_icrf_pole_rotated() -> None:
    expect = ecliptic_rotate(pole_vector("Uranus", START_JD))
    got = pole_dir_ecl(START_JD)
    assert float(np.dot(expect, got)) > 0.999999
