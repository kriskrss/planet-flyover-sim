"""Unit tests for the Mars retrograde statistics and marker geometry."""

from __future__ import annotations

import numpy as np

from sim_core.retrograde import (
    apparent_marker_scene,
    ecliptic_lonlat,
    format_jd_date,
    retrograde_stats,
)

TWO_PI = 2.0 * np.pi
STEP_DAYS = 0.5


def _two_planet_system(
    years: float = 2.74,
    mars_period_yr: float = 1.874,
    mars_radius_au: float = 1.52,
    step_days: float = STEP_DAYS,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthetic Earth and Mars on coplanar circles, opposition at day 100.

    Earth runs on a 1 AU circle with a one-year period. Mars runs on a
    1.52 AU circle. The phase is set so the two planets share a
    heliocentric longitude (opposition, for circular coplanar orbits)
    100 days into the span, and again one synodic period later.
    """
    n = int(round(years * 365.25 / step_days)) + 1
    t = np.arange(n) * (step_days / 365.25)
    zeros = np.zeros(n)
    earth = np.stack([np.cos(TWO_PI * t), np.sin(TWO_PI * t), zeros], axis=1)
    opp_t_yr = 100.0 / 365.25
    phase = TWO_PI * (1.0 - 1.0 / mars_period_yr) * opp_t_yr
    mphi = TWO_PI * t / mars_period_yr + phase
    mars = mars_radius_au * np.stack([np.cos(mphi), np.sin(mphi), zeros], axis=1)
    return earth, mars


def test_synthetic_retrograde_events() -> None:
    earth, mars = _two_planet_system()
    stats = retrograde_stats(earth, mars, sample_step_days=STEP_DAYS)
    assert len(stats["station_days"]) == 4
    assert len(stats["opposition_days"]) == 2
    # Circular-orbit synodic period: 1 / (1 - 1/1.874) yr = 783 days.
    assert 775.0 < stats["synodic_days"] < 792.0
    assert abs(stats["opposition_days"][0] - 100.0) < 2.0
    s1, s2 = stats["marked_station_days"]
    assert 55.0 < (s2 - s1) < 105.0
    assert s1 < stats["opposition_days"][1] < s2


def test_true_view_never_reverses() -> None:
    earth, mars = _two_planet_system()
    stats = retrograde_stats(earth, mars, sample_step_days=STEP_DAYS)
    assert stats["mars_helio_reversals"] == 0
    assert stats["earth_helio_reversals"] == 0
    backward = stats["backward_samples"]
    assert not backward[0]
    s1, s2 = stats["marked_station_days"]
    mid = int(round(0.5 * (s1 + s2) / STEP_DAYS))
    assert backward[mid]


def test_marker_on_band_and_collinear() -> None:
    earth, mars = _two_planet_system(years=0.5)
    upp = 11.0
    band = 30.0
    marker = apparent_marker_scene(earth * upp, mars * upp, band)
    radii = np.linalg.norm(marker, axis=1)
    assert np.allclose(radii, band, atol=1e-9)
    rel = mars - earth
    mk = marker - earth * upp
    cross = np.cross(rel, mk / upp)
    assert np.allclose(cross, 0.0, atol=1e-9)
    # The marker sits past Mars on the same sight line.
    s = np.linalg.norm(mk, axis=1)
    assert np.all(s > np.linalg.norm(rel, axis=1) * upp)


def test_ecliptic_lonlat_known_vectors() -> None:
    eps = np.radians(23.4392911)
    # Ecliptic longitude 30 degrees, latitude 0, expressed in the
    # DE421 (equatorial) frame: rotate by +obliquity about the x-axis.
    v_ecl = np.array([np.cos(np.radians(30.0)), np.sin(np.radians(30.0)), 0.0])
    rot = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, np.cos(eps), -np.sin(eps)],
            [0.0, np.sin(eps), np.cos(eps)],
        ]
    )
    v_eq = rot @ v_ecl
    lon, lat = ecliptic_lonlat(np.stack([v_eq, v_eq]))
    assert abs(lon[0] - 30.0) < 1e-9
    assert abs(lat[0]) < 1e-9
    # The ecliptic north pole in equatorial coordinates.
    pole_eq = rot @ np.array([0.0, 0.0, 1.0])
    lon2, lat2 = ecliptic_lonlat(np.stack([pole_eq, pole_eq]))
    assert abs(lat2[0] - 90.0) < 1e-9


def test_format_jd_date() -> None:
    assert format_jd_date(2460646.5) == "02 DEC 2024"
    assert format_jd_date(2461416.04) == "10 JAN 2027"
    assert format_jd_date(2461497.10) == "01 APR 2027"
