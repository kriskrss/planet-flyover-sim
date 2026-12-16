"""Unit tests for the north-star precession model and its bake measures."""

from __future__ import annotations

import numpy as np

from sim_core.precession import (
    OBLIQUITY_DEG,
    PERIOD_YR,
    closest_approach,
    eq_from_ra_dec,
    format_year,
    pole_direction_eq,
    precession_stats,
    separations_deg,
)

THUBAN = (211.09722, 64.37583)
POLARIS = (37.95454, 89.26411)
VEGA = (279.23473, 38.78369)


def test_pole_at_j2000_is_the_celestial_pole() -> None:
    pole = pole_direction_eq(np.array([2000.0]))[0]
    assert np.allclose(pole, [0.0, 0.0, 1.0], atol=1e-12)


def test_pole_stays_on_its_circle() -> None:
    years = np.linspace(-3000.0, 14000.0, 401)
    pole = pole_direction_eq(years)
    assert np.allclose(np.linalg.norm(pole, axis=1), 1.0, atol=1e-12)
    eps = np.radians(OBLIQUITY_DEG)
    nep = np.array([0.0, -np.sin(eps), np.cos(eps)])
    # The angle between the pole and the ecliptic pole never changes:
    # it is the obliquity itself, by construction of the model.
    dots = pole @ nep
    assert np.allclose(np.degrees(np.arccos(np.clip(dots, -1, 1))), OBLIQUITY_DEG, atol=1e-9)


def test_period_closes_the_circle() -> None:
    years = np.array([2000.0, 2000.0 + PERIOD_YR])
    pole = pole_direction_eq(years)
    assert np.allclose(pole[0], pole[1], atol=1e-9)
    assert 25700.0 < PERIOD_YR < 25850.0


def test_closest_approaches_match_the_published_eras() -> None:
    years = np.arange(-2999.0, 14000.0, 0.25)
    dirs = [eq_from_ra_dec(*c) for c in (THUBAN, POLARIS, VEGA)]
    stats = precession_stats(dirs, years)
    thuban, polaris, vega = stats
    # Thuban held the pole in the third millennium BCE, within a
    # quarter degree in this uniform model.
    assert -2900.0 < thuban["closest_year"] < -2750.0
    assert thuban["closest_sep_deg"] < 0.30
    # Polaris is closest early in the 22nd century, near half a degree.
    assert 2050.0 < polaris["closest_year"] < 2150.0
    assert 0.40 < polaris["closest_sep_deg"] < 0.52
    # Vega returns as the pole star near 13,700 CE, about five degrees out.
    assert 13600.0 < vega["closest_year"] < 14000.0
    assert 4.6 < vega["closest_sep_deg"] < 5.1
    # Windows are ordered and each holds its own closest year.
    for s in stats:
        assert s["window_start_yr"] < s["closest_year"] < s["window_end_yr"]


def test_todays_separation_from_polaris() -> None:
    pole = pole_direction_eq(np.array([2026.0]))
    sep = separations_deg(pole, eq_from_ra_dec(*POLARIS))[0]
    assert 0.55 < sep < 0.70


def test_closest_approach_refines_between_samples() -> None:
    years = np.arange(0.0, 10.0, 0.5)
    seps = (years - 3.3) ** 2 + 1.0
    year, sep = closest_approach(years, seps)
    assert abs(year - 3.3) < 0.05
    assert abs(sep - 1.0) < 0.01


def test_format_year() -> None:
    assert format_year(-2829.0) == "2,830 BCE"
    assert format_year(0.0) == "1 BCE"
    assert format_year(1.0) == "1 CE"
    assert format_year(2102.4) == "2,102 CE"
    assert format_year(13789.3) == "13,789 CE"
