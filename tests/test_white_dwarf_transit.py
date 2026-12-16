"""Unit tests for the white dwarf transit geometry and statistics."""

from __future__ import annotations

import math

import numpy as np

from sim_core.kepler_orbit import propagate_kepler
from sim_core.white_dwarf_transit import (
    coverage_series,
    disc_overlap_fraction,
    transit_stats,
)

# The published WD 1856+534 set (Vanderburg et al. 2020), as declared
# in the film spec: star radius 0.01310 solar radii, planet radius
# 10.4 Earth radii, period 1.407939217 days, axis 0.0204 AU, central
# mass 0.518 solar masses.
R_SUN_KM = 695700.0
R_EARTH_KM = 6371.0
STAR_R_KM = 0.01310 * R_SUN_KM
PLANET_R_KM = 10.4 * R_EARTH_KM
PERIOD_DAYS = 1.407939217
PERIOD_YR = PERIOD_DAYS / 365.25
A_AU = 0.0204
MASS_MSUN = 0.518


def test_radius_ratio_from_published_radii() -> None:
    ratio = PLANET_R_KM / STAR_R_KM
    assert abs(ratio - 7.27) < 0.01
    assert abs(STAR_R_KM / R_EARTH_KM - 1.43) < 0.01


def test_overlap_fraction_cases() -> None:
    r, big = STAR_R_KM, PLANET_R_KM
    assert disc_overlap_fraction(0.0, r, big) == 1.0
    assert disc_overlap_fraction(big - r, r, big) == 1.0
    assert disc_overlap_fraction(big + r, r, big) == 0.0
    assert disc_overlap_fraction(3.0 * big, r, big) == 0.0
    mid = disc_overlap_fraction(big, r, big)
    assert 0.25 < mid < 0.75
    ds = np.linspace(0.0, big + r, 25)
    fracs = [disc_overlap_fraction(float(d), r, big) for d in ds]
    assert all(fracs[i] >= fracs[i + 1] - 1e-12 for i in range(len(fracs) - 1))


def test_coverage_series_front_and_back() -> None:
    # One orbit sampled coarsely: front centre (0, -a) covers whole,
    # back centre (0, +a) covers nothing.
    pos = np.array(
        [
            [0.0, -A_AU, 0.0],
            [0.0, A_AU, 0.0],
            [A_AU, 0.0, 0.0],
        ]
    )
    cov = coverage_series(pos, STAR_R_KM, PLANET_R_KM)
    assert cov[0] == 1.0
    assert cov[1] == 0.0
    assert cov[2] == 0.0


def test_transit_stats_on_published_orbit() -> None:
    step_yr = (5.0 / 86400.0) / 365.25
    n = int(np.ceil(2.0 * PERIOD_YR / step_yr)) + 1
    dense_t = np.arange(n, dtype=np.float64) * step_yr
    dense = propagate_kepler(
        semi_major_au=A_AU,
        eccentricity=0.0,
        period_yr=PERIOD_YR,
        central_mass_msun=MASS_MSUN,
        t_yr=dense_t,
    )
    stats = transit_stats(
        dense, star_radius_km=STAR_R_KM, planet_radius_km=PLANET_R_KM
    )
    assert stats["max_coverage_frac"] == 1.0
    assert stats["transit_count"] == 2
    full_min = stats["full_transit_sec_mean"] / 60.0
    total_min = stats["total_coverage_sec_mean"] / 60.0
    assert 15.0 < full_min < 17.0
    assert 11.0 < total_min < 13.0
    assert abs(stats["vis_viva_speed_kms_mean"] - 150.1) < 1.0
    assert stats["energy_drift_max"] < 1e-9
    assert stats["angmom_drift_max"] < 1e-9


def test_implied_mass_from_period_and_axis() -> None:
    from sim_core.constants import G_AU_YR_MSUN

    implied = (A_AU**3 / PERIOD_YR**2) * (4.0 * math.pi * math.pi / G_AU_YR_MSUN)
    # The published period and axis imply more mass than the
    # published 0.518 plus or minus 0.055 solar masses only just
    # allows; the bake records the figure rather than hiding it.
    assert abs(implied - 0.572) < 0.005
