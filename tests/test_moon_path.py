"""Unit tests for the Moon path loop, wave and pull-ratio statistics."""

from __future__ import annotations

import numpy as np

from sim_core.moon_path import count_path_self_intersections, moon_path_stats

M_SUN = 1.0
M_EARTH = 1.0 / 332946.0487
TWO_PI = 2.0 * np.pi


def _epicycle(
    years: float = 3.0,
    moon_radius_au: float = 0.00257,
    moon_rate_per_yr: float = 13.37,
    step_days: float = 0.25,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Synthetic Sun-Earth-Moon: Earth on a 1 AU circle, Moon circling Earth."""
    n = int(round(years * 365.25 / step_days)) + 1
    t = np.arange(n) * (step_days / 365.25)
    zeros = np.zeros(n)
    earth = np.stack([np.cos(TWO_PI * t), np.sin(TWO_PI * t), zeros], axis=1)
    phase = TWO_PI * moon_rate_per_yr * t
    offset = moon_radius_au * np.stack([np.cos(phase), np.sin(phase), zeros], axis=1)
    moon = earth + offset
    sun = np.zeros((n, 3))
    return moon, earth, sun


def test_true_scale_path_has_no_loops_and_no_outward_bends() -> None:
    moon, earth, sun = _epicycle()
    stats = moon_path_stats(moon, earth, sun, M_SUN, M_EARTH)
    assert stats["self_intersections"] == 0
    assert stats["longitude_reversals"] == 0
    assert stats["loops_found"] == 0
    assert stats["outward_bend_count"] == 0
    assert stats["min_sunward_d2_au"] > 0.0
    # Over a 3-year span the path re-traces almost the same ring each
    # year with the wave phase shifted, so later years do cross
    # earlier years' rings. Those crossings are revisits, not loops,
    # and are counted separately.
    assert stats["self_intersections_full_span"] >= 1


def test_waves_count_completed_moon_orbits() -> None:
    moon, earth, sun = _epicycle()
    stats = moon_path_stats(moon, earth, sun, M_SUN, M_EARTH)
    # 13.37 orbits per year over 3 years is 40.11, so 40 complete.
    assert stats["waves_total"] == 40
    assert int(stats["waves_cum"][-1]) == 40
    assert np.all(np.diff(stats["waves_cum"]) >= 0)


def test_pull_ratio_matches_known_geometry() -> None:
    moon, earth, sun = _epicycle()
    stats = moon_path_stats(moon, earth, sun, M_SUN, M_EARTH)
    # (M_sun / M_earth) * (d_earth / d_sun)^2 with d_earth = 0.00257 AU
    # and d_sun near 1 AU gives about 2.2.
    assert 2.1 < stats["pull_ratio_mean"] < 2.3


def test_fast_wide_epicycle_loops() -> None:
    # A Moon on a 0.1 AU offset circling 20 times a year moves faster
    # than the Earth's orbital travel, so its heliocentric longitude
    # runs backwards once per circle and the path loops.
    moon, earth, sun = _epicycle(
        years=1.0, moon_radius_au=0.1, moon_rate_per_yr=20.0
    )
    stats = moon_path_stats(moon, earth, sun, M_SUN, M_EARTH)
    assert stats["longitude_reversals"] >= 1
    assert stats["loops_found"] >= 1


def test_self_intersection_counter_on_known_paths() -> None:
    # Bowtie: segments 0 and 2 cross once at (1, 1).
    bowtie = np.array([[0.0, 0.0], [2.0, 2.0], [2.0, 0.0], [0.0, 2.0]])
    assert count_path_self_intersections(bowtie) == 1
    # The crossing pair is 2 segments apart: a window of 2 sees it,
    # a window of 1 does not.
    assert count_path_self_intersections(bowtie, max_separation=2) == 1
    assert count_path_self_intersections(bowtie, max_separation=1) == 0
    # Square: no non-adjacent crossings.
    square = np.array([[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0]])
    assert count_path_self_intersections(square) == 0
    # Plain circle: no crossings.
    t = np.linspace(0.0, TWO_PI, 721)
    circle = np.stack([np.cos(t), np.sin(t)], axis=1)
    assert count_path_self_intersections(circle) == 0
