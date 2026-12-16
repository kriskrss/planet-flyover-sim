"""Unit tests for the barycenter day-by-day statistics."""

from __future__ import annotations

import numpy as np

from sim_core.barycenter import RADII_PER_AU, barycenter_stats


def _two_body(sun_x_au: list[float]) -> tuple[np.ndarray, np.ndarray]:
    """Sun plus one 0.001 Msun planet, placed so the barycenter is the origin."""
    m_sun, m_planet = 1.0, 0.001
    pos = np.zeros((len(sun_x_au), 2, 3), dtype=np.float64)
    pos[:, 0, 0] = sun_x_au
    pos[:, 1, 0] = -(m_sun / m_planet) * np.asarray(sun_x_au, dtype=np.float64)
    return pos, np.array([m_sun, m_planet])


def test_barycenter_stats_distances_and_shares() -> None:
    # Sun centre offsets 0.001, 0.006, 0.010 AU from the barycenter:
    # 0.215, 1.290, and 2.150 solar radii. Day 0 inside, days 1 and 2 outside.
    pos, masses = _two_body([0.001, 0.006, 0.010])
    stats = barycenter_stats(pos, masses)
    np.testing.assert_allclose(stats["barycenter_au"], 0.0, atol=1e-12)
    np.testing.assert_allclose(
        stats["dist_radii"],
        np.array([0.001, 0.006, 0.010]) * RADII_PER_AU,
        rtol=1e-9,
    )
    assert stats["outside"].tolist() == [False, True, True]
    np.testing.assert_allclose(
        stats["share_outside_running_pct"], [0.0, 50.0, 200.0 / 3.0]
    )
    assert stats["days_outside"] == 2
    assert abs(stats["share_outside_final_pct"] - 200.0 / 3.0) < 1e-9
    assert abs(stats["max_dist_radii"] - 0.010 * RADII_PER_AU) < 1e-9
    assert stats["max_index"] == 2


def test_barycenter_exactly_at_surface_is_inside() -> None:
    # A distance of exactly 1.0 solar radii is not outside: the rule is
    # strictly greater than one radius.
    one_radius_au = 1.0 / RADII_PER_AU
    pos, masses = _two_body([one_radius_au])
    stats = barycenter_stats(pos, masses)
    np.testing.assert_allclose(stats["dist_radii"], [1.0], rtol=1e-9)
    assert stats["outside"].tolist() == [False]
    assert stats["days_outside"] == 0


def test_all_bodies_at_origin_gives_zero_distance() -> None:
    pos = np.zeros((4, 3, 3), dtype=np.float64)
    stats = barycenter_stats(pos, np.array([1.0, 0.001, 0.000003]))
    np.testing.assert_allclose(stats["dist_radii"], 0.0)
    np.testing.assert_allclose(stats["share_outside_running_pct"], 0.0)
    assert stats["days_outside"] == 0
