"""Unit tests for the nearest neighbour day-share statistics."""

from __future__ import annotations

import numpy as np

from sim_core.nearest_neighbor import nearest_stats

PLANETS = ["Mercury", "Venus", "Earth", "Mars"]


def _rel(distances: np.ndarray) -> np.ndarray:
    """Build Earth-relative positions from per-day distance rows."""
    n_days, n_planets = distances.shape
    rel = np.zeros((n_days, n_planets, 3), dtype=np.float64)
    for j in range(n_planets):
        rel[:, j, 0] = distances[:, j]
    return rel


def test_nearest_stats_counts_shares_and_means() -> None:
    # Mercury nearest on days 0 and 2, Venus on day 1, Mars never.
    dist = np.array(
        [
            [0.5, 0.9, 0.0, 1.4],
            [0.8, 0.4, 0.0, 1.1],
            [0.3, 0.7, 0.0, 1.9],
            [0.6, 0.6, 0.0, 0.9],
        ]
    )
    stats = nearest_stats(_rel(dist), PLANETS)
    # Day 3 ties Mercury and Venus at 0.6; argmin takes Mercury first.
    assert stats["nearest_idx"].tolist() == [0, 1, 0, 0]
    assert stats["days_nearest"].tolist() == [3, 1, 0, 0]
    np.testing.assert_allclose(stats["share_pct_final"], [75.0, 25.0, 0.0, 0.0])
    np.testing.assert_allclose(stats["mean_dist_au"], dist.mean(axis=0))
    # Running shares after day 1: Mercury 1 of 2 days, Venus 1 of 2 days.
    cum = stats["cum_counts"]
    np.testing.assert_allclose(cum[1] / 2.0, [0.5, 0.5, 0.0, 0.0])


def test_earth_is_never_its_own_nearest() -> None:
    dist = np.array([[2.0, 1.5, 0.0, 1.2]])
    stats = nearest_stats(_rel(dist), PLANETS)
    assert int(stats["nearest_idx"][0]) == 3  # Mars, not Earth at 0.0
