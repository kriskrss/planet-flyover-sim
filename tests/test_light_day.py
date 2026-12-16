"""Tests for the light-day truth table (Voyager 1 vs one light-day)."""

from __future__ import annotations

import numpy as np
import pytest

from sim_core.light_day import light_day_stats, voyager_distance_au


def test_light_day_from_defined_constants() -> None:
    stats = light_day_stats()
    # c and the AU are exact defined values, so the light-day is exact.
    assert stats["light_day_km"] == pytest.approx(25_902_068_371.2, rel=1e-9)
    assert stats["light_day_au"] == pytest.approx(173.1446, abs=1e-3)


def test_voyager_epoch_fraction() -> None:
    stats = light_day_stats()
    assert stats["voyager_epoch_au"] == 166.0
    assert stats["voyager_fraction"] == pytest.approx(0.9587, abs=1e-3)
    assert round(stats["voyager_fraction"], 2) == 0.96
    assert stats["voyager_light_hours_epoch"] == pytest.approx(23.01, abs=0.01)


def test_proxima_contrasts_are_computed() -> None:
    stats = light_day_stats()
    assert stats["proxima_light_days"] == pytest.approx(1551.03, abs=0.1)
    assert stats["distance_ratio"] == pytest.approx(1617.8, abs=1.0)
    assert stats["years_to_proxima"] == pytest.approx(74_886, abs=150)


def test_voyager_speed_conversion() -> None:
    stats = light_day_stats()
    assert stats["voyager_speed_au_yr"] == pytest.approx(3.5861, abs=1e-3)


def test_voyager_distance_runs_forward_to_epoch() -> None:
    tau = np.array([-0.86309, -0.4, 0.0])
    dist = voyager_distance_au(tau)
    assert dist[-1] == pytest.approx(166.0)
    assert dist[0] == pytest.approx(162.90, abs=0.01)
    assert np.all(np.diff(dist) > 0.0)
