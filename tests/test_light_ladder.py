"""Truth tests for the Voyager 1 light-day ladder bake.

The film's numbers come from defined constants (the speed of light
and the astronomical unit are exact), one published milestone
(NASA Science: Voyager 1 reached one light-day from Earth on
18 November 2026 at 10:16:07 UTC), one fact-sheet distance (the mean
Earth to Moon distance), and one DE421 read (Neptune's distance from
Earth at the crossing moment). These tests pin the derived values so
a silent change in a constant or in the staged signal clock fails
loudly.
"""

from __future__ import annotations

import numpy as np
import pytest

from sim_core.light_ladder import (
    CROSSING_JD,
    MOON_KM,
    light_ladder_stats,
    signal_elapsed_sec,
)

NEPTUNE_GEO_AU_PIN = 29.2896  # DE421 at the crossing epoch, bake-measured


def test_light_day_is_exact_from_defined_constants() -> None:
    stats = light_ladder_stats(NEPTUNE_GEO_AU_PIN)
    # c and the AU are exact definitions, so one light-day is exact.
    assert stats["light_day_km"] == pytest.approx(25_902_068_371.2, abs=0.5)
    assert stats["light_day_au"] == pytest.approx(173.1446, abs=1e-3)
    assert stats["light_day_miles"] == pytest.approx(16.0948e9, rel=1e-4)


def test_moon_and_sun_rung_light_times() -> None:
    stats = light_ladder_stats(NEPTUNE_GEO_AU_PIN)
    assert MOON_KM == 384_400.0
    assert stats["moon_light_sec"] == pytest.approx(1.2822, abs=1e-3)
    assert stats["sun_light_sec"] == pytest.approx(499.0048, abs=1e-3)
    assert stats["sun_light_min"] == pytest.approx(8.3167, abs=1e-3)


def test_neptune_rung_scales_with_the_ephemeris_read() -> None:
    stats = light_ladder_stats(NEPTUNE_GEO_AU_PIN)
    assert stats["neptune_light_sec"] == pytest.approx(14_615.6, abs=1.0)
    assert stats["neptune_light_hours"] == pytest.approx(4.0599, abs=1e-3)
    # A different ephemeris read must move the rung, not be overridden.
    other = light_ladder_stats(30.0)
    assert other["neptune_light_hours"] > stats["neptune_light_hours"]


def test_crossing_epoch_is_the_published_moment() -> None:
    # 18 November 2026, 10:16:07 UTC (05:16:07 EST), NASA Science.
    assert CROSSING_JD == pytest.approx(2461362.92786, abs=1e-4)


def test_voyager_speed_conversion() -> None:
    stats = light_ladder_stats(NEPTUNE_GEO_AU_PIN)
    assert stats["voyager_speed_kms"] == pytest.approx(16.92)
    assert stats["voyager_speed_au_yr"] == pytest.approx(3.5693, abs=1e-3)


def test_signal_clock_endpoints_and_rung_crossings() -> None:
    stats = light_ladder_stats(NEPTUNE_GEO_AU_PIN)
    t = np.linspace(0.0, 30.0, 901)
    elapsed = signal_elapsed_sec(t, stats["neptune_light_sec"])
    assert elapsed[0] == 0.0
    assert elapsed[-1] == pytest.approx(86_400.0)
    assert np.all(np.diff(elapsed) >= 0.0)
    # The staged legs cross each rung at its true light time.
    assert signal_elapsed_sec(np.array([3.0]), stats["neptune_light_sec"])[0] == 2.0
    assert signal_elapsed_sec(np.array([8.0]), stats["neptune_light_sec"])[0] == pytest.approx(
        stats["sun_light_sec"]
    )
    assert signal_elapsed_sec(np.array([18.0]), stats["neptune_light_sec"])[0] == pytest.approx(
        stats["neptune_light_sec"]
    )
    assert signal_elapsed_sec(np.array([27.0]), stats["neptune_light_sec"])[0] == pytest.approx(
        86_400.0
    )
