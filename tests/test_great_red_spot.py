"""Great Red Spot bake tests: measured shrinking, jiggle, depth.

The film's truth is published measurements: about 41,000 km wide
in the late 1800s and just under 16,500 km in Hubble's 21 April
2014 observations (NASA/ESA, 15 May 2014); a 90-day size
oscillation with red-ellipse major axis 12,881 to 14,233 km over
December 2023 to March 2024 (Simon et al., Planetary Science
Journal 5:223, 2024); and a depth of 300 +/- 100 km, no deeper
than 500 km, from Juno gravity overflights (Parisi et al.,
Science 374:964-968, 2021). These tests pin the published values,
the phase clock, and the bake end to end.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from sim_core.bake import bake_film
from sim_core.great_red_spot import (
    DEPTH_MAX_KM,
    DEPTH_MIN_KM,
    EARTH_DIAMETER_KM,
    JIGGLE_MAX_KM,
    JIGGLE_MEAN_KM,
    JIGGLE_MIN_KM,
    WIDTH_1879_KM,
    WIDTH_2014_KM,
    clock_text_at,
    width_km_at,
    year_at,
)
from sim_core.spec_schema import load_spec

FILM = Path(__file__).resolve().parents[1] / "films" / "great-red-spot-shrinking"


def test_spec_loads_and_declares_the_published_values() -> None:
    spec = load_spec(FILM / "spec.yaml")
    assert spec.template == "great_red_spot"
    assert spec.mode == "silent_sim"
    assert spec.duration_sec == 30.0
    assert spec.fps == 30
    assert spec.resolution == (1080, 1920)
    cfg = spec.subjects.great_red_spot
    assert cfg is not None
    assert cfg.width_1879_km == WIDTH_1879_KM == 41000.0
    assert cfg.width_2014_km == WIDTH_2014_KM == 16500.0
    assert cfg.jiggle_min_km == JIGGLE_MIN_KM == 12881.0
    assert cfg.jiggle_max_km == JIGGLE_MAX_KM == 14233.0
    assert cfg.earth_diameter_km == EARTH_DIAMETER_KM == 12742.0
    assert (cfg.depth_min_km, cfg.depth_max_km) == (DEPTH_MIN_KM, DEPTH_MAX_KM)
    rates = [k.rate_yr_per_sec for k in spec.epoch.clock_schedule]
    assert all(r == 0.0 for r in rates)


def test_width_phases_hit_the_measured_endpoints() -> None:
    assert width_km_at(0.0) == 41000.0
    assert width_km_at(18.0) == 16500.0
    assert width_km_at(20.0) == JIGGLE_MAX_KM
    assert width_km_at(22.5) == JIGGLE_MIN_KM
    assert width_km_at(25.0) == JIGGLE_MAX_KM
    assert width_km_at(30.0) == JIGGLE_MEAN_KM
    shrink = [width_km_at(t) for t in np.linspace(0.0, 18.0, 181)]
    assert all(b <= a + 1e-9 for a, b in zip(shrink, shrink[1:]))
    jiggle = [width_km_at(t) for t in np.linspace(20.0, 25.0, 501)]
    assert min(jiggle) >= JIGGLE_MIN_KM - 1e-9
    assert max(jiggle) <= JIGGLE_MAX_KM + 1e-9


def test_earth_ratios_and_clock() -> None:
    assert abs(WIDTH_1879_KM / EARTH_DIAMETER_KM - 3.218) < 0.001
    assert abs(JIGGLE_MEAN_KM / EARTH_DIAMETER_KM - 1.064) < 0.001
    assert year_at(0.0) == 1879.0
    assert year_at(18.0) == 2014.0
    assert clock_text_at(0.0) == "YEAR 1879"
    assert clock_text_at(22.5) == "DAY 45 OF 90"


def test_bake_smoke(tmp_path: Path) -> None:
    summary = bake_film(FILM / "spec.yaml", tmp_path)
    block = summary["great_red_spot"]
    assert block["width_1879_km"] == 41000.0
    assert block["width_2014_km"] == 16500.0
    assert block["depth_km"] == [300.0, 500.0]
    with np.load(tmp_path / "truth_frames.npz", allow_pickle=False) as truth:
        assert len(truth["t_sec"]) == 900
        width = truth["width_km_frame"]
        assert float(width[0]) == 41000.0
        assert abs(float(width[-1]) - JIGGLE_MEAN_KM) < 1e-9
        earths = truth["earths_frame"]
        assert 3.2 < float(earths[0]) < 3.23
        assert 1.05 < float(earths[-1]) < 1.08
