"""Apophis 2029 bake tests: SBDB solution 220 orbit, published encounter, spec.

The film's truth is an eight-body IAS15 integration (Sun, Venus,
Earth, the Moon, Mars, Jupiter, Saturn, Apophis) from the JPL
Small-Body Database solution 220 epoch (JD 2461200.5) across a
12-hour window centred on the closest approach (13 April 2029
21:45 UT). Apophis starts from the solution 220 elements at full
precision; the planets and the Moon start from their DE421
states. These tests pin the declared elements, the asteroid's
state at the epoch, and the bake end to end against the published
encounter (38,015 km from Earth's centre at 21:45 UT on
13 April 2029).

Two precisions matter and are pinned here by the numbers. The
SBDB API prints the elements to three decimals (a = 0.922 AU, a
324-day period); propagating from those rounded values misses
Earth by about 2,900,000 km. The Moon's pull matters just as
much: the same integration without the Moon misses by about
690,000 km. The full-precision elements with the Moon land about
300 km from the published pass.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from sim_core.apophis_flyby import asteroid_state_at_jd
from sim_core.bake import bake_film
from sim_core.constants import DAYS_PER_JULIAN_YR, KMS_TO_AU_PER_YR
from sim_core.spec_schema import load_spec

FILM = Path(__file__).resolve().parents[1] / "films" / "apophis-2029"

SBDB_ECCENTRICITY = 0.19114923
SBDB_SEMI_MAJOR_AU = 0.92235922
SBDB_INCLINATION_DEG = 3.34099688
SBDB_NODE_DEG = 203.89365142408
SBDB_ARG_PERI_DEG = 126.67957068958
SBDB_PERIHELION_JD = 2461042.9192
SBDB_PERIOD_DAYS = 323.5553
SBDB_EPOCH_JD = 2461200.5
PUBLISHED_MIN_CENTRE_KM = 38015.0
PUBLISHED_MIN_JD = 2462240.4062962963


def _cfg():
    spec = load_spec(FILM / "spec.yaml")
    assert spec.subjects is not None and spec.subjects.apophis_flyby is not None
    return spec.subjects.apophis_flyby


def test_spec_loads_and_declares_the_sbdb_orbit() -> None:
    spec = load_spec(FILM / "spec.yaml")
    assert spec.template == "apophis_flyby"
    assert spec.mode == "silent_sim"
    assert spec.duration_sec == 30.0
    assert spec.scale_map.units_per_phys == 0.001
    cfg = _cfg()
    assert cfg.eccentricity == SBDB_ECCENTRICITY
    assert cfg.semi_major_au == SBDB_SEMI_MAJOR_AU
    assert cfg.inclination_deg == SBDB_INCLINATION_DEG
    assert cfg.node_deg == SBDB_NODE_DEG
    assert cfg.arg_peri_deg == SBDB_ARG_PERI_DEG
    assert cfg.perihelion_jd == SBDB_PERIHELION_JD
    assert cfg.period_days == SBDB_PERIOD_DAYS
    assert cfg.epoch_jd == SBDB_EPOCH_JD
    assert cfg.closest_jd == PUBLISHED_MIN_JD
    # One constant clock rate across the whole film, spanning the
    # declared 12-hour window.
    rates = {k.rate_yr_per_sec for k in spec.epoch.clock_schedule}
    assert len(rates) == 1
    span_days = spec.duration_sec * rates.pop() * DAYS_PER_JULIAN_YR
    assert abs(span_days - 2.0 * cfg.window_half_days) < 0.001


def test_asteroid_state_at_epoch() -> None:
    cfg = _cfg()
    pos, vel = asteroid_state_at_jd(cfg, SBDB_EPOCH_JD)
    r = float(np.linalg.norm(pos))
    # Near aphelion (mean anomaly 175.33 deg): r is just inside the
    # 1.09867 AU aphelion distance.
    assert abs(r - 1.09825) < 0.001
    speed = float(np.linalg.norm(vel)) / KMS_TO_AU_PER_YR
    assert abs(speed - 25.6) < 0.3


def test_bake_smoke(tmp_path: Path) -> None:
    summary = bake_film(FILM / "spec.yaml", tmp_path)
    block = summary["apophis_flyby"]
    assert abs(block["min_centre_km"] - PUBLISHED_MIN_CENTRE_KM) < 600.0
    assert abs(block["min_jd"] - PUBLISHED_MIN_JD) < 0.5 / 24.0
    assert 6.0 < block["speed_at_min_kms"] < 8.5
    assert abs(block["eccentricity_measured"] - SBDB_ECCENTRICITY) < 0.005
    assert abs(block["semi_major_au_measured"] - SBDB_SEMI_MAJOR_AU) < 0.005
    assert 60.0 < block["geo_inside_minutes"] < 120.0
