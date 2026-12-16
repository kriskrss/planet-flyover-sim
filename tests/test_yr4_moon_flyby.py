"""2024 YR4 bake tests: Horizons solution 80 orbit, published lunar encounter, spec.

The film's truth is an eight-body IAS15 integration (Sun, Venus,
Earth, the Moon, Mars, Jupiter, Saturn, 2024 YR4) from the JPL
Horizons solution 80 osculating elements at JD 2463392.5 (9 June
2032), six months before the encounter, across a 6-hour window
centred on the closest approach to the Moon (22 December 2032
14:57 TDB). 2024 YR4 starts from the solution 80 osculating
elements at full precision; the planets and the Moon start from
their DE421 states. These tests pin the declared elements, the
asteroid's state at the epoch, and the bake end to end against
the published encounter (22,938 km from the Moon's centre,
21,200 km above the surface, at 14:57 TDB on 22 December 2032).

Two precisions matter and are pinned here by the numbers. The
SBDB API prints the elements to three decimals (a = 2.52 AU, a
1,460-day period); propagating from those rounded values would
miss the Moon by millions of kilometres. The full-precision
elements land within the 600 km gate tolerance of the published
pass.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from sim_core.bake import bake_film
from sim_core.constants import DAYS_PER_JULIAN_YR, KMS_TO_AU_PER_YR
from sim_core.spec_schema import load_spec
from sim_core.yr4_moon_flyby import asteroid_state_at_jd

FILM = Path(__file__).resolve().parents[1] / "films" / "2024-yr4-risk-collapsed"

HORIZONS_ECCENTRICITY = 0.6557585859799513
HORIZONS_SEMI_MAJOR_AU = 2.524792975979859
HORIZONS_INCLINATION_DEG = 3.428730507316317
HORIZONS_NODE_DEG = 270.7869941168742
HORIZONS_ARG_PERI_DEG = 134.9726530642196
HORIZONS_PERIHELION_JD = 2463557.617498240434
HORIZONS_PERIOD_DAYS = 1465.3355528318436
HORIZONS_EPOCH_JD = 2463392.5
PUBLISHED_MIN_CENTRE_KM = 22937.6
PUBLISHED_MIN_JD = 2463589.123218060


def _cfg():
    spec = load_spec(FILM / "spec.yaml")
    assert spec.subjects is not None and spec.subjects.yr4_moon_flyby is not None
    return spec.subjects.yr4_moon_flyby


def test_spec_loads_and_declares_the_horizons_orbit() -> None:
    spec = load_spec(FILM / "spec.yaml")
    assert spec.template == "yr4_moon_flyby"
    assert spec.mode == "silent_sim"
    assert spec.duration_sec == 30.0
    assert spec.scale_map.units_per_phys == 0.001
    cfg = _cfg()
    assert cfg.eccentricity == HORIZONS_ECCENTRICITY
    assert cfg.semi_major_au == HORIZONS_SEMI_MAJOR_AU
    assert cfg.inclination_deg == HORIZONS_INCLINATION_DEG
    assert cfg.node_deg == HORIZONS_NODE_DEG
    assert cfg.arg_peri_deg == HORIZONS_ARG_PERI_DEG
    assert cfg.perihelion_jd == HORIZONS_PERIHELION_JD
    assert cfg.period_days == HORIZONS_PERIOD_DAYS
    assert cfg.epoch_jd == HORIZONS_EPOCH_JD
    assert cfg.closest_jd == PUBLISHED_MIN_JD
    # One constant clock rate across the whole film, spanning the
    # declared 6-hour window.
    rates = {k.rate_yr_per_sec for k in spec.epoch.clock_schedule}
    assert len(rates) == 1
    span_days = spec.duration_sec * rates.pop() * DAYS_PER_JULIAN_YR
    assert abs(span_days - 2.0 * cfg.window_half_days) < 0.001


def test_asteroid_state_at_epoch() -> None:
    cfg = _cfg()
    pos, vel = asteroid_state_at_jd(cfg, HORIZONS_EPOCH_JD)
    r = float(np.linalg.norm(pos))
    # Mean anomaly 319.43 deg, true anomaly 239.46 deg: inbound
    # from aphelion, r is just inside the 4.18 AU aphelion distance.
    assert abs(r - 2.15812) < 0.001
    speed = float(np.linalg.norm(vel)) / KMS_TO_AU_PER_YR
    assert abs(speed - 21.70) < 0.3


def test_bake_smoke(tmp_path: Path) -> None:
    summary = bake_film(FILM / "spec.yaml", tmp_path)
    block = summary["yr4_moon_flyby"]
    assert abs(block["min_centre_km"] - PUBLISHED_MIN_CENTRE_KM) < 600.0
    assert abs(block["min_jd"] - PUBLISHED_MIN_JD) < 0.5 / 24.0
    assert 12.0 < block["speed_at_min_kms"] < 16.0
    assert abs(block["eccentricity_measured"] - HORIZONS_ECCENTRICITY) < 0.005
    assert abs(block["semi_major_au_measured"] - HORIZONS_SEMI_MAJOR_AU) < 0.005
    assert block["min_alt_km"] > 19000.0
    assert block["min_alt_km"] < 24000.0
