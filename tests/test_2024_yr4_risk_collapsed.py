"""2024 YR4: The Risk That Collapsed to a 21,200 km Miss (F2-4) spec tests.

The film uses the yr4_moon_flyby template and the JPL Horizons
solution 80 orbit already pinned end to end by
tests/test_yr4_moon_flyby.py, so these tests pin only what is
new in this film: its slug and template, its risk-collapse hook,
its slow pull-back camera, and the one constant clock rate
spanning the declared 6-hour window.
"""

from __future__ import annotations

from pathlib import Path

from sim_core.constants import DAYS_PER_JULIAN_YR
from sim_core.spec_schema import load_spec

FILM = Path(__file__).resolve().parents[1] / "films" / "2024-yr4-risk-collapsed"

HORIZONS_ECCENTRICITY = 0.6557585859799513
HORIZONS_SEMI_MAJOR_AU = 2.524792975979859
PUBLISHED_MIN_JD = 2463589.123218060


def test_spec_loads_and_declares_the_horizons_orbit() -> None:
    spec = load_spec(FILM / "spec.yaml")
    assert spec.slug == "2024-yr4-risk-collapsed"
    assert spec.template == "yr4_moon_flyby"
    assert spec.mode == "silent_sim"
    assert spec.duration_sec == 30.0
    assert spec.scale_map.units_per_phys == 0.001
    cfg = spec.subjects.yr4_moon_flyby
    assert cfg is not None
    assert cfg.eccentricity == HORIZONS_ECCENTRICITY
    assert cfg.semi_major_au == HORIZONS_SEMI_MAJOR_AU
    assert cfg.closest_jd == PUBLISHED_MIN_JD
    # One constant clock rate across the whole film, spanning the
    # declared 6-hour window.
    rates = {k.rate_yr_per_sec for k in spec.epoch.clock_schedule}
    assert len(rates) == 1
    span_days = spec.duration_sec * rates.pop() * DAYS_PER_JULIAN_YR
    assert abs(span_days - 2.0 * cfg.window_half_days) < 0.001


def test_hook_asks_the_collapse_question() -> None:
    spec = load_spec(FILM / "spec.yaml")
    assert any("3.1%" in line for line in spec.hook.lines)
    assert any("miss" in line for line in spec.hook.lines)


def test_camera_pulls_back_from_the_apophis_framing() -> None:
    spec = load_spec(FILM / "spec.yaml")
    dists = [k.dist for k in spec.camera.keyframes]
    assert dists[0] == 550.0
    assert dists == sorted(dists)
    assert dists[-1] == 640.0
