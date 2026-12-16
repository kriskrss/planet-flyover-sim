"""Apophis Threads the Satellite Ring (F2-3) spec tests.

The film reuses the apophis_flyby template and the JPL SBDB solution
220 orbit already pinned end to end by tests/test_apophis_flyby.py,
so these tests pin only what is new in this film: its slug and
template, its distance-first hook, its slow pull-back camera, and
the one constant clock rate spanning the declared 12-hour window.
"""

from __future__ import annotations

from pathlib import Path

from sim_core.constants import DAYS_PER_JULIAN_YR
from sim_core.spec_schema import load_spec

FILM = Path(__file__).resolve().parents[1] / "films" / "apophis-threads-the-satellite-ring"

SBDB_ECCENTRICITY = 0.19114923
SBDB_SEMI_MAJOR_AU = 0.92235922
PUBLISHED_MIN_JD = 2462240.4062962963


def test_spec_loads_and_declares_the_sbdb_orbit() -> None:
    spec = load_spec(FILM / "spec.yaml")
    assert spec.slug == "apophis-threads-the-satellite-ring"
    assert spec.template == "apophis_flyby"
    assert spec.mode == "silent_sim"
    assert spec.duration_sec == 30.0
    assert spec.scale_map.units_per_phys == 0.001
    cfg = spec.subjects.apophis_flyby
    assert cfg is not None
    assert cfg.eccentricity == SBDB_ECCENTRICITY
    assert cfg.semi_major_au == SBDB_SEMI_MAJOR_AU
    assert cfg.closest_jd == PUBLISHED_MIN_JD
    # One constant clock rate across the whole film, spanning the
    # declared 12-hour window.
    rates = {k.rate_yr_per_sec for k in spec.epoch.clock_schedule}
    assert len(rates) == 1
    span_days = spec.duration_sec * rates.pop() * DAYS_PER_JULIAN_YR
    assert abs(span_days - 2.0 * cfg.window_half_days) < 0.001


def test_hook_asks_the_distance_question() -> None:
    spec = load_spec(FILM / "spec.yaml")
    assert any("kilometres" in line for line in spec.hook.lines)
    assert spec.hook.lines != [
        "A mountain is about to pass",
        "beneath our satellites.",
    ]


def test_camera_pulls_back_from_the_f3_2_framing() -> None:
    spec = load_spec(FILM / "spec.yaml")
    dists = [k.dist for k in spec.camera.keyframes]
    assert dists[0] == 550.0
    assert dists == sorted(dists)
    assert dists[-1] == 640.0
