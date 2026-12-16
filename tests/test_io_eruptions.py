"""Io's Synchronised Eruptions bake tests: Juno/JIRAM power timeline, 26-27 Dec 2024.

The film's truth is a power timeline from Mura et al., JGR Planets
2026 (DOI 10.1029/2025JE009047): the main feature rose from the
old Pfd454 level of 34 GW to 140-260 TW (table value 200 TW), and
P139, PV18, feature B and Illyrikon A rose with it, all starting
about one day before the JIRAM pass. These tests pin the declared
published values, the film clock against the observation window,
and the bake end to end: the main feature must read exactly its
measured value from the window start through the end, and the
clock must land on the window start and end JDs.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from sim_core.bake import bake_film
from sim_core.io_eruptions import (
    ONSET_JD,
    WINDOW_END_JD,
    WINDOW_START_JD,
    _power_x,
    _rise_fraction,
)
from sim_core.spec_schema import load_spec

FILM = Path(__file__).resolve().parents[1] / "films" / "ios-synchronised-eruptions"

ONSET_JD_EXPECTED = 2460670.529861111
WINDOW_START_JD_EXPECTED = 2460671.529861111
WINDOW_END_JD_EXPECTED = 2460671.5805555554


def _cfg():
    spec = load_spec(FILM / "spec.yaml")
    assert spec.subjects is not None and spec.subjects.io_eruptions is not None
    return spec.subjects.io_eruptions


def test_spec_loads_and_declares_the_published_values() -> None:
    spec = load_spec(FILM / "spec.yaml")
    assert spec.template == "io_eruptions"
    assert spec.mode == "silent_sim"
    assert spec.duration_sec == 30.0
    assert spec.fps == 30
    assert spec.resolution == (1080, 1920)
    cfg = _cfg()
    assert cfg.onset_jd == ONSET_JD_EXPECTED
    assert cfg.window_start_jd == WINDOW_START_JD_EXPECTED
    assert cfg.window_end_jd == WINDOW_END_JD_EXPECTED
    assert cfg.main_base_tw == 0.034
    assert cfg.main_tw == 200.0
    assert cfg.main_tw_lo == 140.0
    assert cfg.main_tw_hi == 260.0
    assert cfg.surt_tw == 80.0
    assert cfg.p139_tw == 1.40
    assert cfg.pv18_tw == 1.0
    assert cfg.feature_b_tw == 1.7
    assert cfg.illyrikon_tw == 0.05
    # Two clock rates: the onset day at 2 hours per second, then the
    # 73-minute JIRAM window at about 4 minutes per second.
    rates = [k.rate_yr_per_sec for k in spec.epoch.clock_schedule]
    assert len(rates) == 4
    assert abs(rates[0] - 0.00022815423226100844) < 1e-12
    assert abs(rates[-1] - 0.000007710768034747045) < 1e-15


def test_rise_fraction_is_exact_at_both_ends() -> None:
    jd = np.linspace(ONSET_JD, WINDOW_START_JD, 25)
    rise = _rise_fraction(jd)
    assert rise[0] == 0.0
    assert rise[-1] == 1.0
    assert np.all(np.diff(rise) > 0.0)
    assert abs(float(rise[len(rise) // 2]) - 0.5) < 0.02


def test_chart_mapping_is_monotonic_in_power() -> None:
    powers = [0.001, 0.034, 0.08, 1.0, 80.0, 200.0, 260.0]
    xs = [_power_x(p) for p in powers]
    assert np.all(np.diff(xs) > 0.0)
    assert abs(_power_x(80.0) - (np.log10(80.0) + 3.0) * 2.2) < 1e-9


def test_bake_smoke(tmp_path: Path) -> None:
    summary = bake_film(FILM / "spec.yaml", tmp_path)
    block = summary["io_eruptions"]
    assert block["main_tw"] == 200.0
    assert block["main_tw_range"] == [140.0, 260.0]
    assert block["surt_tw"] == 80.0
    assert block["main_over_surt"] == 2.5
    assert block["p139_tw"] == 1.40
    assert block["pv18_tw"] == 1.0
    assert block["feature_b_tw"] == 1.7
    assert block["illyrikon_tw"] == 0.05

    with np.load(tmp_path / "truth_frames.npz", allow_pickle=False) as truth:
        assert len(truth["t_sec"]) == 900
        jd = truth["jd_frame"]
        assert abs(float(jd[0]) - ONSET_JD) < 1e-9
        assert abs(float(jd[-1]) - WINDOW_END_JD) < 0.001
        start_idx = int(np.searchsorted(jd, WINDOW_START_JD))
        assert abs(float(jd[start_idx]) - WINDOW_START_JD) < 0.001
        main = truth["power_main_tw_frame"]
        assert abs(float(main[0]) - 0.034) < 1e-12
        assert abs(float(main[start_idx]) - 200.0) < 0.01
        assert abs(float(main[-1]) - 200.0) < 1e-12
        assert float(main[-1]) > float(truth["surt_tw"])
        assert abs(float(truth["power_p139_tw_frame"][-1]) - 1.40) < 1e-12
        assert abs(float(truth["power_pv18_tw_frame"][-1]) - 1.0) < 1e-12
        assert abs(float(truth["power_b_tw_frame"][-1]) - 1.7) < 1e-12
        assert abs(float(truth["power_illyrikon_tw_frame"][-1]) - 0.05) < 1e-12
        # Chart geometry: the main curve ends at the 200 TW x position.
        curve = truth["curve_main_scene_xyz"]
        assert abs(float(curve[-1, 1]) - _power_x(200.0)) < 1e-9
        assert abs(float(curve[0, 1]) - _power_x(0.034)) < 1e-9
