"""Enceladus's Ocean phosphate bake tests: Cassini CDA grain-count survey.

The film's truth is a grain count from Postberg et al., Nature 618,
489-493 (2023), DOI 10.1038/s41586-023-05987-9: Cassini's Cosmic
Dust Analyzer examined 345 salt-rich (Type 3) ice grains, and nine
of them carried sodium phosphates, pinning ocean phosphate at
hundreds of micromoles per kilogram, at least 100 times Earth's
ocean average. These tests pin the declared published values, the
count against the film clock, and the bake end to end: the survey
must read exactly 345 grains at the last frame with 9 phosphate
grains, and the chart mapping must be monotonic in count.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from sim_core.bake import bake_film
from sim_core.enceladus_phosphate import (
    PHOSPHATE_POSITIONS,
    _count_x,
    _phosphate_found,
)
from sim_core.spec_schema import load_spec

FILM = Path(__file__).resolve().parents[1] / "films" / "enceladus-ocean-phosphate"

TOTAL_GRAINS_EXPECTED = 345
PHOSPHATE_GRAINS_EXPECTED = 9
POSITIONS_EXPECTED = (23, 61, 104, 147, 189, 226, 264, 301, 338)


def _cfg():
    spec = load_spec(FILM / "spec.yaml")
    assert spec.subjects is not None and spec.subjects.enceladus_phosphate is not None
    return spec.subjects.enceladus_phosphate


def test_spec_loads_and_declares_the_published_values() -> None:
    spec = load_spec(FILM / "spec.yaml")
    assert spec.template == "enceladus_phosphate"
    assert spec.mode == "silent_sim"
    assert spec.duration_sec == 30.0
    assert spec.fps == 30
    assert spec.resolution == (1080, 1920)
    cfg = _cfg()
    assert cfg.total_grains == TOTAL_GRAINS_EXPECTED
    assert cfg.phosphate_grains == PHOSPHATE_GRAINS_EXPECTED
    assert tuple(cfg.phosphate_positions) == POSITIONS_EXPECTED
    assert cfg.earth_multiple_min == 100
    # The film clock is a survey count, not a date: zero rate, and
    # the HUD clock shows the grain count.
    rates = [k.rate_yr_per_sec for k in spec.epoch.clock_schedule]
    assert all(r == 0.0 for r in rates)
    assert spec.epoch.start_yr == 2023.46


def test_phosphate_positions_are_nine_spread_grains() -> None:
    assert PHOSPHATE_POSITIONS == POSITIONS_EXPECTED
    assert len(PHOSPHATE_POSITIONS) == PHOSPHATE_GRAINS_EXPECTED
    assert all(1 <= p <= TOTAL_GRAINS_EXPECTED for p in PHOSPHATE_POSITIONS)
    assert list(PHOSPHATE_POSITIONS) == sorted(PHOSPHATE_POSITIONS)
    assert len(set(PHOSPHATE_POSITIONS)) == len(PHOSPHATE_POSITIONS)


def test_phosphate_found_steps_to_nine() -> None:
    surveyed = np.linspace(0.0, 345.0, 901)
    found = _phosphate_found(surveyed, PHOSPHATE_POSITIONS)
    assert found[0] == 0.0
    assert found[-1] == 9.0
    assert np.all(np.diff(found) >= 0.0)
    assert set(np.unique(found)) == {float(v) for v in range(10)}
    # Each step lands exactly at its grain number.
    for pos in PHOSPHATE_POSITIONS:
        idx = int(np.searchsorted(surveyed, float(pos)))
        assert found[idx] == found[idx - 1] + 1.0


def test_chart_mapping_is_monotonic_in_count() -> None:
    counts = [1.0, 9.0, 23.0, 100.0, 345.0, 1000.0]
    xs = [_count_x(c) for c in counts]
    assert np.all(np.diff(xs) > 0.0)
    assert abs(_count_x(1.0) - 0.0) < 1e-12
    assert abs(_count_x(345.0) - np.log10(345.0) * 2.2) < 1e-9
    assert abs(_count_x(1000.0) - 3.0 * 2.2) < 1e-9


def test_bake_smoke(tmp_path: Path) -> None:
    summary = bake_film(FILM / "spec.yaml", tmp_path)
    block = summary["enceladus_phosphate"]
    assert block["total_grains"] == 345
    assert block["phosphate_grains"] == 9
    assert block["phosphate_positions"] == list(POSITIONS_EXPECTED)
    assert block["earth_multiple_min"] == 100
    assert block["final_share_pct"] == 2.61
    assert block["grains_per_sec"] == 11.5

    with np.load(tmp_path / "truth_frames.npz", allow_pickle=False) as truth:
        assert len(truth["t_sec"]) == 900
        surveyed = truth["grains_surveyed_frame"]
        phosphate = truth["phosphate_grains_frame"]
        share = truth["share_pct_frame"]
        assert abs(float(surveyed[0]) - 0.0) < 1e-12
        assert abs(float(surveyed[-1]) - 345.0) < 1e-9
        assert abs(float(phosphate[0]) - 0.0) < 1e-12
        assert abs(float(phosphate[-1]) - 9.0) < 1e-12
        assert abs(float(share[-1]) - 100.0 * 9.0 / 345.0) < 1e-9
        # Chart geometry: the surveyed curve ends at the 345-grain x.
        curve = truth["curve_surveyed_scene_xyz"]
        assert abs(float(curve[-1, 1]) - _count_x(345.0)) < 1e-9
        assert abs(float(curve[0, 1]) - _count_x(1.0)) < 1e-9
        # The phosphate curve steps, never exceeds 9, and ends at 9.
        pcurve = truth["curve_phosphate_scene_xyz"]
        assert abs(float(pcurve[-1, 1]) - _count_x(9.0)) < 1e-9

    manifest = json.loads((tmp_path / "frame_manifest.json").read_text(encoding="utf-8"))
    assert manifest["frames"][0]["clock_text"] == "GRAIN   0 OF 345"
    assert manifest["frames"][-1]["clock_text"] == "GRAIN 345 OF 345"
    assert manifest["frames"][0]["rate_label"] == "1 SEC = 11.5 GRAINS"
