"""Titan's Ligeia Mare bathymetry bake tests: Cassini RADAR altimetry, T91.

The film's truth is a bathymetry profile from Mastrogiuseppe et al.,
Geophysical Research Letters 41, 1432-1437 (2014), DOI
10.1002/2013GL058707: Cassini's RADAR flew a nearly 300 km
nadir altimetry track across Ligeia Mare on 23 May 2013 (T91) and
returned seafloor echoes through liquid methane, with a greatest
depth of about 160-170 m and a seabed slope gentler towards the
northern shore. The sea spans about 126,000 km2, and Hayes put the
liquid volume at about 9,000 km3, mostly methane (about 71% CH4,
12% C2H6, 17% N2). These tests pin the declared published values,
the profile shape against the film clock, and the bake end to end:
the track must read exactly 300 km at the last frame with the
greatest depth about 170 m, and the chart mapping must be monotonic
in distance.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from sim_core.bake import bake_film
from sim_core.ligeia_mare import (
    DEEPEST_KM,
    MAX_DEPTH_M,
    TRACK_KM,
    _depth_x,
    _distance_y,
    _profile_depth,
)
from sim_core.spec_schema import load_spec

FILM = Path(__file__).resolve().parents[1] / "films" / "titan-ligeia-mare-depth"

TRACK_KM_EXPECTED = 300.0
MAX_DEPTH_M_EXPECTED = 170.0
DEEPEST_KM_EXPECTED = 110.0
AREA_KM2_EXPECTED = 126000.0
VOLUME_KM3_EXPECTED = 9000.0
COMPOSITION_EXPECTED = (71.0, 12.0, 17.0)


def _cfg():
    spec = load_spec(FILM / "spec.yaml")
    assert spec.subjects is not None and spec.subjects.ligeia_mare is not None
    return spec.subjects.ligeia_mare


def test_spec_loads_and_declares_the_published_values() -> None:
    spec = load_spec(FILM / "spec.yaml")
    assert spec.template == "ligeia_mare"
    assert spec.mode == "silent_sim"
    assert spec.duration_sec == 30.0
    assert spec.fps == 30
    assert spec.resolution == (1080, 1920)
    cfg = _cfg()
    assert cfg.track_km == TRACK_KM_EXPECTED
    assert cfg.max_depth_m == MAX_DEPTH_M_EXPECTED
    assert cfg.deepest_km == DEEPEST_KM_EXPECTED
    assert cfg.area_km2 == AREA_KM2_EXPECTED
    assert cfg.volume_km3 == VOLUME_KM3_EXPECTED
    assert (cfg.methane_pct, cfg.ethane_pct, cfg.nitrogen_pct) == COMPOSITION_EXPECTED
    assert cfg.methane_pct + cfg.ethane_pct + cfg.nitrogen_pct == 100.0
    # The film clock is a track distance, not a date: zero rate, and
    # the HUD clock shows the kilometres flown.
    rates = [k.rate_yr_per_sec for k in spec.epoch.clock_schedule]
    assert all(r == 0.0 for r in rates)
    assert spec.epoch.start_yr == 2013.39


def test_profile_shape_is_a_single_basin_with_a_gentle_far_slope() -> None:
    assert TRACK_KM == TRACK_KM_EXPECTED
    assert MAX_DEPTH_M == MAX_DEPTH_M_EXPECTED
    assert DEEPEST_KM == DEEPEST_KM_EXPECTED
    assert abs(_profile_depth(0.0) - 0.0) < 1e-12
    assert abs(_profile_depth(300.0) - 0.0) < 1e-12
    assert abs(_profile_depth(110.0) - 170.0) < 1e-9
    rise = np.array([_profile_depth(d) for d in np.linspace(0.0, 110.0, 111)])
    fall = np.array([_profile_depth(d) for d in np.linspace(110.0, 300.0, 191)])
    assert np.all(np.diff(rise) >= 0.0)
    assert np.all(np.diff(fall) <= 0.0)
    assert np.all(rise >= 0.0) and np.all(rise <= 170.0)
    assert np.all(fall >= 0.0) and np.all(fall <= 170.0)
    # The fall side spans 190 km against the rise side's 110 km, so
    # the mean fall gradient is gentler, as the paper reports for
    # the northern shore.
    rise_grad = 170.0 / 110.0
    fall_grad = 170.0 / 190.0
    assert fall_grad < rise_grad


def test_chart_mapping_is_monotonic_in_distance_and_depth() -> None:
    dists = [0.0, 50.0, 110.0, 200.0, 300.0]
    ys = [_distance_y(d) for d in dists]
    assert np.all(np.diff(ys) > 0.0)
    assert abs(_distance_y(0.0) - 0.0) < 1e-12
    assert abs(_distance_y(300.0) - 6.6) < 1e-9
    depths = [0.0, 50.0, 100.0, 150.0, 170.0]
    xs = [_depth_x(d) for d in depths]
    assert np.all(np.diff(xs) > 0.0)
    assert abs(_depth_x(0.0) - (-10.8)) < 1e-12
    assert abs(_depth_x(170.0) - (-2.8)) < 1e-9


def test_bake_smoke(tmp_path: Path) -> None:
    summary = bake_film(FILM / "spec.yaml", tmp_path)
    block = summary["ligeia_mare"]
    assert block["track_km"] == 300.0
    assert block["max_depth_m"] == 170.0
    assert block["deepest_km"] == 110.0
    assert block["area_km2"] == 126000.0
    assert block["volume_km3"] == 9000.0
    assert block["km_per_sec"] == 10.0

    with np.load(tmp_path / "truth_frames.npz", allow_pickle=False) as truth:
        assert len(truth["t_sec"]) == 900
        distance = truth["distance_km_frame"]
        depth = truth["depth_m_frame"]
        assert abs(float(distance[0]) - 0.0) < 1e-12
        assert abs(float(distance[-1]) - 300.0) < 1e-9
        assert abs(float(depth[0]) - 0.0) < 1e-12
        assert abs(float(depth[-1]) - 0.0) < 1e-12
        assert abs(float(np.max(depth)) - 170.0) < 0.01
        # Chart geometry: the profile starts at the surface line at
        # the first shore and ends at the surface line at the far shore.
        curve = truth["curve_profile_scene_xyz"]
        assert abs(float(curve[0, 0]) - (-10.8)) < 1e-9
        assert abs(float(curve[0, 1]) - 0.0) < 1e-9
        assert abs(float(curve[-1, 0]) - (-10.8)) < 1e-9
        assert abs(float(curve[-1, 1]) - 6.6) < 1e-9
        # The pulse rides the surface line the whole way.
        surface = truth["curve_surface_scene_xyz"]
        assert np.all(np.abs(surface[:, 0] - (-10.8)) < 1e-12)
        assert abs(float(surface[-1, 1]) - 6.6) < 1e-9

    manifest = json.loads((tmp_path / "frame_manifest.json").read_text(encoding="utf-8"))
    assert manifest["frames"][0]["clock_text"] == "KM   0 OF 300"
    assert manifest["frames"][-1]["clock_text"] == "KM 300 OF 300"
    assert manifest["frames"][0]["rate_label"] == "1 SEC = 10 KM"
