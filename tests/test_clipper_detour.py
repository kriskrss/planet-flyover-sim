"""F2-8 Europa Clipper's 2.9-Billion-km Detour: Lambert legs, route total, and bake truth."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from astropy.time import Time

from sim_core.bake import bake_film
from sim_core.clipper_detour import (
    _kepler_propagate,
    _lambert_roots,
    _select_leg_root,
)
from sim_core.catalogues import JPLEphemeris
from sim_core.constants import AU_TO_KM, DAYS_PER_JULIAN_YR
from sim_core.seasons import ecliptic_rotate
from sim_core.spec_schema import load_spec
from verify.verify_spec import verify_spec

REPO_ROOT = Path(__file__).resolve().parent.parent
SPEC_PATH = REPO_ROOT / "films" / "europa-clipper-detour" / "spec.yaml"
SCRIPT_PATH = REPO_ROOT / "films" / "europa-clipper-detour" / "SCRIPT.md"

# Published waypoints (NASA Europa Clipper fact sheet; Earth assist
# re-checked live 10 Dec 2026 against NASA's 3 Dec 2026 report).
LAUNCH_UTC = "2024-10-14 16:06:00"
MARS_UTC = "2025-03-01 12:00:00"
EARTH_UTC = "2026-12-03 20:14:00"
ARRIVAL_UTC = "2030-04-01 00:00:00"
PUBLISHED_ROUTE_KM = 2.9e9


def _waypoint_positions() -> dict[str, np.ndarray]:
    jpl = JPLEphemeris(REPO_ROOT / "data" / "de421.bsp")
    try:
        jds = {
            "launch": float(Time(LAUNCH_UTC, scale="utc").jd),
            "mars": float(Time(MARS_UTC, scale="utc").jd),
            "earth": float(Time(EARTH_UTC, scale="utc").jd),
            "arrival": float(Time(ARRIVAL_UTC, scale="utc").jd),
        }
        pos: dict[str, np.ndarray] = {}
        for body, jd in (("Earth", jds["launch"]), ("Mars", jds["mars"]),
                         ("Earth", jds["earth"]), ("Jupiter", jds["arrival"])):
            p_eq, _ = jpl.state_heliocentric(body, jd=jd)
            pos[(body, jd)] = ecliptic_rotate(p_eq)
        return {
            "r_launch": pos[("Earth", jds["launch"])],
            "r_mars": pos[("Mars", jds["mars"])],
            "r_earth": pos[("Earth", jds["earth"])],
            "r_jup": pos[("Jupiter", jds["arrival"])],
            "jds": jds,
        }
    finally:
        jpl.close()


def test_clipper_spec_loads_and_gate_a_passes() -> None:
    spec = load_spec(SPEC_PATH)
    assert spec.schema_version == 1
    assert spec.slug == "europa-clipper-detour"
    assert spec.template == "clipper_detour"
    assert spec.duration_sec == 30.0
    assert spec.fps == 30
    assert spec.subjects is not None
    assert spec.subjects.clipper_detour is not None
    cfg = spec.subjects.clipper_detour
    assert cfg.launch_utc == LAUNCH_UTC
    assert cfg.earth_assist_utc == EARTH_UTC
    assert cfg.mars_assist_altitude_km == pytest.approx(884.0)
    assert cfg.earth_assist_altitude_km == pytest.approx(3228.0)
    assert cfg.europa_flybys == 49
    assert cfg.europa_closest_km == pytest.approx(25.0)
    gate_a = verify_spec(SPEC_PATH, script_path=SCRIPT_PATH)
    assert gate_a.passed, f"Gate A failed: {gate_a.errors}"


def test_clipper_lambert_legs_match_published_route() -> None:
    wp = _waypoint_positions()
    jds = wp["jds"]
    legs = [
        (wp["r_launch"], wp["r_mars"], (jds["mars"] - jds["launch"]) / DAYS_PER_JULIAN_YR),
        (wp["r_mars"], wp["r_earth"], (jds["earth"] - jds["mars"]) / DAYS_PER_JULIAN_YR),
        (wp["r_earth"], wp["r_jup"], (jds["arrival"] - jds["earth"]) / DAYS_PER_JULIAN_YR),
    ]
    total_km = 0.0
    expected_a = (1.850, 1.599, 3.224)
    expected_e = (0.463, 0.476, 0.711)
    for (r1, r2, dt_yr), a_exp, e_exp in zip(legs, expected_a, expected_e):
        roots = _lambert_roots(r1, r2, dt_yr)
        assert roots, "no Lambert roots found"
        root = _select_leg_root(roots, dt_yr, "test leg")
        assert root["period_yr"] > dt_yr, "selected leg must be zero-revolution"
        assert root["a_au"] == pytest.approx(a_exp, rel=0.01)
        assert root["e"] == pytest.approx(e_exp, abs=0.01)
        assert root["e"] < 0.95
        ts = np.linspace(0.0, dt_yr, 2000)
        pts, _, _ = _kepler_propagate(r1, np.asarray(root["v1_au_yr"]), ts)
        assert np.linalg.norm(pts[-1] - r2) * AU_TO_KM < 1.0
        rmag = np.linalg.norm(pts, axis=1)
        assert rmag.min() >= 0.8, "leg must stay outside 0.8 AU"
        total_km += float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)) * AU_TO_KM)
    assert abs(total_km - PUBLISHED_ROUTE_KM) / PUBLISHED_ROUTE_KM < 0.02


def test_clipper_bake_summary(tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    summary = bake_film(SPEC_PATH, out_dir)
    assert summary["num_frames"] == 900
    assert summary["slug"] == "europa-clipper-detour"
    block = summary["clipper_detour"]
    assert block["mars_assist_date"] == "1 March 2025"
    assert block["earth_assist_date"] == "3 December 2026"
    assert block["route_fractional_error"] < 0.05
    assert block["earth_jupiter_distance_launch_mkm"] == pytest.approx(669.9, rel=0.01)
    # Regression: the launch distance must be the same-epoch value, equal
    # to the frame-0 Clipper-Jupiter distance in the baked truth.
    with np.load(out_dir / "truth_frames.npz") as data:
        assert block["earth_jupiter_distance_launch_au"] == pytest.approx(
            float(data["jupiter_dist_au_frame"][0]), rel=1e-3
        )
    for leg in block["legs"]:
        assert leg["endpoint_error_km"] < 1.0
        assert leg["eccentricity"] < 0.95
    assert (out_dir / "truth_frames.npz").exists()
    assert (out_dir / "frame_manifest.json").exists()
    manifest = json.loads((out_dir / "frame_manifest.json").read_text(encoding="utf-8"))
    assert manifest["frames"][0]["clock_text"] == "14 OCT 2024"
    # Last frame sits at t = 29.97 s, three days short of the 1 Apr 2030
    # arrival endpoint; the window itself ends at arrival.
    assert manifest["frames"][-1]["clock_text"] == "29 MAR 2030"
    assert block["window_end_jd"] == pytest.approx(2462592.5)
