"""F2-12 2021 PH27: A 113-Day Year Inside Mercury's Neighbourhood.

Composable v2 spec, bake, and lap-count truth: three Earth years
with Mercury, Venus and Earth drawn true beside the asteroid.
The refined period is 114.6 days; 113 days was the discovery
rounding kept in the slate title.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml

from sim_core.bake import bake_film
from sim_core.spec_schema import load_spec
from verify.verify_spec import verify_spec
from verify.verify_truth import verify_truth

REPO_ROOT = Path(__file__).resolve().parent.parent
SPEC_PATH = REPO_ROOT / "films" / "2021-ph27-shortest-year" / "spec.yaml"
SCRIPT_PATH = REPO_ROOT / "films" / "2021-ph27-shortest-year" / "SCRIPT.md"

# Published values (MPC / JPL elements; de la Fuente Marcos 2021).
A_AU = 0.4617
ECC = 0.7116
Q_AU = 0.1331
Q_APHELION_AU = 0.7903
P_DAYS = 114.6
SPAN_DAYS = 3.0 * 365.25
AU_YR_TO_KMS = 4.740470463  # 1 AU/yr in km/s


def test_ph27_spec_loads_and_gate_a_passes() -> None:
    spec = load_spec(SPEC_PATH)
    assert spec.schema_version == 2
    assert spec.slug == "2021-ph27-shortest-year"
    assert spec.duration_sec == 30.0
    assert spec.fps == 30
    assert len(spec.actors) == 1
    assert spec.actors[0].kind == "kepler_bodies"
    assert [b["name"] for b in spec.actors[0].bodies] == [
        "Sun",
        "2021 PH27",
        "Mercury reference",
        "Venus reference",
        "Earth reference",
    ]
    gate_a = verify_spec(SPEC_PATH, script_path=SCRIPT_PATH)
    assert gate_a.passed, f"Gate A failed: {gate_a.errors}"


def test_ph27_bake_laps_and_distances(tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    summary = bake_film(SPEC_PATH, out_dir)
    assert summary["num_frames"] == 900
    assert summary["actors_count"] == 1

    gate_b1 = verify_truth(out_dir, spec_path=SPEC_PATH)
    assert gate_b1.passed, f"Gate B1 failed: {gate_b1.errors}"

    with np.load(out_dir / "truth_frames.npz", allow_pickle=False) as data:
        pos = data["actor_laps_scene_xyz"]
        assert pos.shape == (900, 5, 3)
        pos_au = data["actor_laps_pos_au"]
        assert pos_au.shape == (900, 5, 3)
        t_yr = np.asarray(data["t_yr"], dtype=np.float64)
        # The Sun stays at the origin (1e-12 AU semi-major axis).
        assert np.max(np.linalg.norm(pos[:, 0, :], axis=1)) < 0.01
        # 2021 PH27 distances match the published orbit elements.
        r_ph27 = np.linalg.norm(pos_au[:, 1, :], axis=1)
        assert abs(float(np.min(r_ph27)) - Q_AU) < 0.001
        assert abs(float(np.max(r_ph27)) - Q_APHELION_AU) < 0.001
        # It starts at aphelion and dives inside Mercury's perihelion.
        assert abs(float(r_ph27[0]) - Q_APHELION_AU) < 0.001
        r_mercury = np.linalg.norm(pos_au[:, 2, :], axis=1)
        assert float(np.min(r_ph27)) < float(np.min(r_mercury))
        # Venus and Earth rings drawn true.
        r_venus = np.linalg.norm(pos_au[:, 3, :], axis=1)
        r_earth = np.linalg.norm(pos_au[:, 4, :], axis=1)
        assert abs(float(np.mean(r_venus)) - 0.723332) < 0.01
        assert abs(float(np.mean(r_earth)) - 1.0) < 0.02
        # Peak speed: vis-viva on the elements gives 106.8 km/s at
        # perihelion. The frame gradient (1.22 days per frame)
        # under-reads the sharp peak, so it is checked loosely.
        v_peri = 29.7847 * float(np.sqrt(2.0 / Q_AU - 1.0 / A_AU))
        assert abs(v_peri - 106.8) < 0.5
        vel_au_yr = np.gradient(pos_au[:, 1, :], t_yr, axis=0, edge_order=1)
        speed_kms = np.linalg.norm(vel_au_yr, axis=1) * AU_YR_TO_KMS
        assert float(np.max(speed_kms)) > 100.0
        # Lap counts over the three-Earth-year span, from periods.
        assert abs(SPAN_DAYS / P_DAYS - 9.6) < 0.05
        assert abs(SPAN_DAYS / 87.969 - 12.5) < 0.05
        assert abs(SPAN_DAYS / 224.701 - 4.9) < 0.05
        # Perihelion passages inside the film: 9 or 10 full dives.
        below = r_ph27 < 0.2
        entries = int(np.count_nonzero(below[1:] & ~below[:-1]))
        assert 9 <= entries <= 10

    pkg = json.loads((out_dir / "scene_package.json").read_text(encoding="utf-8"))
    assert pkg["schema_version"] == 2
    assert pkg["actors"][0]["names"] == [
        "Sun",
        "2021 PH27",
        "Mercury reference",
        "Venus reference",
        "Earth reference",
    ]
    manifest = json.loads((out_dir / "frame_manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["frames"]) == 900


def test_ph27_spec_yaml_matches_repo_copy() -> None:
    raw = yaml.safe_load(SPEC_PATH.read_text(encoding="utf-8"))
    assert raw["actors"][0]["bodies"][1]["semi_major_au"] == 0.4617
    assert raw["actors"][0]["bodies"][1]["eccentricity"] == 0.7116
    assert raw["actors"][0]["bodies"][1]["period_yr"] == 0.3137183
    assert raw["actors"][0]["bodies"][1]["inclination_deg"] == 31.941
    assert raw["scale_map"]["units_per_phys"] == 8.0
