"""F3-20 12P/Pons-Brooks: The Devil Comet's Outbursts, Counted.

Composable v2 spec, bake, and orbit truth: one 71.3-year orbit
(MPC elements a = 17.187 AU, e = 0.95457), aphelion about
33.6 AU, perihelion 0.78 AU. Phys unit is 1 AU, drawn at
0.5 scene units per AU.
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
SPEC_PATH = REPO_ROOT / "films" / "pons-brooks-outbursts" / "spec.yaml"
SCRIPT_PATH = REPO_ROOT / "films" / "pons-brooks-outbursts" / "SCRIPT.md"


def test_pons_brooks_spec_loads_and_gate_a_passes() -> None:
    spec = load_spec(SPEC_PATH)
    assert spec.schema_version == 2
    assert spec.slug == "pons-brooks-outbursts"
    assert spec.duration_sec == 30.0
    assert spec.fps == 30
    names = [b["name"] for b in spec.actors[0].bodies]
    assert names == ["Sun", "12P/Pons-Brooks", "Neptune reference"]
    gate_a = verify_spec(SPEC_PATH, script_path=SCRIPT_PATH)
    assert gate_a.passed, f"Gate A failed: {gate_a.errors}"


def test_pons_brooks_bake_geometry(tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    summary = bake_film(SPEC_PATH, out_dir)
    assert summary["num_frames"] == 900
    gate_b1 = verify_truth(out_dir, spec_path=SPEC_PATH)
    assert gate_b1.passed, f"Gate B1 failed: {gate_b1.errors}"
    with np.load(out_dir / "truth_frames.npz", allow_pickle=False) as data:
        pos = data["actor_orbit_scene_xyz"]
        assert pos.shape == (900, 3, 3)
        r = [np.linalg.norm(pos[:, i, :], axis=1) for i in range(3)]
        assert np.max(r[0]) < 1e-6
        # Comet: perihelion 0.7809 AU -> 0.390 units, aphelion
        # 33.59 AU -> 16.80 units, at 0.5 units per AU.
        assert abs(float(np.min(r[1])) - 0.390) < 0.02
        assert abs(float(np.max(r[1])) - 16.80) < 0.05
        # Neptune reference stays near 30.07 AU -> 15.04 units.
        assert abs(float(np.min(r[2])) - 15.04) < 0.2
        assert abs(float(np.max(r[2])) - 15.04) < 0.2
    pkg = json.loads((out_dir / "scene_package.json").read_text(encoding="utf-8"))
    assert pkg["actors"][0]["names"][1] == "12P/Pons-Brooks"


def test_pons_brooks_spec_yaml_values() -> None:
    raw = yaml.safe_load(SPEC_PATH.read_text(encoding="utf-8"))
    bodies = raw["actors"][0]["bodies"]
    assert bodies[1]["semi_major_au"] == 17.187
    assert bodies[1]["eccentricity"] == 0.95457
    assert bodies[1]["period_yr"] == 71.3
    assert raw["scale_map"]["units_per_phys"] == 0.5
