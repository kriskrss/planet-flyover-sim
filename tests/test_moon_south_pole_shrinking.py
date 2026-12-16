"""F3-22 The Moon's South Pole Is Shrinking.

Composable v2 spec, bake, and chart truth: chart centred on the
de Gerlache scarp, strong-shaking ring markers at 40 km
(4.0 scene units at 0.1 units per km), light-shaking ring
markers at 50 km (5.0 units), south pole marker inside the
published bound of less than 60 km from the scarp.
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
SPEC_PATH = REPO_ROOT / "films" / "moon-south-pole-shrinking" / "spec.yaml"
SCRIPT_PATH = REPO_ROOT / "films" / "moon-south-pole-shrinking" / "SCRIPT.md"


def test_moon_south_pole_spec_loads_and_gate_a_passes() -> None:
    spec = load_spec(SPEC_PATH)
    assert spec.schema_version == 2
    assert spec.slug == "moon-south-pole-shrinking"
    assert spec.duration_sec == 30.0
    assert spec.fps == 30
    names = [b["name"] for b in spec.actors[0].bodies]
    assert names[0] == "de Gerlache scarp"
    assert names[-1] == "South pole marker"
    assert len(names) == 18
    gate_a = verify_spec(SPEC_PATH, script_path=SCRIPT_PATH)
    assert gate_a.passed, f"Gate A failed: {gate_a.errors}"


def test_moon_south_pole_bake_geometry(tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    summary = bake_film(SPEC_PATH, out_dir)
    assert summary["num_frames"] == 900
    gate_b1 = verify_truth(out_dir, spec_path=SPEC_PATH)
    assert gate_b1.passed, f"Gate B1 failed: {gate_b1.errors}"
    with np.load(out_dir / "truth_frames.npz", allow_pickle=False) as data:
        pos = data["actor_south_pole_scene_xyz"]
        assert pos.shape == (900, 18, 3)
        r = [np.linalg.norm(pos[:, i, :], axis=1) for i in range(18)]
        assert np.max(r[0]) < 1e-6
        for i in range(1, 9):
            assert abs(float(np.mean(r[i])) - 4.0) < 0.05
        for i in range(9, 17):
            assert abs(float(np.mean(r[i])) - 5.0) < 0.05
        assert float(np.mean(r[17])) < 6.0
    pkg = json.loads((out_dir / "scene_package.json").read_text(encoding="utf-8"))
    assert pkg["actors"][0]["names"][0] == "de Gerlache scarp"


def test_moon_south_pole_spec_yaml_values() -> None:
    raw = yaml.safe_load(SPEC_PATH.read_text(encoding="utf-8"))
    bodies = raw["actors"][0]["bodies"]
    assert bodies[1]["semi_major_au"] == 40.0
    assert bodies[9]["semi_major_au"] == 50.0
    assert bodies[17]["semi_major_au"] < 60.0
    assert raw["scale_map"]["units_per_phys"] == 0.1
