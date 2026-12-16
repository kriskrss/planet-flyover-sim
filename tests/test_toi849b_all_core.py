"""F3-26 TOI-849 b: A Planet That Is All Core.

Composable v2 spec, bake, and orbit truth: star at centre, one
dense planet on an 18.4 hour orbit at 0.01598 AU
(Armstrong et al., Nature 2020).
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
SPEC_PATH = REPO_ROOT / "films" / "toi849b-all-core" / "spec.yaml"
SCRIPT_PATH = REPO_ROOT / "films" / "toi849b-all-core" / "SCRIPT.md"


def test_toi849b_spec_loads_and_gate_a_passes() -> None:
    spec = load_spec(SPEC_PATH)
    assert spec.schema_version == 2
    assert spec.slug == "toi849b-all-core"
    assert spec.duration_sec == 30.0
    assert spec.fps == 30
    names = [b["name"] for b in spec.actors[0].bodies]
    assert names == ["TOI-849 star", "TOI-849 b"]
    gate_a = verify_spec(SPEC_PATH, script_path=SCRIPT_PATH)
    assert gate_a.passed, f"Gate A failed: {gate_a.errors}"


def test_toi849b_bake_geometry(tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    summary = bake_film(SPEC_PATH, out_dir)
    assert summary["num_frames"] == 900
    gate_b1 = verify_truth(out_dir, spec_path=SPEC_PATH)
    assert gate_b1.passed, f"Gate B1 failed: {gate_b1.errors}"
    with np.load(out_dir / "truth_frames.npz", allow_pickle=False) as data:
        pos = data["actor_orbit_pos_au"]
        assert pos.shape == (900, 2, 3)
        r_au = [np.linalg.norm(pos[:, i, :], axis=1) for i in range(2)]
        assert np.max(r_au[0]) < 0.01
        assert abs(float(np.mean(r_au[1])) - 0.01598) < 0.002
        ang = np.unwrap(np.arctan2(pos[:, 1, 1], pos[:, 1, 0]))
        # About 14 orbits in 30 s at 0.001 yr/s.
        assert abs(float(ang[-1] - ang[0])) > 60.0
    pkg = json.loads((out_dir / "scene_package.json").read_text(encoding="utf-8"))
    assert pkg["actors"][0]["names"][0] == "TOI-849 star"


def test_toi849b_spec_yaml_values() -> None:
    raw = yaml.safe_load(SPEC_PATH.read_text(encoding="utf-8"))
    bodies = raw["actors"][0]["bodies"]
    period_hours = bodies[1]["period_yr"] * 365.25 * 24.0
    assert abs(period_hours - 18.37) < 0.1
    assert bodies[1]["semi_major_au"] == 0.01598
    assert raw["scale_map"]["units_per_phys"] == 300.0
