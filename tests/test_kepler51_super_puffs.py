"""F3-25 Kepler-51's Three Super-Puffs.

Composable v2 spec, bake, and orbit truth: star at centre, three
super-puffs on 45/85/130 day orbits at 0.2514/0.384/0.509 AU
(Masuda et al. 2024), planet discs at true relative radius.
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
SPEC_PATH = REPO_ROOT / "films" / "kepler51-super-puffs" / "spec.yaml"
SCRIPT_PATH = REPO_ROOT / "films" / "kepler51-super-puffs" / "SCRIPT.md"


def test_kepler51_spec_loads_and_gate_a_passes() -> None:
    spec = load_spec(SPEC_PATH)
    assert spec.schema_version == 2
    assert spec.slug == "kepler51-super-puffs"
    assert spec.duration_sec == 30.0
    assert spec.fps == 30
    names = [b["name"] for b in spec.actors[0].bodies]
    assert names == ["Kepler-51 star", "Kepler-51 b", "Kepler-51 c", "Kepler-51 d"]
    gate_a = verify_spec(SPEC_PATH, script_path=SCRIPT_PATH)
    assert gate_a.passed, f"Gate A failed: {gate_a.errors}"


def test_kepler51_bake_geometry(tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    summary = bake_film(SPEC_PATH, out_dir)
    assert summary["num_frames"] == 900
    gate_b1 = verify_truth(out_dir, spec_path=SPEC_PATH)
    assert gate_b1.passed, f"Gate B1 failed: {gate_b1.errors}"
    with np.load(out_dir / "truth_frames.npz", allow_pickle=False) as data:
        pos = data["actor_orbit_pos_au"]
        assert pos.shape == (900, 4, 3)
        r_au = [np.linalg.norm(pos[:, i, :], axis=1) for i in range(4)]
        assert np.max(r_au[0]) < 0.01
        for i, a in enumerate([0.2514, 0.384, 0.509], start=1):
            assert abs(float(np.mean(r_au[i])) - a) < 0.03
        # Inner planet moves fastest: most angular travel.
        def travel(i: int) -> float:
            ang = np.unwrap(np.arctan2(pos[:, i, 1], pos[:, i, 0]))
            return abs(float(ang[-1] - ang[0]))
        assert travel(1) > travel(2) > travel(3)
    pkg = json.loads((out_dir / "scene_package.json").read_text(encoding="utf-8"))
    assert pkg["actors"][0]["names"][0] == "Kepler-51 star"


def test_kepler51_spec_yaml_values() -> None:
    raw = yaml.safe_load(SPEC_PATH.read_text(encoding="utf-8"))
    bodies = raw["actors"][0]["bodies"]
    periods_days = [b["period_yr"] * 365.25 for b in bodies[1:]]
    assert abs(periods_days[0] - 45.15) < 1.0
    assert abs(periods_days[1] - 85.31) < 1.0
    assert abs(periods_days[2] - 130.18) < 1.0
    radii = [b["radius_units"] for b in bodies[1:]]
    assert radii[2] > radii[0] > radii[1]  # d widest, then b, then c
    assert raw["scale_map"]["units_per_phys"] == 12.0
