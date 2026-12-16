"""F3-14 BepiColombo: Six Flybys, Then Orbit at 295 km.

Composable v2 spec, bake, and cruise truth: Mercury, Venus and
Earth at true relative radii (0.387, 0.723, 1.000 AU) and
periods; the BepiColombo marker on its schematic braking
ellipse (a 0.65 AU, e 0.40). Live status at build: insertion
21 Nov 2026, MPO/Mio separation 9 Dec 2026.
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
SPEC_PATH = REPO_ROOT / "films" / "bepicolombo-six-flybys" / "spec.yaml"
SCRIPT_PATH = REPO_ROOT / "films" / "bepicolombo-six-flybys" / "SCRIPT.md"


def test_bepicolombo_spec_loads_and_gate_a_passes() -> None:
    spec = load_spec(SPEC_PATH)
    assert spec.schema_version == 2
    assert spec.slug == "bepicolombo-six-flybys"
    assert spec.duration_sec == 30.0
    assert spec.fps == 30
    assert [b["name"] for b in spec.actors[0].bodies] == [
        "Sun", "Mercury", "Venus", "Earth", "BepiColombo",
    ]
    gate_a = verify_spec(SPEC_PATH, script_path=SCRIPT_PATH)
    assert gate_a.passed, f"Gate A failed: {gate_a.errors}"


def test_bepicolombo_bake_orbits(tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    summary = bake_film(SPEC_PATH, out_dir)
    assert summary["num_frames"] == 900
    gate_b1 = verify_truth(out_dir, spec_path=SPEC_PATH)
    assert gate_b1.passed, f"Gate B1 failed: {gate_b1.errors}"
    with np.load(out_dir / "truth_frames.npz", allow_pickle=False) as data:
        pos = data["actor_cruise_pos_au"]
        assert pos.shape == (900, 5, 3)
        r = [np.linalg.norm(pos[:, i, :], axis=1) for i in range(5)]
        assert np.max(np.abs(r[1] - 0.387)) < 0.001
        assert np.max(np.abs(r[2] - 0.723)) < 0.001
        assert np.max(np.abs(r[3] - 1.0)) < 0.001
        # Schematic ellipse: perihelion 0.39 AU, aphelion 0.91 AU.
        assert abs(float(np.min(r[4])) - 0.39) < 0.01
        assert abs(float(np.max(r[4])) - 0.91) < 0.01
    pkg = json.loads((out_dir / "scene_package.json").read_text(encoding="utf-8"))
    assert pkg["actors"][0]["names"] == [
        "Sun", "Mercury", "Venus", "Earth", "BepiColombo",
    ]


def test_bepicolombo_spec_yaml_values() -> None:
    raw = yaml.safe_load(SPEC_PATH.read_text(encoding="utf-8"))
    bodies = raw["actors"][0]["bodies"]
    assert bodies[1]["semi_major_au"] == 0.387
    assert bodies[4]["semi_major_au"] == 0.65
    assert bodies[4]["eccentricity"] == 0.40
    assert raw["scale_map"]["units_per_phys"] == 3.2
