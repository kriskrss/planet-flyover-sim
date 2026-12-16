"""F3-23 Jupiter's Ganymede Flyby Record: Juno at 1,038 km.

Composable v2 spec, bake, and flyby truth: Ganymede at true
scale, Juno schematic arc with true closest point 3,672 km
from Ganymede's centre (1,038 km up, NASA June 2021) at
mid-film, Juice ring markers at 3,134 km (500 km altitude).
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
SPEC_PATH = REPO_ROOT / "films" / "juno-ganymede-flyby" / "spec.yaml"
SCRIPT_PATH = REPO_ROOT / "films" / "juno-ganymede-flyby" / "SCRIPT.md"
AU_KM = 149597870.7


def test_juno_ganymede_spec_loads_and_gate_a_passes() -> None:
    spec = load_spec(SPEC_PATH)
    assert spec.schema_version == 2
    assert spec.slug == "juno-ganymede-flyby"
    assert spec.duration_sec == 30.0
    assert spec.fps == 30
    names = [b["name"] for b in spec.actors[0].bodies]
    assert names[0] == "Ganymede"
    assert names[1] == "Juno"
    assert len(names) == 10
    gate_a = verify_spec(SPEC_PATH, script_path=SCRIPT_PATH)
    assert gate_a.passed, f"Gate A failed: {gate_a.errors}"


def test_juno_ganymede_bake_geometry(tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    summary = bake_film(SPEC_PATH, out_dir)
    assert summary["num_frames"] == 900
    gate_b1 = verify_truth(out_dir, spec_path=SPEC_PATH)
    assert gate_b1.passed, f"Gate B1 failed: {gate_b1.errors}"
    with np.load(out_dir / "truth_frames.npz", allow_pickle=False) as data:
        pos = data["actor_flyby_pos_au"]
        assert pos.shape == (900, 10, 3)
        r_km = [np.linalg.norm(pos[:, i, :], axis=1) * AU_KM for i in range(10)]
        assert np.max(r_km[0]) < 1.0
        # True published closest point at mid-film, never closer.
        assert abs(float(np.min(r_km[1])) - 3672.0) < 30.0
        assert 400 <= int(np.argmin(r_km[1])) <= 500
        assert float(r_km[1][0]) > 7000.0
        assert float(r_km[1][-1]) > 7000.0
        for i in range(2, 10):
            assert np.max(np.abs(r_km[i] - 3134.0)) < 5.0
    pkg = json.loads((out_dir / "scene_package.json").read_text(encoding="utf-8"))
    assert pkg["actors"][0]["names"][0] == "Ganymede"


def test_juno_ganymede_spec_yaml_values() -> None:
    raw = yaml.safe_load(SPEC_PATH.read_text(encoding="utf-8"))
    bodies = raw["actors"][0]["bodies"]
    assert bodies[1]["eccentricity"] == 0.541
    peri_km = bodies[1]["semi_major_au"] * (1 - bodies[1]["eccentricity"]) * AU_KM
    assert abs(peri_km - 3672.0) < 5.0
    assert raw["scale_map"]["units_per_phys"] == 150000.0
