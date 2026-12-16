"""F3-19 Haumea: A Dwarf Planet Spinning in 3.9 Hours, With a Ring.

Composable v2 spec, bake, and ring truth: Haumea at the centre,
gold clumps on the measured ring radius of 2,287 km (Ortiz et al.,
Nature 2017). Phys unit is 1,000 km, drawn at 2.0 scene units.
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
SPEC_PATH = REPO_ROOT / "films" / "haumea-spinning-ring" / "spec.yaml"
SCRIPT_PATH = REPO_ROOT / "films" / "haumea-spinning-ring" / "SCRIPT.md"


def test_haumea_spec_loads_and_gate_a_passes() -> None:
    spec = load_spec(SPEC_PATH)
    assert spec.schema_version == 2
    assert spec.slug == "haumea-spinning-ring"
    assert spec.duration_sec == 30.0
    assert spec.fps == 30
    names = [b["name"] for b in spec.actors[0].bodies]
    assert names[0] == "Haumea"
    assert len(names) == 19
    gate_a = verify_spec(SPEC_PATH, script_path=SCRIPT_PATH)
    assert gate_a.passed, f"Gate A failed: {gate_a.errors}"


def test_haumea_bake_geometry(tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    summary = bake_film(SPEC_PATH, out_dir)
    assert summary["num_frames"] == 900
    gate_b1 = verify_truth(out_dir, spec_path=SPEC_PATH)
    assert gate_b1.passed, f"Gate B1 failed: {gate_b1.errors}"
    with np.load(out_dir / "truth_frames.npz", allow_pickle=False) as data:
        pos = data["actor_haumea-ring_scene_xyz"]
        assert pos.shape == (900, 19, 3)
        r = [np.linalg.norm(pos[:, i, :], axis=1) for i in range(19)]
        assert np.max(r[0]) < 1e-6
        for i in range(1, 19):
            assert abs(float(np.min(r[i])) - 4.574) < 0.002
            assert abs(float(np.max(r[i])) - 4.574) < 0.002
    pkg = json.loads((out_dir / "scene_package.json").read_text(encoding="utf-8"))
    assert pkg["actors"][0]["names"][0] == "Haumea"


def test_haumea_spec_yaml_values() -> None:
    raw = yaml.safe_load(SPEC_PATH.read_text(encoding="utf-8"))
    bodies = raw["actors"][0]["bodies"]
    assert bodies[0]["radius_units"] == 2.322
    assert all(b["semi_major_au"] == 2.287 for b in bodies[1:])
    assert raw["scale_map"]["units_per_phys"] == 2.0
