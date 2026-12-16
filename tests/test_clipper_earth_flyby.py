"""F3-16 Europa Clipper's Earth Flyby: 3 December 2026.

Composable v2 spec, bake, and flyby truth: Earth at true
scale, station ring at 6,771 km, Clipper schematic arc with
true closest point 9,599 km from Earth's centre (3,228 km
up, NASA 3 Dec 2026) at mid-film.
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
SPEC_PATH = REPO_ROOT / "films" / "clipper-earth-flyby" / "spec.yaml"
SCRIPT_PATH = REPO_ROOT / "films" / "clipper-earth-flyby" / "SCRIPT.md"
AU_KM = 149597870.7


def test_clipper_earth_flyby_spec_loads_and_gate_a_passes() -> None:
    spec = load_spec(SPEC_PATH)
    assert spec.schema_version == 2
    assert spec.slug == "clipper-earth-flyby"
    assert spec.duration_sec == 30.0
    assert spec.fps == 30
    assert [b["name"] for b in spec.actors[0].bodies] == [
        "Earth", "Station", "Clipper",
    ]
    gate_a = verify_spec(SPEC_PATH, script_path=SCRIPT_PATH)
    assert gate_a.passed, f"Gate A failed: {gate_a.errors}"


def test_clipper_earth_flyby_bake_geometry(tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    summary = bake_film(SPEC_PATH, out_dir)
    assert summary["num_frames"] == 900
    gate_b1 = verify_truth(out_dir, spec_path=SPEC_PATH)
    assert gate_b1.passed, f"Gate B1 failed: {gate_b1.errors}"
    with np.load(out_dir / "truth_frames.npz", allow_pickle=False) as data:
        pos = data["actor_flyby_pos_au"]
        assert pos.shape == (900, 3, 3)
        r_km = [np.linalg.norm(pos[:, i, :], axis=1) * AU_KM for i in range(3)]
        assert np.max(r_km[0]) < 1.0
        assert np.max(np.abs(r_km[1] - 6771.0)) < 5.0
        # True flown closest point at mid-film, never closer.
        assert abs(float(np.min(r_km[2])) - 9599.0) < 30.0
        assert 400 <= int(np.argmin(r_km[2])) <= 500
        assert float(r_km[2][0]) > 15000.0
        assert float(r_km[2][-1]) > 15000.0
    pkg = json.loads((out_dir / "scene_package.json").read_text(encoding="utf-8"))
    assert pkg["actors"][0]["names"] == ["Earth", "Station", "Clipper"]


def test_clipper_earth_flyby_spec_yaml_values() -> None:
    raw = yaml.safe_load(SPEC_PATH.read_text(encoding="utf-8"))
    bodies = raw["actors"][0]["bodies"]
    assert bodies[2]["eccentricity"] == 0.4667
    peri_km = bodies[2]["semi_major_au"] * (1 - bodies[2]["eccentricity"]) * AU_KM
    assert abs(peri_km - 9599.0) < 5.0
    assert raw["scale_map"]["units_per_phys"] == 60000.0
