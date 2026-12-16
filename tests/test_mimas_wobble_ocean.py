"""F3-17 Mimas's Young Ocean, Proven by a Wobble.

Composable v2 spec, bake, and orbit truth: Saturn at true
scale, Mimas on its real orbit (185,539 km, e 0.0196).
The wobble and drift numbers live on the cards; the bake
holds the orbit geometry.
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
SPEC_PATH = REPO_ROOT / "films" / "mimas-wobble-ocean" / "spec.yaml"
SCRIPT_PATH = REPO_ROOT / "films" / "mimas-wobble-ocean" / "SCRIPT.md"
AU_KM = 149597870.7


def test_mimas_wobble_ocean_spec_loads_and_gate_a_passes() -> None:
    spec = load_spec(SPEC_PATH)
    assert spec.schema_version == 2
    assert spec.slug == "mimas-wobble-ocean"
    assert spec.duration_sec == 30.0
    assert spec.fps == 30
    assert [b["name"] for b in spec.actors[0].bodies] == ["Saturn", "Mimas"]
    gate_a = verify_spec(SPEC_PATH, script_path=SCRIPT_PATH)
    assert gate_a.passed, f"Gate A failed: {gate_a.errors}"


def test_mimas_wobble_ocean_bake_geometry(tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    summary = bake_film(SPEC_PATH, out_dir)
    assert summary["num_frames"] == 900
    gate_b1 = verify_truth(out_dir, spec_path=SPEC_PATH)
    assert gate_b1.passed, f"Gate B1 failed: {gate_b1.errors}"
    with np.load(out_dir / "truth_frames.npz", allow_pickle=False) as data:
        pos = data["actor_wobble_pos_au"]
        assert pos.shape == (900, 2, 3)
        r_km = [np.linalg.norm(pos[:, i, :], axis=1) * AU_KM for i in range(2)]
        assert np.max(r_km[0]) < 1.0
        # Real orbit: a 185,539 km, e 0.0196, so distance stays
        # between periapsis and apoapsis.
        assert abs(float(np.min(r_km[1])) - 185539.0 * (1 - 0.0196)) < 600.0
        assert abs(float(np.max(r_km[1])) - 185539.0 * (1 + 0.0196)) < 600.0
    pkg = json.loads((out_dir / "scene_package.json").read_text(encoding="utf-8"))
    assert pkg["actors"][0]["names"] == ["Saturn", "Mimas"]


def test_mimas_wobble_ocean_spec_yaml_values() -> None:
    raw = yaml.safe_load(SPEC_PATH.read_text(encoding="utf-8"))
    bodies = raw["actors"][0]["bodies"]
    assert bodies[1]["eccentricity"] == 0.0196
    a_km = bodies[1]["semi_major_au"] * AU_KM
    assert abs(a_km - 185539.0) < 5.0
    assert raw["scale_map"]["units_per_phys"] == 5600.0
