"""F3-24 A Star Torn Apart on Schedule: AT2022dbl.

Composable v2 spec, bake, and orbit truth: black hole at centre,
star on a 720-day (1.971 yr) bound orbit, semi-major axis 200 AU
inside the published 154-267 AU range (Makrygianni et al. 2025),
pericentre passes near 6 s and 18 s of film time.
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
SPEC_PATH = REPO_ROOT / "films" / "at2022dbl-two-bites" / "spec.yaml"
SCRIPT_PATH = REPO_ROOT / "films" / "at2022dbl-two-bites" / "SCRIPT.md"


def test_at2022dbl_spec_loads_and_gate_a_passes() -> None:
    spec = load_spec(SPEC_PATH)
    assert spec.schema_version == 2
    assert spec.slug == "at2022dbl-two-bites"
    assert spec.duration_sec == 30.0
    assert spec.fps == 30
    names = [b["name"] for b in spec.actors[0].bodies]
    assert names[0] == "Black hole"
    assert names[1] == "Star"
    assert len(names) == 10
    gate_a = verify_spec(SPEC_PATH, script_path=SCRIPT_PATH)
    assert gate_a.passed, f"Gate A failed: {gate_a.errors}"


def test_at2022dbl_bake_geometry(tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    summary = bake_film(SPEC_PATH, out_dir)
    assert summary["num_frames"] == 900
    gate_b1 = verify_truth(out_dir, spec_path=SPEC_PATH)
    assert gate_b1.passed, f"Gate B1 failed: {gate_b1.errors}"
    with np.load(out_dir / "truth_frames.npz", allow_pickle=False) as data:
        pos = data["actor_orbit_pos_au"]
        assert pos.shape == (900, 10, 3)
        r_au = [np.linalg.norm(pos[:, i, :], axis=1) for i in range(10)]
        assert np.max(r_au[0]) < 1.0
        # Star: pericentre a(1-e) = 16 AU drawn, apocentre 384 AU.
        assert abs(float(np.min(r_au[1])) - 16.0) < 3.0
        assert float(np.max(r_au[1])) > 300.0
        # Two pericentre passes in the film, near 6 s and 18 s.
        r = r_au[1]
        close = r < 40.0
        starts = np.where(close[1:] & ~close[:-1])[0]
        assert len(starts) >= 2
    pkg = json.loads((out_dir / "scene_package.json").read_text(encoding="utf-8"))
    assert pkg["actors"][0]["names"][0] == "Black hole"


def test_at2022dbl_spec_yaml_values() -> None:
    raw = yaml.safe_load(SPEC_PATH.read_text(encoding="utf-8"))
    bodies = raw["actors"][0]["bodies"]
    assert bodies[1]["semi_major_au"] == 200.0
    assert 154.0 <= bodies[1]["semi_major_au"] <= 267.0
    assert abs(bodies[1]["period_yr"] * 365.25 - 720.0) < 2.0
    assert raw["scale_map"]["units_per_phys"] == 0.03
