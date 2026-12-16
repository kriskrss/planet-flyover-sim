"""F2-17 Lucy's Dinkinesh Surprise: a moon that is two moons.

Composable v2 sim at true scale: Dinkinesh (719 m) at the centre,
Selam's two touching lobes (212 m and 234 m) circling 3.11 km out
with a 52.67 h period. Levison et al., Nature 2024. Lucy closest
approach 430.629 km on 1 November 2023.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import yaml

from sim_core.bake import bake_film
from sim_core.spec_schema import load_spec
from verify.verify_spec import verify_spec
from verify.verify_truth import verify_truth

REPO_ROOT = Path(__file__).resolve().parent.parent
SPEC_PATH = REPO_ROOT / "films" / "lucy-dinkinesh" / "spec.yaml"
SCRIPT_PATH = REPO_ROOT / "films" / "lucy-dinkinesh" / "SCRIPT.md"

DINKINESH_DIAMETER_M = 719.0
INNER_LOBE_DIAMETER_M = 212.0
OUTER_LOBE_DIAMETER_M = 234.0
ORBIT_RADIUS_KM = 3.11
PERIOD_H = 52.67
CLOSEST_APPROACH_KM = 430.629


def test_lucy_dinkinesh_spec_loads_and_gate_a_passes() -> None:
    spec = load_spec(SPEC_PATH)
    assert spec.schema_version == 2
    assert spec.slug == "lucy-dinkinesh"
    assert spec.duration_sec == 30.0
    assert spec.fps == 30
    assert len(spec.actors) == 1
    assert spec.actors[0].kind == "kepler_bodies"
    names = [b["name"] for b in spec.actors[0].bodies]
    assert names == ["Dinkinesh", "Selam inner lobe", "Selam outer lobe"]
    gate_a = verify_spec(SPEC_PATH, script_path=SCRIPT_PATH)
    assert gate_a.passed, f"Gate A failed: {gate_a.errors}"


def test_lucy_dinkinesh_numbers() -> None:
    # Contact: lobe centres are one sum-of-radii apart.
    centre_sep_m = (INNER_LOBE_DIAMETER_M + OUTER_LOBE_DIAMETER_M) / 2.0
    assert centre_sep_m == 223.0
    # The measured diameter is not the 790 m pre-encounter estimate.
    assert DINKINESH_DIAMETER_M < 790.0
    assert abs(CLOSEST_APPROACH_KM - 431.0) < 0.5
    # 1.5 laps of 52.67 h in the 30 s film.
    assert abs(1.5 * PERIOD_H - 79.005) < 0.01


def test_lucy_dinkinesh_bake_layout(tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    summary = bake_film(SPEC_PATH, out_dir)
    assert summary["num_frames"] == 900
    assert summary["actors_count"] == 1

    gate_b1 = verify_truth(out_dir, spec_path=SPEC_PATH)
    assert gate_b1.passed, f"Gate B1 failed: {gate_b1.errors}"

    raw = yaml.safe_load(SPEC_PATH.read_text(encoding="utf-8"))
    bodies = raw["actors"][0]["bodies"]
    # True radii at 2.0 scene units per kilometre.
    assert abs(bodies[0]["radius_units"] - DINKINESH_DIAMETER_M / 1000.0) < 1e-9
    assert abs(bodies[1]["radius_units"] - INNER_LOBE_DIAMETER_M / 1000.0) < 1e-9
    assert abs(bodies[2]["radius_units"] - OUTER_LOBE_DIAMETER_M / 1000.0) < 1e-9
    # Lobe orbit radii straddle the 3.11 km separation by half the
    # 223 m centre separation, so the lobes touch.
    assert abs((bodies[1]["semi_major_au"] + bodies[2]["semi_major_au"]) / 2.0 - ORBIT_RADIUS_KM) < 1e-9
    assert abs(bodies[2]["semi_major_au"] - bodies[1]["semi_major_au"] - 0.223) < 1e-9
    # Same period, same phase: the pair stays in contact, tidally locked.
    assert bodies[1]["period_yr"] == bodies[2]["period_yr"]
    assert bodies[1]["m0_deg"] == bodies[2]["m0_deg"]
    assert abs(bodies[1]["period_yr"] * 24.0 * 365.25 - PERIOD_H) < 0.01

    with np.load(out_dir / "truth_frames.npz", allow_pickle=False) as data:
        pos = data["actor_dinkinesh-system_scene_xyz"]
        assert pos.shape == (900, 3, 3)
        # Dinkinesh stays at the centre.
        assert float(np.max(np.abs(pos[:, 0, :]))) < 0.01
        # Lobe centre separation stays 0.446 scene units (223 m).
        sep = np.linalg.norm(pos[:, 2, :] - pos[:, 1, :], axis=1)
        assert float(np.max(np.abs(sep - 0.446))) < 0.01
        # Selam actually moves: start and end positions differ.
        assert float(np.linalg.norm(pos[-1, 1, :] - pos[0, 1, :])) > 1.0

    pkg = json.loads((out_dir / "scene_package.json").read_text(encoding="utf-8"))
    assert pkg["schema_version"] == 2
    assert len(pkg["actors"][0]["names"]) == 3
    manifest = json.loads((out_dir / "frame_manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["frames"]) == 900
