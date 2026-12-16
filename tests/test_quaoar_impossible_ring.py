"""F2-18 Quaoar's Impossible Ring: 4,057 km from the centre.

Composable v2 sim at true scale: Quaoar (radius 543 km) at the
centre, Roche limit circle at 1,780 km, ring Q2R at 2,520 km and
ring Q1R at 4,057 km. Morgado et al., Nature 2023; Pereira et al.,
Astronomy and Astrophysics 2023.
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
SPEC_PATH = REPO_ROOT / "films" / "quaoar-impossible-ring" / "spec.yaml"
SCRIPT_PATH = REPO_ROOT / "films" / "quaoar-impossible-ring" / "SCRIPT.md"

QUAOAR_RADIUS_KM = 543.0
ROCHE_KM = 1780.0
Q2R_KM = 2520.0
Q1R_KM = 4057.0
MASS_KG = 1.212e21
G = 6.67430e-11


def period_days(a_km: float) -> float:
    return 2.0 * math.pi * math.sqrt((a_km * 1e3) ** 3 / (G * MASS_KG)) / 86400.0


def test_quaoar_spec_loads_and_gate_a_passes() -> None:
    spec = load_spec(SPEC_PATH)
    assert spec.schema_version == 2
    assert spec.slug == "quaoar-impossible-ring"
    assert spec.duration_sec == 30.0
    assert spec.fps == 30
    assert [a.kind for a in spec.actors] == [
        "kepler_bodies",
        "kepler_bodies",
        "reference_geometry",
    ]
    gate_a = verify_spec(SPEC_PATH, script_path=SCRIPT_PATH)
    assert gate_a.passed, f"Gate A failed: {gate_a.errors}"


def test_quaoar_numbers() -> None:
    # The ring is about 7.5 Quaoar radii out, not seven Roche limits.
    assert abs(Q1R_KM / QUAOAR_RADIUS_KM - 7.47) < 0.01
    assert abs(Q1R_KM / ROCHE_KM - 2.28) < 0.01
    # Both rings sit outside the classical Roche limit.
    assert Q2R_KM > ROCHE_KM
    assert Q1R_KM > Q2R_KM
    # Periods from the measured mass; Weywot check validates the mass.
    assert abs(period_days(Q1R_KM) - 2.09) < 0.01
    assert abs(period_days(Q2R_KM) - 1.02) < 0.01
    assert abs(period_days(13309.0) - 12.43) < 0.05


def test_quaoar_bake_layout(tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    summary = bake_film(SPEC_PATH, out_dir)
    assert summary["num_frames"] == 900
    assert summary["actors_count"] == 3

    gate_b1 = verify_truth(out_dir, spec_path=SPEC_PATH)
    assert gate_b1.passed, f"Gate B1 failed: {gate_b1.errors}"

    raw = yaml.safe_load(SPEC_PATH.read_text(encoding="utf-8"))
    q1r_bodies = raw["actors"][0]["bodies"]
    q2r_bodies = raw["actors"][1]["bodies"]
    # True radii at 2.0 scene units per 1,000 km.
    assert abs(q1r_bodies[0]["radius_units"] - QUAOAR_RADIUS_KM / 500.0) < 1e-9
    assert all(abs(b["semi_major_au"] - Q1R_KM / 1000.0) < 1e-9 for b in q1r_bodies[1:])
    assert all(abs(b["semi_major_au"] - Q2R_KM / 1000.0) < 1e-9 for b in q2r_bodies)
    # Roche dashed circle at its true scene radius.
    assert abs(raw["actors"][2]["radius_units"] - ROCHE_KM / 500.0) < 1e-9
    # Periods in the spec match Kepler's third law for the mass.
    assert abs(q1r_bodies[1]["period_yr"] * 365.25 - period_days(Q1R_KM)) < 0.01
    assert abs(q2r_bodies[0]["period_yr"] * 365.25 - period_days(Q2R_KM)) < 0.01

    with np.load(out_dir / "truth_frames.npz", allow_pickle=False) as data:
        pos = data["actor_quaoar-q1r_scene_xyz"]
        assert pos.shape[0] == 900
        # Quaoar stays at the centre.
        assert float(np.max(np.abs(pos[:, 0, :]))) < 0.01
        # Q1R clumps stay on the true circle, scene radius 8.114.
        r = np.linalg.norm(pos[:, 1:, :2], axis=2)
        assert float(np.max(np.abs(r - Q1R_KM / 500.0))) < 0.01
        # Clumps actually move: two laps in the film.
        assert float(np.linalg.norm(pos[-1, 1, :] - pos[0, 1, :])) > 0.1
        pos2 = data["actor_quaoar-q2r_scene_xyz"]
        r2 = np.linalg.norm(pos2[:, :, :2], axis=2)
        assert float(np.max(np.abs(r2 - Q2R_KM / 500.0))) < 0.01

    pkg = json.loads((out_dir / "scene_package.json").read_text(encoding="utf-8"))
    assert pkg["schema_version"] == 2
    assert len(pkg["actors"]) == 3
    manifest = json.loads((out_dir / "frame_manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["frames"]) == 900
