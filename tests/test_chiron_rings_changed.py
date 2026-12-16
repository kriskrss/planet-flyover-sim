"""F2-19 Chiron's Rings Changed Between Occultations.

Composable v2 sim at true scale, overlaying occultation epochs:
Chiron (volume equivalent radius about 98 km) at the centre,
2011 material at 324 km, 2022 outer concentration at 423 km with
disk edge near 580 km, 2023 rings at 273 and 438 km drawn (the
325 km middle ring falls on the 324 km circle). Ortiz et al.,
A&A 2015 and 2023; Sickafoose et al., PSJ 2023; Pereira et al.,
ApJL 2025.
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
SPEC_PATH = REPO_ROOT / "films" / "chiron-rings-changed" / "spec.yaml"
SCRIPT_PATH = REPO_ROOT / "films" / "chiron-rings-changed" / "SCRIPT.md"

CHIRON_RADIUS_KM = 98.0
R_2011_KM = 324.0
R_2022_OUTER_KM = 423.0
DISK_2022_KM = 580.0
R_2023_INNER_KM = 273.0
R_2023_MIDDLE_KM = 325.0
R_2023_OUTER_KM = 438.0
MASS_KG = 4.8e18
G = 6.67430e-11


def period_hours(a_km: float) -> float:
    return 2.0 * math.pi * math.sqrt((a_km * 1e3) ** 3 / (G * MASS_KG)) / 3600.0


def test_chiron_spec_loads_and_gate_a_passes() -> None:
    spec = load_spec(SPEC_PATH)
    assert spec.schema_version == 2
    assert spec.slug == "chiron-rings-changed"
    assert spec.duration_sec == 30.0
    assert spec.fps == 30
    assert [a.kind for a in spec.actors] == [
        "kepler_bodies",
        "kepler_bodies",
        "kepler_bodies",
        "reference_geometry",
    ]
    gate_a = verify_spec(SPEC_PATH, script_path=SCRIPT_PATH)
    assert gate_a.passed, f"Gate A failed: {gate_a.errors}"


def test_chiron_numbers() -> None:
    # Epoch ordering: 2023 inner inside 2011/2022-middle inside
    # 2022 outer inside 2023 outer inside the 2022 disk edge.
    assert R_2023_INNER_KM < R_2011_KM < R_2022_OUTER_KM
    assert R_2022_OUTER_KM < R_2023_OUTER_KM < DISK_2022_KM
    # The 2023 middle ring falls on the 2011 circle within errors.
    assert abs(R_2023_MIDDLE_KM - R_2011_KM) <= 10.0
    # 218 km is an old body diameter, never a ring radius here.
    assert R_2011_KM > 218.0
    assert abs(2.0 * CHIRON_RADIUS_KM - 196.0) < 1e-9
    # Periods from the mass estimate.
    assert abs(period_hours(R_2011_KM) - 18.0) < 0.1
    assert abs(period_hours(R_2023_INNER_KM) - 13.9) < 0.1
    assert abs(period_hours(R_2023_OUTER_KM) - 28.3) < 0.1


def test_chiron_bake_layout(tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    summary = bake_film(SPEC_PATH, out_dir)
    assert summary["num_frames"] == 900
    assert summary["actors_count"] == 4

    gate_b1 = verify_truth(out_dir, spec_path=SPEC_PATH)
    assert gate_b1.passed, f"Gate B1 failed: {gate_b1.errors}"

    raw = yaml.safe_load(SPEC_PATH.read_text(encoding="utf-8"))
    a2011 = raw["actors"][0]["bodies"]
    a2022 = raw["actors"][1]["bodies"]
    a2023 = raw["actors"][2]["bodies"]
    # True radii at 2.0 scene units per 100 km (scene = km / 50).
    assert abs(a2011[0]["radius_units"] - CHIRON_RADIUS_KM / 50.0) < 1e-9
    assert all(abs(b["semi_major_au"] - R_2011_KM / 100.0) < 1e-9 for b in a2011[1:])
    assert all(abs(b["semi_major_au"] - R_2022_OUTER_KM / 100.0) < 1e-9 for b in a2022)
    assert all(abs(b["semi_major_au"] - R_2023_INNER_KM / 100.0) < 1e-9 for b in a2023[:10])
    assert all(abs(b["semi_major_au"] - R_2023_OUTER_KM / 100.0) < 1e-9 for b in a2023[10:])
    # Disk dashed circle at its true scene radius.
    assert abs(raw["actors"][3]["radius_units"] - DISK_2022_KM / 50.0) < 1e-9
    # Periods in the spec match Kepler's third law for the mass.
    assert abs(a2011[1]["period_yr"] * 365.25 * 24.0 - period_hours(R_2011_KM)) < 0.01
    assert abs(a2023[0]["period_yr"] * 365.25 * 24.0 - period_hours(R_2023_INNER_KM)) < 0.01

    with np.load(out_dir / "truth_frames.npz", allow_pickle=False) as data:
        pos = data["actor_chiron-2011_scene_xyz"]
        assert pos.shape[0] == 900
        assert float(np.max(np.abs(pos[:, 0, :]))) < 0.01
        r = np.linalg.norm(pos[:, 1:, :2], axis=2)
        assert float(np.max(np.abs(r - R_2011_KM / 50.0))) < 0.01
        # Clumps actually move: two laps in the film.
        assert float(np.linalg.norm(pos[-1, 1, :] - pos[0, 1, :])) > 0.01
        pos3 = data["actor_chiron-2023_scene_xyz"]
        r3 = np.linalg.norm(pos3[:, :10, :2], axis=2)
        assert float(np.max(np.abs(r3 - R_2023_INNER_KM / 50.0))) < 0.01
        r3o = np.linalg.norm(pos3[:, 10:, :2], axis=2)
        assert float(np.max(np.abs(r3o - R_2023_OUTER_KM / 50.0))) < 0.01

    pkg = json.loads((out_dir / "scene_package.json").read_text(encoding="utf-8"))
    assert pkg["schema_version"] == 2
    assert len(pkg["actors"]) == 4
    manifest = json.loads((out_dir / "frame_manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["frames"]) == 900
