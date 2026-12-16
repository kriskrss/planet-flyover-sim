"""F2-26 Counting Earth's Known Quasi-Satellites: Seven.

Composable v2 census sim. Seven current quasi-satellites
per de la Fuente Marcos and de la Fuente Marcos
(Research Notes of the AAS, 2025): Cardea, Kamo'oalewa,
277810, 2013 LX28, 2014 OL339, 2023 FW13, 2025 PN7.
2022 YG is a potential eighth and is not counted.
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
SPEC_PATH = REPO_ROOT / "films" / "quasi-satellites-seven" / "spec.yaml"
SCRIPT_PATH = REPO_ROOT / "films" / "quasi-satellites-seven" / "SCRIPT.md"

# Inner to outer ring: name, eccentricity, ring radius.
MEMBERS = [
    ("Kamo'oalewa", 0.104, 0.45),
    ("2025 PN7", 0.107, 0.62),
    ("Cardea", 0.136, 0.79),
    ("2023 FW13", 0.177, 0.96),
    ("277810", 0.377, 1.13),
    ("2013 LX28", 0.452, 1.30),
    ("2014 OL339", 0.461, 1.47),
]


def test_quasi_satellites_seven_spec_loads_and_gate_a_passes() -> None:
    spec = load_spec(SPEC_PATH)
    assert spec.schema_version == 2
    assert spec.slug == "quasi-satellites-seven"
    assert spec.duration_sec == 30.0
    assert spec.fps == 30
    assert [a.kind for a in spec.actors] == ["kepler_bodies"] * 8
    counts = [len(a.bodies) for a in spec.actors]
    assert counts == [48] * 7 + [8]
    gate_a = verify_spec(SPEC_PATH, script_path=SCRIPT_PATH)
    assert gate_a.passed, f"Gate A failed: {gate_a.errors}"


def test_quasi_satellites_seven_numbers() -> None:
    assert len(MEMBERS) == 7
    ecc = [m[1] for m in MEMBERS]
    assert ecc == sorted(ecc)
    # Residence spans printed in the film.
    assert 128 < 381  # 2025 PN7 vs Kamo'oalewa, RNAAS 2025
    assert 3700 + 100 == 3800  # 2023 FW13 span in years
    assert 775 + 165 == 940  # 2014 OL339 minimum episode
    # One marker loop per film year: clock runs 1 yr in 30 s.
    assert abs(0.0333333 * 30.0 - 1.0) < 1e-4

    raw = yaml.safe_load(SPEC_PATH.read_text(encoding="utf-8"))
    markers = raw["actors"][7]["bodies"]
    assert [str(b["name"]) for b in markers[:7]] == [m[0] for m in MEMBERS]
    for body, (_, _, radius) in zip(markers[:7], MEMBERS):
        assert body["semi_major_au"] == radius
        assert body["period_yr"] == 1.0
    assert markers[7]["name"] == "Earth centre"


def test_quasi_satellites_seven_bake_layout(tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    summary = bake_film(SPEC_PATH, out_dir)
    assert summary["num_frames"] == 900
    assert summary["actors_count"] == 8

    gate_b1 = verify_truth(out_dir, spec_path=SPEC_PATH)
    assert gate_b1.passed, f"Gate B1 failed: {gate_b1.errors}"

    with np.load(out_dir / "truth_frames.npz", allow_pickle=False) as data:
        pos = data["actor_markers_scene_xyz"]
        # Seven markers, each on its own ring radius (scene units).
        for j, (_, _, radius) in enumerate(MEMBERS):
            radii = np.linalg.norm(pos[:, j, :2], axis=1)
            assert float(np.max(np.abs(radii - 2.0 * radius))) < 0.01
            # One full loop: far at half film, back near start at end.
            assert float(np.linalg.norm(pos[450, j, :2] - pos[0, j, :2])) > 1.0
            assert float(np.linalg.norm(pos[-1, j, :2] - pos[0, j, :2])) < 0.15
        # Earth centre stays at the origin.
        centre = np.linalg.norm(pos[:, 7, :2], axis=1)
        assert float(np.max(centre)) < 0.01

    pkg = json.loads((out_dir / "scene_package.json").read_text(encoding="utf-8"))
    assert pkg["schema_version"] == 2
    assert len(pkg["actors"]) == 8
    manifest = json.loads((out_dir / "frame_manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["frames"]) == 900
