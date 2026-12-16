"""F2-20 The Great Red Spot Is Now Barely Wider Than Earth.

Composable v2 sim at true scale, overlaying measured long axes:
39,000 km in 1879, 23,300 km in 1979, 16,500 km in 2014 and
about 13,600 km (12,881 to 14,233) in 2023-24, around an Earth
disc of 12,742 km. Sanchez-Lavega et al., GRL 2024; NASA 2014;
Simon et al., PSJ 2024.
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
SPEC_PATH = REPO_ROOT / "films" / "great-red-spot-earth-width" / "spec.yaml"
SCRIPT_PATH = REPO_ROOT / "films" / "great-red-spot-earth-width" / "SCRIPT.md"

EARTH_KM = 12742.0
LONG_KM = {1879: 39000.0, 1979: 23300.0, 2014: 16500.0, 2024: 13600.0}
RANGE_2024_KM = (12881.0, 14233.0)


def test_grs_spec_loads_and_gate_a_passes() -> None:
    spec = load_spec(SPEC_PATH)
    assert spec.schema_version == 2
    assert spec.slug == "great-red-spot-earth-width"
    assert spec.duration_sec == 30.0
    assert spec.fps == 30
    assert [a.kind for a in spec.actors] == ["kepler_bodies"] * 5
    gate_a = verify_spec(SPEC_PATH, script_path=SCRIPT_PATH)
    assert gate_a.passed, f"Gate A failed: {gate_a.errors}"


def test_grs_numbers() -> None:
    widths = {y: km / EARTH_KM for y, km in LONG_KM.items()}
    assert abs(widths[1879] - 3.06) < 0.01
    assert abs(widths[1979] - 1.83) < 0.01
    assert abs(widths[2014] - 1.29) < 0.01
    assert abs(widths[2024] - 1.07) < 0.01
    # About two Earth-widths lost since 1879.
    assert abs((widths[1879] - widths[2024]) - 2.0) < 0.05
    # The 2024 average sits inside the measured oscillation range,
    # and even the range minimum stays wider than Earth.
    assert RANGE_2024_KM[0] < LONG_KM[2024] < RANGE_2024_KM[1]
    assert RANGE_2024_KM[0] > EARTH_KM
    # Monotone shrink across the four epochs.
    vals = [LONG_KM[y] for y in sorted(LONG_KM)]
    assert vals == sorted(vals, reverse=True)


def test_grs_bake_layout(tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    summary = bake_film(SPEC_PATH, out_dir)
    assert summary["num_frames"] == 900
    assert summary["actors_count"] == 5

    gate_b1 = verify_truth(out_dir, spec_path=SPEC_PATH)
    assert gate_b1.passed, f"Gate B1 failed: {gate_b1.errors}"

    raw = yaml.safe_load(SPEC_PATH.read_text(encoding="utf-8"))
    # Earth disc: radius_units scene, 1 scene unit = 5,000 km.
    earth = raw["actors"][0]["bodies"][0]
    assert abs(earth["radius_units"] * 2 * 5000.0 - EARTH_KM) < 1.0
    # Each epoch circle: semi_major phys (10,000 km) x2 scene x5,000
    # km per scene unit gives diameter = long axis.
    for actor, year in zip(raw["actors"][1:], sorted(LONG_KM)):
        for b in actor["bodies"]:
            assert abs(b["semi_major_au"] * 2 * 2 * 5000.0 - LONG_KM[year]) < 1.0
            assert b["eccentricity"] == 0.0

    with np.load(out_dir / "truth_frames.npz", allow_pickle=False) as data:
        for year in sorted(LONG_KM):
            pos = data[f"actor_grs-{year}_scene_xyz"]
            r = np.linalg.norm(pos[:, :, :2], axis=2)
            # Scene radius = long axis / 10,000.
            assert float(np.max(np.abs(r - LONG_KM[year] / 10000.0))) < 0.01
            # Markers actually move around the circle.
            assert float(np.linalg.norm(pos[-1, 0, :] - pos[0, 0, :])) > 0.01

    pkg = json.loads((out_dir / "scene_package.json").read_text(encoding="utf-8"))
    assert pkg["schema_version"] == 2
    assert len(pkg["actors"]) == 5
    manifest = json.loads((out_dir / "frame_manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["frames"]) == 900
