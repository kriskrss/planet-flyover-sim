"""F3-12 Parker Solar Probe Dives Through the Corona.

Composable v2 spec, bake, and crossing truth: twelve days around
perihelion on the final orbit, crossing a reference circle at
18.8 solar radii (the 28 April 2021 Alfven crossing radius,
Kasper et al. 2021) about 1.08 days before perihelion and back
out about 1.08 days after.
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
SPEC_PATH = REPO_ROOT / "films" / "parker-corona-dive" / "spec.yaml"
SCRIPT_PATH = REPO_ROOT / "films" / "parker-corona-dive" / "SCRIPT.md"

RS_AU = 695700.0 / 149597870.7
ALFVEN_AU = 18.8 * RS_AU
Q_AU = 0.0457


def test_corona_spec_loads_and_gate_a_passes() -> None:
    spec = load_spec(SPEC_PATH)
    assert spec.schema_version == 2
    assert spec.slug == "parker-corona-dive"
    assert spec.duration_sec == 30.0
    assert spec.fps == 30
    assert len(spec.actors) == 1
    assert spec.actors[0].kind == "kepler_bodies"
    assert [b["name"] for b in spec.actors[0].bodies] == [
        "Sun",
        "Parker Solar Probe",
        "Alfven reference circle",
    ]
    gate_a = verify_spec(SPEC_PATH, script_path=SCRIPT_PATH)
    assert gate_a.passed, f"Gate A failed: {gate_a.errors}"


def test_corona_bake_crossing_geometry(tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    summary = bake_film(SPEC_PATH, out_dir)
    assert summary["num_frames"] == 900
    gate_b1 = verify_truth(out_dir, spec_path=SPEC_PATH)
    assert gate_b1.passed, f"Gate B1 failed: {gate_b1.errors}"

    with np.load(out_dir / "truth_frames.npz", allow_pickle=False) as data:
        pos_au = data["actor_parker_pos_au"]
        assert pos_au.shape == (900, 3, 3)
        r_parker = np.linalg.norm(pos_au[:, 1, :], axis=1)
        r_ring = np.linalg.norm(pos_au[:, 2, :], axis=1)
        # Reference circle holds 18.8 solar radii all film.
        assert np.max(np.abs(r_ring - ALFVEN_AU)) < 0.0005
        # Perihelion at the middle of the film, 6.1 million km up.
        assert abs(int(np.argmin(r_parker)) - 450) <= 1
        assert abs(float(np.min(r_parker)) - Q_AU) < 0.001
        # Starts and ends outside the circle, symmetric dive.
        assert r_parker[0] > ALFVEN_AU
        assert r_parker[-1] > ALFVEN_AU
        assert abs(float(r_parker[0] - r_parker[-1])) < 0.01
        # Inside the circle for about 2.16 days of the 12-day span:
        # about 162 of 900 frames, crossings near 12.3 s and 17.7 s.
        inside = np.flatnonzero(r_parker < ALFVEN_AU)
        assert 150 <= len(inside) <= 175
        assert abs(int(inside[0]) / 30.0 - 12.3) < 0.4
        assert abs(int(inside[-1]) / 30.0 - 17.7) < 0.4

    pkg = json.loads((out_dir / "scene_package.json").read_text(encoding="utf-8"))
    assert pkg["actors"][0]["names"] == [
        "Sun",
        "Parker Solar Probe",
        "Alfven reference circle",
    ]


def test_corona_spec_yaml_values() -> None:
    raw = yaml.safe_load(SPEC_PATH.read_text(encoding="utf-8"))
    bodies = raw["actors"][0]["bodies"]
    assert bodies[1]["semi_major_au"] == 0.387194
    assert bodies[1]["eccentricity"] == 0.88197
    assert abs(bodies[2]["semi_major_au"] - ALFVEN_AU) < 0.0001
    assert raw["scale_map"]["units_per_phys"] == 10.0
