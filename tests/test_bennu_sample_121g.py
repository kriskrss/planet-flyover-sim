"""F2-15 Bennu's Sample: 121.6 Grams, Weighed Twice by Mistake.

Composable v2 spec, bake, and truth: Bennu at true mean size
(490 m) with a cyan equator marker on the true 4.296 h spin and
eleven gold particle markers, one per ejection event seen in
January and February 2019, each on the true Kepler period for
its distance from Bennu's mass. The mass count lives on the
cards: 60 g requirement, 70.3 g first pour, 51.2 g second pour,
121.6 g total (NASA, 15 February 2024).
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
SPEC_PATH = REPO_ROOT / "films" / "bennu-sample-121g" / "spec.yaml"
SCRIPT_PATH = REPO_ROOT / "films" / "bennu-sample-121g" / "SCRIPT.md"

# Published values.
REQUIREMENT_G = 60.0
FIRST_POUR_G = 70.3
SECOND_POUR_G = 51.2
TOTAL_G = 121.6
MEAN_DIAMETER_M = 490.0
SPIN_PERIOD_H = 4.296057
BENNU_MASS_KG = 7.329e10
G_SI = 6.67430e-11
PARTICLE_A_KM = [0.45, 0.55, 0.65, 0.75, 0.85, 0.95, 1.05, 1.15, 1.30, 1.45, 1.60]


def kepler_period_yr(a_km: float) -> float:
    mu = G_SI * BENNU_MASS_KG
    seconds = 2.0 * math.pi * math.sqrt((a_km * 1000.0) ** 3 / mu)
    return seconds / 3600.0 / 24.0 / 365.25


def test_bennu_spec_loads_and_gate_a_passes() -> None:
    spec = load_spec(SPEC_PATH)
    assert spec.schema_version == 2
    assert spec.slug == "bennu-sample-121g"
    assert spec.duration_sec == 30.0
    assert spec.fps == 30
    assert len(spec.actors) == 1
    assert spec.actors[0].kind == "kepler_bodies"
    names = [b["name"] for b in spec.actors[0].bodies]
    assert names[0] == "Bennu"
    assert names[1] == "Equator marker"
    # Eleven gold markers: the eleven ejection events of early 2019.
    assert names[2:] == [f"Particle {i}" for i in range(1, 12)]
    gate_a = verify_spec(SPEC_PATH, script_path=SCRIPT_PATH)
    assert gate_a.passed, f"Gate A failed: {gate_a.errors}"


def test_bennu_mass_count_and_spin_numbers() -> None:
    # The two pours plus particles outside them make the total.
    assert abs(FIRST_POUR_G + SECOND_POUR_G - 121.5) < 1e-9
    assert TOTAL_G > FIRST_POUR_G + SECOND_POUR_G
    assert abs(TOTAL_G / REQUIREMENT_G - 2.03) < 0.01
    # The first pour alone already beat the requirement.
    assert FIRST_POUR_G > REQUIREMENT_G
    # Two days at the true spin period is about eleven turns.
    assert abs(48.0 / SPIN_PERIOD_H - 11.17) < 0.01


def test_bennu_bake_distances_and_periods(tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    summary = bake_film(SPEC_PATH, out_dir)
    assert summary["num_frames"] == 900
    assert summary["actors_count"] == 1

    gate_b1 = verify_truth(out_dir, spec_path=SPEC_PATH)
    assert gate_b1.passed, f"Gate B1 failed: {gate_b1.errors}"

    raw = yaml.safe_load(SPEC_PATH.read_text(encoding="utf-8"))
    bodies = raw["actors"][0]["bodies"]
    # Bennu's disc is its true mean radius at 1.6 units per km.
    assert abs(bodies[0]["radius_units"] - MEAN_DIAMETER_M / 2.0 / 1000.0 * 1.6) < 1e-9
    # Equator marker: true mean radius, true spin period.
    assert bodies[1]["semi_major_au"] == 0.245
    assert abs(bodies[1]["period_yr"] - SPIN_PERIOD_H / 24.0 / 365.25) < 1e-9
    # Every particle period is Kepler's third law on Bennu's mass,
    # and every periapsis stays clear of the surface.
    for body, a_km in zip(bodies[2:], PARTICLE_A_KM):
        assert body["semi_major_au"] == a_km
        assert abs(body["period_yr"] - kepler_period_yr(a_km)) < 1e-9
        assert a_km * (1.0 - body["eccentricity"]) > MEAN_DIAMETER_M / 2000.0

    with np.load(out_dir / "truth_frames.npz", allow_pickle=False) as data:
        pos = data["actor_bennu_scene_xyz"]
        assert pos.shape == (900, 13, 3)
        # Bennu stays at the origin.
        assert np.max(np.linalg.norm(pos[:, 0, :], axis=1)) < 0.01
        # The equator marker stays on the mean surface circle:
        # 0.245 km at 1.6 units per km is 0.392 units.
        r_marker = np.linalg.norm(pos[:, 1, :], axis=1)
        assert np.max(np.abs(r_marker - 0.392)) < 0.01
        # Particles stay outside Bennu and inside their apoapsis.
        pos_km = data["actor_bennu_pos_au"]
        for idx, a_km in enumerate(PARTICLE_A_KM, start=2):
            r = np.linalg.norm(pos_km[:, idx, :], axis=1)
            assert float(np.min(r)) > MEAN_DIAMETER_M / 2000.0
            e = bodies[idx]["eccentricity"]
            assert float(np.max(r)) <= a_km * (1.0 + e) + 0.01

    pkg = json.loads((out_dir / "scene_package.json").read_text(encoding="utf-8"))
    assert pkg["schema_version"] == 2
    assert len(pkg["actors"][0]["names"]) == 13
    manifest = json.loads((out_dir / "frame_manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["frames"]) == 900
