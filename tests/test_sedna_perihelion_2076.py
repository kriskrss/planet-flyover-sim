"""F2-13 Sedna's 11,400-Year Orbit: Perihelion 2076.

Composable v2 spec, bake, and orbit truth: one full barycentric
orbit (a = 506.55 AU, e = 0.8496) in 30 seconds, perihelion
76.2 AU at the midpoint, aphelion 936.9 AU at both ends, with
Neptune and Pluto drawn true as scale rings.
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
SPEC_PATH = REPO_ROOT / "films" / "sedna-perihelion-2076" / "spec.yaml"
SCRIPT_PATH = REPO_ROOT / "films" / "sedna-perihelion-2076" / "SCRIPT.md"

# Barycentric published values (JPL Horizons; Brown et al. 2004).
A_AU = 506.55
ECC = 0.8496
Q_AU = 76.19
Q_APHELION_AU = 936.91
P_YR = 11400.0


def test_sedna_spec_loads_and_gate_a_passes() -> None:
    spec = load_spec(SPEC_PATH)
    assert spec.schema_version == 2
    assert spec.slug == "sedna-perihelion-2076"
    assert spec.duration_sec == 30.0
    assert spec.fps == 30
    assert len(spec.actors) == 1
    assert spec.actors[0].kind == "kepler_bodies"
    assert [b["name"] for b in spec.actors[0].bodies] == [
        "Sun",
        "Sedna",
        "Neptune reference",
        "Pluto reference",
    ]
    gate_a = verify_spec(SPEC_PATH, script_path=SCRIPT_PATH)
    assert gate_a.passed, f"Gate A failed: {gate_a.errors}"


def test_sedna_bake_orbit_distances(tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    summary = bake_film(SPEC_PATH, out_dir)
    assert summary["num_frames"] == 900
    assert summary["actors_count"] == 1

    gate_b1 = verify_truth(out_dir, spec_path=SPEC_PATH)
    assert gate_b1.passed, f"Gate B1 failed: {gate_b1.errors}"

    with np.load(out_dir / "truth_frames.npz", allow_pickle=False) as data:
        pos = data["actor_orbit_scene_xyz"]
        assert pos.shape == (900, 4, 3)
        pos_au = data["actor_orbit_pos_au"]
        assert pos_au.shape == (900, 4, 3)
        # The Sun stays at the origin (1e-12 AU semi-major axis).
        assert np.max(np.linalg.norm(pos[:, 0, :], axis=1)) < 0.01
        # Sedna distances match the barycentric elements.
        r_sedna = np.linalg.norm(pos_au[:, 1, :], axis=1)
        assert abs(float(np.min(r_sedna)) - Q_AU) < 0.5
        assert abs(float(np.max(r_sedna)) - Q_APHELION_AU) < 1.0
        # Starts and ends at aphelion; perihelion at the midpoint.
        assert abs(float(r_sedna[0]) - Q_APHELION_AU) < 1.0
        assert abs(float(r_sedna[-1]) - Q_APHELION_AU) < 5.0
        assert abs(int(np.argmin(r_sedna)) - 450) < 5
        # Perihelion stays well outside Neptune's whole orbit.
        r_neptune = np.linalg.norm(pos_au[:, 2, :], axis=1)
        r_pluto = np.linalg.norm(pos_au[:, 3, :], axis=1)
        assert abs(float(np.mean(r_neptune)) - 30.07) < 0.5
        # Time-mean distance for an eccentric orbit is a(1 + e^2/2),
        # about 40.7 AU for Pluto, not the semi-major axis.
        assert abs(float(np.mean(r_pluto)) - 39.48 * (1 + 0.2488**2 / 2)) < 0.5
        assert float(np.min(r_sedna)) > 2.0 * float(np.max(r_neptune))
        # Speeds from vis-viva on the elements.
        v_peri = 29.7847 * float(np.sqrt(2.0 / Q_AU - 1.0 / A_AU))
        v_aph = 29.7847 * float(np.sqrt(2.0 / Q_APHELION_AU - 1.0 / A_AU))
        assert abs(v_peri - 4.6) < 0.1
        assert abs(v_aph - 0.4) < 0.05
        # Kepler period from the semi-major axis.
        assert abs(A_AU**1.5 - P_YR) < 5.0

    pkg = json.loads((out_dir / "scene_package.json").read_text(encoding="utf-8"))
    assert pkg["schema_version"] == 2
    assert pkg["actors"][0]["names"] == [
        "Sun",
        "Sedna",
        "Neptune reference",
        "Pluto reference",
    ]
    manifest = json.loads((out_dir / "frame_manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["frames"]) == 900


def test_sedna_spec_yaml_matches_repo_copy() -> None:
    raw = yaml.safe_load(SPEC_PATH.read_text(encoding="utf-8"))
    assert raw["actors"][0]["bodies"][1]["semi_major_au"] == 506.55
    assert raw["actors"][0]["bodies"][1]["eccentricity"] == 0.8496
    assert raw["actors"][0]["bodies"][1]["period_yr"] == 11400.0
    assert raw["actors"][0]["bodies"][1]["inclination_deg"] == 11.93
    assert raw["scale_map"]["units_per_phys"] == 0.02
