"""F3-13 Chang'e-6: 1,935.3 Grams From the Far Side.

Composable v2 spec, bake, and relay-geometry truth: the lander
point stays opposite Earth (tidal locking, 27.321661 d), and
Queqiao-2 loops its design frozen ellipse (about 200 by
16,000 km, period about 24 h) four times in the four-day film.
Not a halo orbit: that was Queqiao-1.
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
SPEC_PATH = REPO_ROOT / "films" / "change6-far-side" / "spec.yaml"
SCRIPT_PATH = REPO_ROOT / "films" / "change6-far-side" / "SCRIPT.md"

# Phys units are 10,000 km. Moon radius 1,737.4 km.
MOON_R = 0.17374
PERI = 0.19374   # 200 km altitude
APO = 1.77374    # 16,000 km altitude
EARTH_DRAWN = 2.2


def test_change6_spec_loads_and_gate_a_passes() -> None:
    spec = load_spec(SPEC_PATH)
    assert spec.schema_version == 2
    assert spec.slug == "change6-far-side"
    assert spec.duration_sec == 30.0
    assert spec.fps == 30
    assert len(spec.actors) == 1
    assert spec.actors[0].kind == "kepler_bodies"
    assert [b["name"] for b in spec.actors[0].bodies] == [
        "Moon",
        "Earth",
        "Queqiao-2 relay",
        "Chang'e-6 lander",
    ]
    gate_a = verify_spec(SPEC_PATH, script_path=SCRIPT_PATH)
    assert gate_a.passed, f"Gate A failed: {gate_a.errors}"


def test_change6_bake_relay_geometry(tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    summary = bake_film(SPEC_PATH, out_dir)
    assert summary["num_frames"] == 900
    gate_b1 = verify_truth(out_dir, spec_path=SPEC_PATH)
    assert gate_b1.passed, f"Gate B1 failed: {gate_b1.errors}"

    with np.load(out_dir / "truth_frames.npz", allow_pickle=False) as data:
        pos = data["actor_relay_pos_au"]
        assert pos.shape == (900, 4, 3)
        r_earth = np.linalg.norm(pos[:, 1, :], axis=1)
        r_relay = np.linalg.norm(pos[:, 2, :], axis=1)
        r_lander = np.linalg.norm(pos[:, 3, :], axis=1)
        # Lander rides the surface; Earth at its drawn distance.
        assert np.max(np.abs(r_lander - MOON_R)) < 0.001
        assert np.max(np.abs(r_earth - EARTH_DRAWN)) < 0.001
        # Lander always opposite Earth: unit vectors antiparallel.
        ue = pos[:, 1, :] / r_earth[:, None]
        ul = pos[:, 3, :] / r_lander[:, None]
        assert np.max(np.abs(np.sum(ue * ul, axis=1) + 1.0)) < 0.01
        # Relay ellipse: periapsis and apoapsis altitudes as drawn,
        # four apoapsis passages in four days (starts at apoapsis).
        assert abs(float(np.min(r_relay)) - PERI) < 0.01
        assert abs(float(np.max(r_relay)) - APO) < 0.01
        near_apo = r_relay > 0.98 * APO
        starts = int(np.sum(near_apo[1:] & ~near_apo[:-1]))
        assert 3 <= starts <= 4

    pkg = json.loads((out_dir / "scene_package.json").read_text(encoding="utf-8"))
    assert pkg["actors"][0]["names"] == [
        "Moon",
        "Earth",
        "Queqiao-2 relay",
        "Chang'e-6 lander",
    ]


def test_change6_spec_yaml_values() -> None:
    raw = yaml.safe_load(SPEC_PATH.read_text(encoding="utf-8"))
    bodies = raw["actors"][0]["bodies"]
    assert bodies[2]["semi_major_au"] == 0.98374
    assert bodies[2]["eccentricity"] == 0.803058
    assert bodies[3]["semi_major_au"] == MOON_R
    assert raw["scale_map"]["units_per_phys"] == 0.9
