"""F2-14 S4716: Four Years Around a Black Hole at 8,000 km/s.

Composable v2 spec, bake, and orbit truth: S4716 on a 4.0-year
orbit (a = 404.94 AU, e = 0.753, periapsis 100 AU) laps S2 on its
16-year orbit (a = 970 AU, e = 0.885) four times over a 16-year,
30-second span, both starting at periapsis.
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
SPEC_PATH = REPO_ROOT / "films" / "s4716-black-hole-star" / "spec.yaml"
SCRIPT_PATH = REPO_ROOT / "films" / "s4716-black-hole-star" / "SCRIPT.md"

# Published values (Peissker et al. 2022) and derived elements.
M_MSUN = 4.15e6
A_4716 = 404.94
E_4716 = 0.753
Q_4716 = 100.0
P_4716 = 4.0
A_S2 = 970.0
E_S2 = 0.885
P_S2 = 16.0


def test_s4716_spec_loads_and_gate_a_passes() -> None:
    spec = load_spec(SPEC_PATH)
    assert spec.schema_version == 2
    assert spec.slug == "s4716-black-hole-star"
    assert spec.duration_sec == 30.0
    assert spec.fps == 30
    assert len(spec.actors) == 1
    assert spec.actors[0].kind == "kepler_bodies"
    assert [b["name"] for b in spec.actors[0].bodies] == [
        "Sagittarius A star",
        "S4716",
        "S2",
    ]
    gate_a = verify_spec(SPEC_PATH, script_path=SCRIPT_PATH)
    assert gate_a.passed, f"Gate A failed: {gate_a.errors}"


def test_s4716_bake_orbit_distances(tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    summary = bake_film(SPEC_PATH, out_dir)
    assert summary["num_frames"] == 900
    assert summary["actors_count"] == 1

    gate_b1 = verify_truth(out_dir, spec_path=SPEC_PATH)
    assert gate_b1.passed, f"Gate B1 failed: {gate_b1.errors}"

    with np.load(out_dir / "truth_frames.npz", allow_pickle=False) as data:
        pos = data["actor_orbit_scene_xyz"]
        assert pos.shape == (900, 3, 3)
        pos_au = data["actor_orbit_pos_au"]
        assert pos_au.shape == (900, 3, 3)
        # The black hole stays at the origin.
        assert np.max(np.linalg.norm(pos[:, 0, :], axis=1)) < 0.01
        # S4716 distances match the published periapsis and elements.
        r_4716 = np.linalg.norm(pos_au[:, 1, :], axis=1)
        assert abs(float(np.min(r_4716)) - Q_4716) < 0.5
        assert abs(float(np.max(r_4716)) - A_4716 * (1 + E_4716)) < 1.0
        # Periapsis at the start and every 7.5 s (225 frames):
        # four laps in the 16-year span.
        for frame in (0, 225, 450, 675):
            assert abs(float(r_4716[frame]) - Q_4716) < 2.0
        # Apoapsis halfway through each lap.
        assert abs(float(r_4716[112]) - A_4716 * (1 + E_4716)) < 5.0
        # S2 completes one lap: periapsis at both ends.
        r_s2 = np.linalg.norm(pos_au[:, 2, :], axis=1)
        assert abs(float(np.min(r_s2)) - A_S2 * (1 - E_S2)) < 0.5
        assert abs(float(np.max(r_s2)) - A_S2 * (1 + E_S2)) < 1.0
        assert abs(float(r_s2[0]) - A_S2 * (1 - E_S2)) < 0.5
        assert abs(float(r_s2[450]) - A_S2 * (1 + E_S2)) < 5.0
        # S4716's whole orbit sits inside S2's apoapsis reach.
        assert float(np.max(r_4716)) < float(np.max(r_s2))
        # Peak speed from vis-viva on the elements: about 8,000 km/s.
        v_peri = 29.7847 * math.sqrt(M_MSUN * (2.0 / Q_4716 - 1.0 / A_4716))
        assert abs(v_peri - 8000.0) < 100.0
        assert abs(v_peri / 299792.458 * 100 - 2.7) < 0.1
        # Kepler's third law ties S4716's period, axis and the
        # 4.15-million-solar-mass black hole.
        assert abs(math.sqrt(A_4716**3 / M_MSUN) - P_4716) < 0.05
        # S2 keeps the earlier film's elements: a = 970 AU with the
        # published 16-year period implies an older mass estimate
        # (about 3.6 million Suns), not 4.15 million. The printed
        # period and distances are the published ones.
        assert abs(A_S2**3 / P_S2**2 / 1e6 - 3.6) < 0.1

    pkg = json.loads((out_dir / "scene_package.json").read_text(encoding="utf-8"))
    assert pkg["schema_version"] == 2
    assert pkg["actors"][0]["names"] == ["Sagittarius A star", "S4716", "S2"]
    manifest = json.loads((out_dir / "frame_manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["frames"]) == 900


def test_s4716_spec_yaml_matches_repo_copy() -> None:
    raw = yaml.safe_load(SPEC_PATH.read_text(encoding="utf-8"))
    bodies = raw["actors"][0]["bodies"]
    assert bodies[1]["semi_major_au"] == 404.94
    assert bodies[1]["eccentricity"] == 0.753
    assert bodies[1]["period_yr"] == 4.0
    assert bodies[2]["semi_major_au"] == 970.0
    assert bodies[2]["eccentricity"] == 0.885
    assert bodies[2]["period_yr"] == 16.0
    assert raw["scale_map"]["units_per_phys"] == 0.01
