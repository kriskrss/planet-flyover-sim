"""F2-5 DART Moved a Moon by 33 Minutes: composable v2 spec, bake, and lap-count truth."""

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
SPEC_PATH = REPO_ROOT / "films" / "dart-moved-a-moon" / "spec.yaml"

# Published values (Thomas et al., Nature 2023; Naidu et al., PSJ 2024; NASA JPL).
P_BEFORE_H = 11.92148
P_AFTER_H = 11.0 + 22.0 / 60.0 + 3.0 / 3600.0
R_BEFORE_M = 1189.0
R_AFTER_M = 1152.0
AU_M = 149597870700.0
RATE_H_PER_S = 2.4


def _laps_from_positions(xy: np.ndarray) -> float:
    """Count completed laps from unwrapped angle of XY positions."""
    ang = np.unwrap(np.arctan2(xy[:, 1], xy[:, 0]))
    return float((ang[-1] - ang[0]) / (2.0 * np.pi))


def test_dart_spec_loads_and_gate_a_passes(tmp_path: Path) -> None:
    spec = load_spec(SPEC_PATH)
    assert spec.schema_version == 2
    assert spec.slug == "dart-moved-a-moon"
    assert spec.duration_sec == 30.0
    assert spec.fps == 30
    assert len(spec.actors) == 1
    assert spec.actors[0].kind == "kepler_bodies"
    assert [b["name"] for b in spec.actors[0].bodies] == [
        "Didymos",
        "Dimorphos-before",
        "Dimorphos-after",
    ]
    script = tmp_path / "SCRIPT.md"
    script.write_text(
        "Body discs are scaled up for visibility. "
        "Positions are drawn true at one linear factor.\n",
        encoding="utf-8",
    )
    gate_a = verify_spec(SPEC_PATH, script_path=script)
    assert gate_a.passed, f"Gate A failed: {gate_a.errors}"


def test_dart_bake_periods_radii_and_lap_lead(tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    summary = bake_film(SPEC_PATH, out_dir)
    assert summary["num_frames"] == 900
    assert summary["actors_count"] == 1

    gate_b1 = verify_truth(out_dir, spec_path=SPEC_PATH)
    assert gate_b1.passed, f"Gate B1 failed: {gate_b1.errors}"

    with np.load(out_dir / "truth_frames.npz", allow_pickle=False) as data:
        pos = data["actor_dimorphos_scene_xyz"]
        assert pos.shape == (900, 3, 3)
        # Didymos stays at the origin (1e-12 AU semi-major axis = 0.001 units).
        assert np.max(np.linalg.norm(pos[:, 0, :], axis=1)) < 0.01
        # Orbit radii match the published mean distances at 1 unit = 1 AU / 1e9.
        r_before = np.linalg.norm(pos[:, 1, :2], axis=1)
        r_after = np.linalg.norm(pos[:, 2, :2], axis=1)
        assert abs(float(np.mean(r_before)) - R_BEFORE_M / AU_M * 1e9) < 1e-3
        assert abs(float(np.mean(r_after)) - R_AFTER_M / AU_M * 1e9) < 1e-3
        assert float(np.std(r_before)) < 1e-9
        assert float(np.std(r_after)) < 1e-9
        # Both moons start at the same angle.
        a0_before = np.arctan2(pos[0, 1, 1], pos[0, 1, 0])
        a0_after = np.arctan2(pos[0, 2, 1], pos[0, 2, 0])
        assert abs((a0_before - a0_after + np.pi) % (2 * np.pi) - np.pi) < 1e-9
        # Lap counts over the 72 simulated hours match the published periods.
        laps_before = _laps_from_positions(pos[:, 1, :2])
        laps_after = _laps_from_positions(pos[:, 2, :2])
        assert abs(laps_before - 72.0 / P_BEFORE_H) < 0.01
        assert abs(laps_after - 72.0 / P_AFTER_H) < 0.01
        # The faster orbit ends about 106 degrees ahead: ~3 h 20 min of lead.
        lead_deg = (laps_after - laps_before) * 360.0
        assert abs(lead_deg - 106.0) < 1.0
        assert abs((laps_after - laps_before) * P_AFTER_H * 60.0 - 200.7) < 1.0

    pkg = json.loads((out_dir / "scene_package.json").read_text(encoding="utf-8"))
    assert pkg["schema_version"] == 2
    assert pkg["actors"][0]["names"] == [
        "Didymos",
        "Dimorphos-before",
        "Dimorphos-after",
    ]
    manifest = json.loads((out_dir / "frame_manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["frames"]) == 900


def test_dart_spec_yaml_matches_repo_copy() -> None:
    raw = yaml.safe_load(SPEC_PATH.read_text(encoding="utf-8"))
    assert raw["actors"][0]["bodies"][1]["semi_major_au"] == 7.947974e-09
    assert raw["actors"][0]["bodies"][2]["semi_major_au"] == 7.700644e-09
    assert raw["scale_map"]["units_per_phys"] == 1000000000.0
