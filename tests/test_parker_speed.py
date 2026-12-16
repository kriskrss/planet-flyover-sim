"""F2-6 Parker Solar Probe: 692,000 km/h at 6.1 Million km.

Composable v2 spec, bake, and speed-curve truth: one full 88-day lap
of Parker's final orbit, starting at aphelion, perihelion at the
middle of the film. Mercury's true orbit is drawn beside it as a
reference (also 88 days per lap).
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
SPEC_PATH = REPO_ROOT / "films" / "parker-solar-probe-fastest" / "spec.yaml"
SCRIPT_PATH = REPO_ROOT / "films" / "parker-solar-probe-fastest" / "SCRIPT.md"

# Published values (NASA release 27 Dec 2024; JHU APL; JPL Horizons).
P_DAYS = 88.0
A_AU = 0.387194
ECC = 0.88197
Q_AU = 0.0457
Q_APHELION_AU = 0.728687
V_PERI_KMS = 191.14  # vis-viva on the published elements; published 192 km/s
V_AP_KMS = 11.99
AU_YR_TO_KMS = 4.740470463  # 1 AU/yr in km/s
MERCURY_P_DAYS = 87.969
MERCURY_A_AU = 0.387098
MERCURY_ECC = 0.2056


def _laps_from_positions(xy: np.ndarray) -> float:
    """Count completed laps from unwrapped angle of XY positions."""
    ang = np.unwrap(np.arctan2(xy[:, 1], xy[:, 0]))
    return float((ang[-1] - ang[0]) / (2.0 * np.pi))


def test_parker_spec_loads_and_gate_a_passes() -> None:
    spec = load_spec(SPEC_PATH)
    assert spec.schema_version == 2
    assert spec.slug == "parker-solar-probe-fastest"
    assert spec.duration_sec == 30.0
    assert spec.fps == 30
    assert len(spec.actors) == 1
    assert spec.actors[0].kind == "kepler_bodies"
    assert [b["name"] for b in spec.actors[0].bodies] == [
        "Sun",
        "Parker Solar Probe",
        "Mercury reference",
    ]
    gate_a = verify_spec(SPEC_PATH, script_path=SCRIPT_PATH)
    assert gate_a.passed, f"Gate A failed: {gate_a.errors}"


def test_parker_bake_orbit_and_speed_curve(tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    summary = bake_film(SPEC_PATH, out_dir)
    assert summary["num_frames"] == 900
    assert summary["actors_count"] == 1

    gate_b1 = verify_truth(out_dir, spec_path=SPEC_PATH)
    assert gate_b1.passed, f"Gate B1 failed: {gate_b1.errors}"

    with np.load(out_dir / "truth_frames.npz", allow_pickle=False) as data:
        pos = data["actor_parker_scene_xyz"]
        assert pos.shape == (900, 3, 3)
        pos_au = data["actor_parker_pos_au"]
        assert pos_au.shape == (900, 3, 3)
        t_yr = np.asarray(data["t_yr"], dtype=np.float64)
        # The Sun stays at the origin (1e-12 AU semi-major axis).
        assert np.max(np.linalg.norm(pos[:, 0, :], axis=1)) < 0.01
        # Parker distances match the published orbit elements.
        r_parker = np.linalg.norm(pos_au[:, 1, :], axis=1)
        assert abs(float(np.min(r_parker)) - Q_AU) < 0.001
        assert abs(float(np.max(r_parker)) - Q_APHELION_AU) < 0.001
        # Perihelion lands at the middle of the film (frame 450, t = 15 s).
        assert abs(int(np.argmin(r_parker)) - 450) <= 1
        # Speed curve from the baked positions: ~191 km/s at perihelion,
        # ~12 km/s at aphelion, a sixteen-fold change across one lap.
        vel_au_yr = np.gradient(pos_au[:, 1, :], t_yr, axis=0, edge_order=1)
        speed_kms = np.linalg.norm(vel_au_yr, axis=1) * AU_YR_TO_KMS
        assert abs(float(speed_kms[450]) - V_PERI_KMS) < 1.0
        assert abs(float(speed_kms[0]) - V_AP_KMS) < 0.5
        assert abs(float(speed_kms[450] / speed_kms[0]) - 15.9) < 0.5
        # One full lap in 30 s for Parker; Mercury laps in step (88 d vs 88 d).
        laps_parker = _laps_from_positions(pos_au[:, 1, :2])
        laps_mercury = _laps_from_positions(pos_au[:, 2, :2])
        assert abs(laps_parker - 1.0) < 0.01
        assert abs(laps_mercury - MERCURY_P_DAYS / P_DAYS) < 0.01
        # Mercury's orbit is drawn true: radius swings with e = 0.2056.
        r_mercury = np.linalg.norm(pos_au[:, 2, :], axis=1)
        assert abs(float(np.min(r_mercury)) - MERCURY_A_AU * (1 - MERCURY_ECC)) < 0.001
        assert abs(float(np.max(r_mercury)) - MERCURY_A_AU * (1 + MERCURY_ECC)) < 0.001

    pkg = json.loads((out_dir / "scene_package.json").read_text(encoding="utf-8"))
    assert pkg["schema_version"] == 2
    assert pkg["actors"][0]["names"] == [
        "Sun",
        "Parker Solar Probe",
        "Mercury reference",
    ]
    manifest = json.loads((out_dir / "frame_manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["frames"]) == 900


def test_parker_spec_yaml_matches_repo_copy() -> None:
    raw = yaml.safe_load(SPEC_PATH.read_text(encoding="utf-8"))
    assert raw["actors"][0]["bodies"][1]["semi_major_au"] == 0.387194
    assert raw["actors"][0]["bodies"][1]["eccentricity"] == 0.88197
    assert raw["actors"][0]["bodies"][1]["period_yr"] == 0.2409309
    assert raw["scale_map"]["units_per_phys"] == 10.0
