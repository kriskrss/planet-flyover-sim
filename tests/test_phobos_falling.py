"""F2-22 Phobos Is Falling: 1.8 Metres Per Century.

Composable v2 chart sim of the height of Phobos above Mars
against time for the next 80 million years, under the standard
tidal decay model set to the measured drift of 1.8 metres per
century. NASA puts the breakup at 30 to 50 million years. The
rigid Roche model reaches its limit at 77.7 million years.
Hurford et al. (2016, JGR Planets) modelled the grooves as
tidal stress fractures. That is an interpretation, not proof.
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
SPEC_PATH = REPO_ROOT / "films" / "phobos-falling" / "spec.yaml"
SCRIPT_PATH = REPO_ROOT / "films" / "phobos-falling" / "SCRIPT.md"

A0_KM = 9376.0
MARS_RADIUS_KM = 3389.5
DRIFT_KM_PER_YR = 1.8e-5  # 1.8 metres per century
ROCHE_KM = 5466.0


def model_alt_km(t_myr: float) -> float:
    a = A0_KM * (1.0 - 6.5 * DRIFT_KM_PER_YR * t_myr * 1e6 / A0_KM) ** (2.0 / 13.0)
    return a - MARS_RADIUS_KM


def scene_xy(t_myr: float, alt_km: float) -> tuple[float, float]:
    return (t_myr - 40.0) / 10.0, (alt_km - 3000.0) / 1400.0


def test_phobos_spec_loads_and_gate_a_passes() -> None:
    spec = load_spec(SPEC_PATH)
    assert spec.schema_version == 2
    assert spec.slug == "phobos-falling"
    assert spec.duration_sec == 30.0
    assert spec.fps == 30
    assert [a.kind for a in spec.actors] == ["kepler_bodies"] * 5
    counts = {a.id: len(a.bodies) for a in spec.actors}
    assert counts["curve"] == 79
    assert counts["breakup-band"] == 54
    assert counts["markers"] == 4
    gate_a = verify_spec(SPEC_PATH, script_path=SCRIPT_PATH)
    assert gate_a.passed, f"Gate A failed: {gate_a.errors}"


def test_phobos_numbers() -> None:
    # Height today is about 6,000 km.
    assert abs(model_alt_km(0.0) - 5986.5) < 0.1
    # Model heights at the ends of the NASA breakup range.
    assert abs(model_alt_km(30.0) - 5333.8) < 0.5
    assert abs(model_alt_km(50.0) - 4676.8) < 0.5
    # The fall steepens: drift grows past today's 1.8 m/century.
    def drift_m_per_century(t_myr: float) -> float:
        a = model_alt_km(t_myr) + MARS_RADIUS_KM
        return DRIFT_KM_PER_YR * (a / A0_KM) ** -5.5 * 1e5

    assert abs(drift_m_per_century(0.0) - 1.8) < 1e-9
    assert 2.6 < drift_m_per_century(30.0) < 2.8
    assert 4.0 < drift_m_per_century(50.0) < 4.2
    # Rigid Roche limit from the published densities, and the
    # model time to reach it, later than the NASA range.
    roche = 1.26 * MARS_RADIUS_KM * (3933.0 / 1876.0) ** (1.0 / 3.0)
    assert abs(roche - ROCHE_KM) < 1.0
    t_roche_myr = (
        A0_KM / (6.5 * DRIFT_KM_PER_YR) * (1.0 - (roche / A0_KM) ** 6.5) / 1e6
    )
    assert 77.0 < t_roche_myr < 78.5
    assert t_roche_myr > 50.0
    # Period today from Mars gravity: 7 hours 39 minutes.
    period_hr = 2.0 * math.pi * math.sqrt(A0_KM**3 / 42828.4) / 3600.0
    assert abs(period_hr - (7.0 + 39.0 / 60.0)) < 0.02


def test_phobos_bake_layout(tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    summary = bake_film(SPEC_PATH, out_dir)
    assert summary["num_frames"] == 900
    assert summary["actors_count"] == 5

    gate_b1 = verify_truth(out_dir, spec_path=SPEC_PATH)
    assert gate_b1.passed, f"Gate B1 failed: {gate_b1.errors}"

    raw = yaml.safe_load(SPEC_PATH.read_text(encoding="utf-8"))
    markers = raw["actors"][4]["bodies"]
    points = [
        (0.0, model_alt_km(0.0)),
        (30.0, model_alt_km(30.0)),
        (50.0, model_alt_km(50.0)),
        (77.73, 2076.5),
    ]
    for body, (t_myr, alt_km) in zip(markers, points):
        x, y = scene_xy(t_myr, alt_km)
        assert abs(body["semi_major_au"] * 2.0 - math.hypot(x, y)) < 1e-4
        assert abs(body["m0_deg"] - (math.degrees(math.atan2(y, x)) - 5.0)) < 1e-3

    with np.load(out_dir / "truth_frames.npz", allow_pickle=False) as data:
        pos = data["actor_curve_scene_xyz"]
        r0 = np.linalg.norm(pos[0, :, :2], axis=1)
        r1 = np.linalg.norm(pos[-1, :, :2], axis=1)
        assert float(np.max(np.abs(r0 - r1))) < 0.01
        assert float(np.linalg.norm(pos[-1, 40, :] - pos[0, 40, :])) > 0.05

    pkg = json.loads((out_dir / "scene_package.json").read_text(encoding="utf-8"))
    assert pkg["schema_version"] == 2
    assert len(pkg["actors"]) == 5
    manifest = json.loads((out_dir / "frame_manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["frames"]) == 900
