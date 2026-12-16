"""F2-23 Saturn's Rings Are Raining Away at up to 2,870 kg/s.

Composable v2 chart sim of remaining ring mass against time
at one cited rate: 2,870 kg/s, the upper end of the
O'Donoghue et al. (Icarus, 2019) Keck H3+ mid-latitude
range of 432 to 2,870 kg/s. Ring mass 1.54e19 kg, 0.41
Mimas masses (Iess et al., Science, 2019). Waite et al.
(Science, 2018) equatorial INMS influx of 4,800 to
45,000 kg/s is named for contrast only. Ring age of
10 to 100 Myr is model-dependent.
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
SPEC_PATH = REPO_ROOT / "films" / "saturn-ring-rain" / "spec.yaml"
SCRIPT_PATH = REPO_ROOT / "films" / "saturn-ring-rain" / "SCRIPT.md"

RATE_KG_S = 2870.0
MASS_E19 = 1.54
YR_S = 365.25 * 86400.0


def mass_e19(t_myr: float) -> float:
    return MASS_E19 - RATE_KG_S * t_myr * 1e6 * YR_S / 1e19


def scene_xy(t_myr: float, m: float) -> tuple[float, float]:
    return (t_myr - 85.0) / 35.0, (m - 0.77) / 0.45


def test_saturn_ring_rain_spec_loads_and_gate_a_passes() -> None:
    spec = load_spec(SPEC_PATH)
    assert spec.schema_version == 2
    assert spec.slug == "saturn-ring-rain"
    assert spec.duration_sec == 30.0
    assert spec.fps == 30
    assert [a.kind for a in spec.actors] == ["kepler_bodies"] * 4
    counts = {a.id: len(a.bodies) for a in spec.actors}
    assert counts["curve"] == 35
    assert counts["markers"] == 3
    gate_a = verify_spec(SPEC_PATH, script_path=SCRIPT_PATH)
    assert gate_a.passed, f"Gate A failed: {gate_a.errors}"


def test_saturn_ring_rain_numbers() -> None:
    # Straight-line zero crossing at the chart rate.
    t_zero_myr = MASS_E19 * 1e19 / RATE_KG_S / YR_S / 1e6
    assert 169.0 < t_zero_myr < 171.0
    assert abs(mass_e19(100.0) - 0.634) < 0.005
    # Loss per half hour and per year at the chart rate.
    assert abs(RATE_KG_S * 1800.0 - 5.166e6) < 1e3
    assert abs(RATE_KG_S * YR_S - 9.057e10) < 1e8
    # Low end of the Keck range drains far more slowly.
    t_low_myr = MASS_E19 * 1e19 / 432.0 / YR_S / 1e6
    assert 1100.0 < t_low_myr < 1160.0
    # Equatorial INMS range would drain faster still: the
    # method and latitude spread is over an order of magnitude.
    assert MASS_E19 * 1e19 / 45000.0 / YR_S / 1e6 < 11.0
    assert 45000.0 / 432.0 > 100.0


def test_saturn_ring_rain_bake_layout(tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    summary = bake_film(SPEC_PATH, out_dir)
    assert summary["num_frames"] == 900
    assert summary["actors_count"] == 4

    gate_b1 = verify_truth(out_dir, spec_path=SPEC_PATH)
    assert gate_b1.passed, f"Gate B1 failed: {gate_b1.errors}"

    raw = yaml.safe_load(SPEC_PATH.read_text(encoding="utf-8"))
    markers = raw["actors"][3]["bodies"]
    points = [(0.0, MASS_E19), (100.0, mass_e19(100.0)), (170.03, 0.0)]
    for body, (t_myr, m) in zip(markers, points):
        x, y = scene_xy(t_myr, m)
        assert abs(body["semi_major_au"] * 2.0 - math.hypot(x, y)) < 1e-4
        assert abs(body["m0_deg"] - (math.degrees(math.atan2(y, x)) - 5.0)) < 1e-3

    with np.load(out_dir / "truth_frames.npz", allow_pickle=False) as data:
        pos = data["actor_curve_scene_xyz"]
        r0 = np.linalg.norm(pos[0, :, :2], axis=1)
        r1 = np.linalg.norm(pos[-1, :, :2], axis=1)
        assert float(np.max(np.abs(r0 - r1))) < 0.01
        assert float(np.linalg.norm(pos[-1, 0, :] - pos[0, 0, :])) > 0.05

    pkg = json.loads((out_dir / "scene_package.json").read_text(encoding="utf-8"))
    assert pkg["schema_version"] == 2
    assert len(pkg["actors"]) == 4
    manifest = json.loads((out_dir / "frame_manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["frames"]) == 900
