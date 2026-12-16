"""F2-21 Solar Maximum Was Declared on 15 October 2024.

Composable v2 chart sim of the WDC-SILSO sunspot record for
Solar Cycle 25: monthly means January 2019 to November 2026,
13-month smoothed January 2019 to May 2026, declaration line
at 15 October 2024. Smoothed peak 160.9 in October 2024,
monthly peak 216.0 in August 2024. NASA and NOAA declared
the maximum period on 15 October 2024; the exact peak month
was settled later from the smoothed series.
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
SPEC_PATH = REPO_ROOT / "films" / "solar-maximum-declared" / "spec.yaml"
SCRIPT_PATH = REPO_ROOT / "films" / "solar-maximum-declared" / "SCRIPT.md"

SMOOTHED_PEAK = 160.9       # October 2024, WDC-SILSO SN_ms_tot_V2.0
MONTHLY_PEAK = 216.0        # August 2024, WDC-SILSO SN_m_tot_V2.0
DECLARATION_YR = 2024 + 9.5 / 12  # mid-October 2024


def scene_xy(yr: float, sn: float) -> tuple[float, float]:
    return (yr - 2023.0) * 1.05, (sn - 105.0) / 38.0


def test_solar_spec_loads_and_gate_a_passes() -> None:
    spec = load_spec(SPEC_PATH)
    assert spec.schema_version == 2
    assert spec.slug == "solar-maximum-declared"
    assert spec.duration_sec == 30.0
    assert spec.fps == 30
    assert [a.kind for a in spec.actors] == ["kepler_bodies"] * 5
    counts = {a.id: len(a.bodies) for a in spec.actors}
    assert counts["monthly"] == 95
    assert counts["smoothed"] == 89
    gate_a = verify_spec(SPEC_PATH, script_path=SCRIPT_PATH)
    assert gate_a.passed, f"Gate A failed: {gate_a.errors}"


def test_solar_numbers() -> None:
    # Smoothed peak sits below the highest single month, which is
    # the point of the film: smoothing picks the peak month.
    assert SMOOTHED_PEAK < MONTHLY_PEAK
    # September 2024 fell to 141.1 after the August peak.
    assert MONTHLY_PEAK - 141.1 > 70.0
    # Declaration day daily value 109 ran well under 3 Oct at 207.
    assert 207 - 109 == 98


def test_solar_bake_layout(tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    summary = bake_film(SPEC_PATH, out_dir)
    assert summary["num_frames"] == 900
    assert summary["actors_count"] == 5

    gate_b1 = verify_truth(out_dir, spec_path=SPEC_PATH)
    assert gate_b1.passed, f"Gate B1 failed: {gate_b1.errors}"

    raw = yaml.safe_load(SPEC_PATH.read_text(encoding="utf-8"))
    # Marker bodies sit at the declared chart mapping: phys radius
    # is half the scene radius (2.0 scene units per phys unit) and
    # m0 is the chart angle minus the 5 degree starting turn.
    markers = raw["actors"][4]["bodies"]
    for body, (yr, sn) in zip(
        markers, [(DECLARATION_YR, SMOOTHED_PEAK), (2024 + 7.5 / 12, MONTHLY_PEAK)]
    ):
        x, y = scene_xy(yr, sn)
        assert abs(body["semi_major_au"] * 2.0 - math.hypot(x, y)) < 1e-4
        assert abs(body["m0_deg"] - (math.degrees(math.atan2(y, x)) - 5.0)) < 1e-3

    with np.load(out_dir / "truth_frames.npz", allow_pickle=False) as data:
        pos = data["actor_smoothed_scene_xyz"]
        # Chart turns as one rigid piece: radii hold, points move.
        r0 = np.linalg.norm(pos[0, :, :2], axis=1)
        r1 = np.linalg.norm(pos[-1, :, :2], axis=1)
        assert float(np.max(np.abs(r0 - r1))) < 0.01
        assert float(np.linalg.norm(pos[-1, 40, :] - pos[0, 40, :])) > 0.05

    pkg = json.loads((out_dir / "scene_package.json").read_text(encoding="utf-8"))
    assert pkg["schema_version"] == 2
    assert len(pkg["actors"]) == 5
    manifest = json.loads((out_dir / "frame_manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["frames"]) == 900
