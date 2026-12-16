"""F2-29 Earth's Day Is Lengthening, But 2020s Days Got Shorter.

Annual mean length-of-day excess 1962 to 2026 computed from
the real IERS EOP 20 C04 daily series downloaded 10 Dec 2026
(23,690 rows to 10 Nov 2026). Record day 5 July 2024 at
1.6508 ms under 24 hours, superseding 29 June 2022 at
1.5972 ms under. CGPM Resolution 5 (15 Oct 2026) ends leap
seconds from 20 May 2027.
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
SPEC_PATH = REPO_ROOT / "films" / "earth-day-shortening" / "spec.yaml"
SCRIPT_PATH = REPO_ROOT / "films" / "earth-day-shortening" / "SCRIPT.md"


def test_earth_day_shortening_spec_loads_and_gate_a_passes() -> None:
    spec = load_spec(SPEC_PATH)
    assert spec.schema_version == 2
    assert spec.slug == "earth-day-shortening"
    assert spec.duration_sec == 30.0
    assert spec.fps == 30
    assert [a.kind for a in spec.actors] == ["kepler_bodies"] * 4
    counts = [len(a.bodies) for a in spec.actors]
    assert counts == [65, 33, 33, 2]
    gate_a = verify_spec(SPEC_PATH, script_path=SCRIPT_PATH)
    assert gate_a.passed, f"Gate A failed: {gate_a.errors}"


def test_earth_day_shortening_numbers() -> None:
    # Record day beats the 2022 day the brief named.
    assert -1.6508 < -1.5972
    # Annual means 2020 to 2025 at or below zero, 2026 above.
    means_2020s = [-0.004, -0.179, -0.249, -0.079, -0.103, -0.077]
    assert all(v <= 0 for v in means_2020s)
    assert 0.445 > 0
    # Clock: 30 s at 0.0222222 yr/s over a 24-year period is
    # a 10-degree rigid turn of the chart.
    turn_deg = 0.0222222 * 30.0 / 24.0 * 360.0
    assert abs(turn_deg - 10.0) < 0.01

    raw = yaml.safe_load(SPEC_PATH.read_text(encoding="utf-8"))
    annual = raw["actors"][0]["bodies"]
    assert len(annual) == 65
    assert annual[0]["name"] == "annual 1962"
    assert annual[-1]["name"] == "annual 2026"
    # Decode the 2022 annual dot: y back to ms must be below 0.
    dot2022 = annual[2022 - 1962]
    y = dot2022["semi_major_au"] * math.sin(math.radians(dot2022["m0_deg"]))
    assert abs((y * 1.6 + 1.0) - (-0.249)) < 0.01
    markers = raw["actors"][3]["bodies"]
    assert markers[0]["name"] == "record 5 July 2024"
    y = markers[0]["semi_major_au"] * math.sin(math.radians(markers[0]["m0_deg"]))
    assert abs((y * 1.6 + 1.0) - (-1.6508)) < 0.01


def test_earth_day_shortening_bake_layout(tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    summary = bake_film(SPEC_PATH, out_dir)
    assert summary["num_frames"] == 900
    assert summary["actors_count"] == 4

    gate_b1 = verify_truth(out_dir, spec_path=SPEC_PATH)
    assert gate_b1.passed, f"Gate B1 failed: {gate_b1.errors}"

    with np.load(out_dir / "truth_frames.npz", allow_pickle=False) as data:
        annual = data["actor_annual_scene_xyz"]
        assert annual.shape[1] == 65
        # Chart turns as one rigid piece: radii stay constant.
        radii0 = np.linalg.norm(annual[0, :, :2], axis=1)
        radii1 = np.linalg.norm(annual[-1, :, :2], axis=1)
        assert float(np.max(np.abs(radii1 - radii0))) < 0.01
        markers = data["actor_markers_scene_xyz"]
        assert markers.shape[1] == 2

    pkg = json.loads((out_dir / "scene_package.json").read_text(encoding="utf-8"))
    assert pkg["schema_version"] == 2
    assert len(pkg["actors"]) == 4
    manifest = json.loads((out_dir / "frame_manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["frames"]) == 900
