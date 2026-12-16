"""F2-24 A Repeating Fast Radio Burst With a 16.35-Day Clock.

Composable v2 clock-face sim of FRB 180916.J0158+65.
Period 16.35 +/- 0.15 days; 38 bursts all inside a 5-day
phase window, half inside 0.6 days (CHIME/FRB
Collaboration, Nature, 2020). Host is a star-forming
region in a massive spiral galaxy at z = 0.0337, about
500 million light-years away (Marcote et al., Nature,
2020). The brief's 4 active / 12 quiet days are corrected
to the published 5 / 11.35.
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
SPEC_PATH = REPO_ROOT / "films" / "frb-16-day-clock" / "spec.yaml"
SCRIPT_PATH = REPO_ROOT / "films" / "frb-16-day-clock" / "SCRIPT.md"

PERIOD_DAYS = 16.35
ACTIVE_DAYS = 5.0
HALF_WINDOW_DAYS = 0.6
CENTRE_DEG = 90.0


def test_frb_16_day_clock_spec_loads_and_gate_a_passes() -> None:
    spec = load_spec(SPEC_PATH)
    assert spec.schema_version == 2
    assert spec.slug == "frb-16-day-clock"
    assert spec.duration_sec == 30.0
    assert spec.fps == 30
    assert [a.kind for a in spec.actors] == ["kepler_bodies"] * 4
    counts = {a.id: len(a.bodies) for a in spec.actors}
    assert counts["active-arc"] == 45
    assert counts["quiet-arc"] == 50
    assert counts["bursts"] == 38
    assert counts["marker"] == 2
    gate_a = verify_spec(SPEC_PATH, script_path=SCRIPT_PATH)
    assert gate_a.passed, f"Gate A failed: {gate_a.errors}"


def test_frb_16_day_clock_numbers() -> None:
    span_deg = 360.0 * ACTIVE_DAYS / PERIOD_DAYS
    assert abs(span_deg - 110.09) < 0.01
    assert abs((PERIOD_DAYS - ACTIVE_DAYS) - 11.35) < 1e-9
    half_deg = 360.0 * HALF_WINDOW_DAYS / PERIOD_DAYS
    assert abs(half_deg - 13.21) < 0.01
    # Marker screen time split across the 30 s film.
    assert abs(30.0 * ACTIVE_DAYS / PERIOD_DAYS - 9.17) < 0.01
    assert abs(30.0 * (PERIOD_DAYS - ACTIVE_DAYS) / PERIOD_DAYS - 20.83) < 0.01
    # Film time speedup.
    assert abs(PERIOD_DAYS * 86400.0 / 30.0 - 47088.0) < 1.0
    # z = 0.0337 sits at roughly 500 million light-years.
    assert 450.0 < 0.0337 * 3.0e5 / 70.0 * 3.26 < 550.0


def test_frb_16_day_clock_bake_layout(tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    summary = bake_film(SPEC_PATH, out_dir)
    assert summary["num_frames"] == 900
    assert summary["actors_count"] == 4

    gate_b1 = verify_truth(out_dir, spec_path=SPEC_PATH)
    assert gate_b1.passed, f"Gate B1 failed: {gate_b1.errors}"

    raw = yaml.safe_load(SPEC_PATH.read_text(encoding="utf-8"))
    span_deg = 360.0 * ACTIVE_DAYS / PERIOD_DAYS
    active = raw["actors"][0]["bodies"]
    assert abs(active[0]["m0_deg"] - (CENTRE_DEG - span_deg / 2.0)) < 1e-3
    assert abs(active[-1]["m0_deg"] - (CENTRE_DEG + span_deg / 2.0)) < 1e-3

    bursts = raw["actors"][2]["bodies"]
    half_deg = 360.0 * HALF_WINDOW_DAYS / PERIOD_DAYS
    in_half = [
        b for b in bursts
        if abs(b["m0_deg"] - CENTRE_DEG) <= half_deg / 2.0 + 1e-6
    ]
    assert len(in_half) == 19
    for b in bursts:
        assert abs(b["m0_deg"] - CENTRE_DEG) <= span_deg / 2.0

    marker = raw["actors"][3]["bodies"][0]
    assert marker["period_yr"] == 1.0
    assert abs(marker["m0_deg"] - (CENTRE_DEG - span_deg / 2.0)) < 1e-3

    with np.load(out_dir / "truth_frames.npz", allow_pickle=False) as data:
        pos = data["actor_marker_scene_xyz"]
        # Marker sweeps the full ring and returns near its start.
        assert float(np.linalg.norm(pos[450, 0, :2] - pos[0, 0, :2])) > 4.0
        assert float(np.linalg.norm(pos[-1, 0, :2] - pos[0, 0, :2])) < 0.1
        radii = np.linalg.norm(pos[:, 0, :2], axis=1)
        assert float(np.max(np.abs(radii - 2.6))) < 0.01

    pkg = json.loads((out_dir / "scene_package.json").read_text(encoding="utf-8"))
    assert pkg["schema_version"] == 2
    assert len(pkg["actors"]) == 4
    manifest = json.loads((out_dir / "frame_manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["frames"]) == 900
