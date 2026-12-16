"""F2-25 The Fastest Spinning Neutron Star: 716 Times Per Second.

Composable v2 spin-ratio sim of PSR J1748-2446ad at
716.35556 Hz (Hessels et al., Science, 2006, Green Bank
Telescope, Terzan 5 at about 5.9 kpc). Four rings slowed
by one factor, about 358: pulsar 60 turns in the film,
helicopter rotor (about 5 Hz) 0.42 turns, Jupiter and
Earth under a thousandth of a turn. Radius under 16 km;
equatorial speed 45,000 km/s at 10 km radius, 54,000 at
12 km, 72,000 only at the 16 km upper limit.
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
SPEC_PATH = REPO_ROOT / "films" / "fastest-pulsar-716hz" / "spec.yaml"
SCRIPT_PATH = REPO_ROOT / "films" / "fastest-pulsar-716hz" / "SCRIPT.md"

F_HZ = 716.35556
C_KM_S = 299792.458


def test_fastest_pulsar_spec_loads_and_gate_a_passes() -> None:
    spec = load_spec(SPEC_PATH)
    assert spec.schema_version == 2
    assert spec.slug == "fastest-pulsar-716hz"
    assert spec.duration_sec == 30.0
    assert spec.fps == 30
    assert [a.kind for a in spec.actors] == ["kepler_bodies"] * 5
    counts = {a.id: len(a.bodies) for a in spec.actors}
    assert counts["pulsar-ring"] == 60
    assert counts["heli-ring"] == 60
    assert counts["jupiter-ring"] == 60
    assert counts["earth-ring"] == 60
    assert counts["markers"] == 5
    gate_a = verify_spec(SPEC_PATH, script_path=SCRIPT_PATH)
    assert gate_a.passed, f"Gate A failed: {gate_a.errors}"


def test_fastest_pulsar_numbers() -> None:
    assert abs(1000.0 / F_HZ - 1.39595482) < 1e-6
    assert abs(F_HZ * 60.0 - 42981.3) < 0.1
    for radius, expect_km_s, expect_pct in [
        (10.0, 45010.0, 15.0),
        (12.0, 54012.0, 18.0),
        (16.0, 72016.0, 24.0),
    ]:
        v = 2.0 * math.pi * radius * F_HZ
        assert abs(v - expect_km_s) < 5.0
        assert abs(v / C_KM_S * 100.0 - expect_pct) < 0.1
    # Film slowdown and true-ratio turns.
    assert abs(F_HZ / 2.0 - 358.18) < 0.01
    assert abs(60.0 * 5.0 / F_HZ - 0.4188) < 1e-3
    assert 60.0 * (1.0 / (9.925 * 3600.0)) / F_HZ < 0.001
    assert 60.0 * (1.0 / 86164.0) / F_HZ < 0.001
    # Terzan 5 at 5.9 kpc is about 19,000 light-years.
    assert abs(5.9 * 3261.56 - 19243.0) < 5.0


def test_fastest_pulsar_bake_layout(tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    summary = bake_film(SPEC_PATH, out_dir)
    assert summary["num_frames"] == 900
    assert summary["actors_count"] == 5

    gate_b1 = verify_truth(out_dir, spec_path=SPEC_PATH)
    assert gate_b1.passed, f"Gate B1 failed: {gate_b1.errors}"

    raw = yaml.safe_load(SPEC_PATH.read_text(encoding="utf-8"))
    markers = raw["actors"][4]["bodies"]
    periods = [b["period_yr"] for b in markers]
    # One film spans 1.0 clock-year, so turns = 1 / period_yr.
    assert abs(1.0 / periods[0] - 60.0) < 1e-6
    assert abs(1.0 / periods[1] - 0.4188) < 1e-3
    assert 1.0 / periods[2] < 0.001
    assert 1.0 / periods[3] < 0.001

    with np.load(out_dir / "truth_frames.npz", allow_pickle=False) as data:
        pos = data["actor_markers_scene_xyz"]
        # Pulsar marker circles its ring and returns near start
        # after an integer 60 turns; helicopter marker moves
        # about 151 degrees; Earth marker barely moves.
        radii = np.linalg.norm(pos[:, 0, :2], axis=1)
        assert float(np.max(np.abs(radii - 1.1))) < 0.01
        # Last frame is 899/900 through the film: 59.93 turns,
        # 24 degrees short of closing the 60th, chord about 0.46.
        assert float(np.linalg.norm(pos[-1, 0, :2] - pos[0, 0, :2])) < 0.5
        assert float(np.linalg.norm(pos[455, 0, :2] - pos[0, 0, :2])) > 0.5
        heli_travel = float(np.linalg.norm(pos[-1, 1, :2] - pos[0, 1, :2]))
        assert heli_travel > 2.5
        earth_travel = float(np.linalg.norm(pos[-1, 3, :2] - pos[0, 3, :2]))
        assert earth_travel < 0.01

    pkg = json.loads((out_dir / "scene_package.json").read_text(encoding="utf-8"))
    assert pkg["schema_version"] == 2
    assert len(pkg["actors"]) == 5
    manifest = json.loads((out_dir / "frame_manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["frames"]) == 900
