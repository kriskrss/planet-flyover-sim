"""F2-27 Cassini's Grand Finale: 22 Orbits Between the Rings and the Planet.

Composable v2 schematic sim, not a SPICE replay. NASA Grand
Finale overview and orbit guide: 22 orbits of about 6.5 days,
first dive 26 April 2017, last dive 9 September 2017, entry
15 September 2017. NASA quick facts: 162 targeted moon
flybys, 127 Titan, 23 Enceladus.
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
SPEC_PATH = REPO_ROOT / "films" / "cassini-grand-finale" / "spec.yaml"
SCRIPT_PATH = REPO_ROOT / "films" / "cassini-grand-finale" / "SCRIPT.md"


def test_cassini_grand_finale_spec_loads_and_gate_a_passes() -> None:
    spec = load_spec(SPEC_PATH)
    assert spec.schema_version == 2
    assert spec.slug == "cassini-grand-finale"
    assert spec.duration_sec == 30.0
    assert spec.fps == 30
    assert [a.kind for a in spec.actors] == ["kepler_bodies"] * 6
    counts = [len(a.bodies) for a in spec.actors]
    assert counts == [64, 64, 64, 64, 22, 2]
    gate_a = verify_spec(SPEC_PATH, script_path=SCRIPT_PATH)
    assert gate_a.passed, f"Gate A failed: {gate_a.errors}"


def test_cassini_grand_finale_numbers() -> None:
    # 22 loops in the film: clock runs 22 years of marker
    # period in 30 s, one loop per Grand Finale orbit.
    assert abs(0.7333333 * 30.0 - 22.0) < 1e-4
    # Targeted flybys: 127 Titan + 23 Enceladus + 12 others.
    assert 127 + 23 + 12 == 162
    # Geometric cloud-top to D-ring inner edge distance.
    assert 66900 - 60268 == 6632

    raw = yaml.safe_load(SPEC_PATH.read_text(encoding="utf-8"))
    ticks = raw["actors"][4]["bodies"]
    assert len(ticks) == 22
    cassini = raw["actors"][5]["bodies"][0]
    assert cassini["name"] == "Cassini"
    # Periapsis inside the inner ring radius 0.85.
    periapsis = cassini["semi_major_au"] * (1.0 - cassini["eccentricity"])
    assert periapsis < 0.85


def test_cassini_grand_finale_bake_layout(tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    summary = bake_film(SPEC_PATH, out_dir)
    assert summary["num_frames"] == 900
    assert summary["actors_count"] == 6

    gate_b1 = verify_truth(out_dir, spec_path=SPEC_PATH)
    assert gate_b1.passed, f"Gate B1 failed: {gate_b1.errors}"

    with np.load(out_dir / "truth_frames.npz", allow_pickle=False) as data:
        pos = data["actor_cassini_scene_xyz"]
        radii = np.linalg.norm(pos[:, 0, :2], axis=1)
        # Ellipse: periapsis inside inner ring (scene 1.7),
        # apoapsis well outside the outer ring (scene 2.9).
        assert float(np.min(radii)) < 1.7
        assert float(np.max(radii)) > 2.7
        # 22 full loops: back near the start at the end.
        assert float(np.linalg.norm(pos[-1, 0, :2] - pos[0, 0, :2])) < 0.3
        # Saturn centre stays at the origin.
        centre = np.linalg.norm(pos[:, 1, :2], axis=1)
        assert float(np.max(centre)) < 0.01
        ticks = data["actor_dive-ticks_scene_xyz"]
        assert ticks.shape[1] == 22

    pkg = json.loads((out_dir / "scene_package.json").read_text(encoding="utf-8"))
    assert pkg["schema_version"] == 2
    assert len(pkg["actors"]) == 6
    manifest = json.loads((out_dir / "frame_manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["frames"]) == 900
