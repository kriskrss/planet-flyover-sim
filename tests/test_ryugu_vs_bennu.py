"""F2-16 Ryugu vs Bennu: 5.4 g vs 121.6 g.

Composable v2 static comparison: both asteroids at true mean size
(Ryugu 896 m, Bennu 490 m) with each returned sample drawn as a
row of 5-gram beads. Hayabusa2 returned 5.4 g against a 0.1 g
minimum (JAXA, 2020); OSIRIS-REx returned 121.6 g against a 60 g
requirement (NASA, 15 February 2024). The ratio is about 22.5.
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
SPEC_PATH = REPO_ROOT / "films" / "ryugu-vs-bennu" / "spec.yaml"
SCRIPT_PATH = REPO_ROOT / "films" / "ryugu-vs-bennu" / "SCRIPT.md"

# Published values.
RYUGU_SAMPLE_G = 5.4
RYUGU_MINIMUM_G = 0.1
BENNU_SAMPLE_G = 121.6
BENNU_REQUIREMENT_G = 60.0
RYUGU_DIAMETER_M = 896.0
BENNU_DIAMETER_M = 490.0
BEAD_G = 5.0


def test_ryugu_vs_bennu_spec_loads_and_gate_a_passes() -> None:
    spec = load_spec(SPEC_PATH)
    assert spec.schema_version == 2
    assert spec.slug == "ryugu-vs-bennu"
    assert spec.duration_sec == 30.0
    assert spec.fps == 30
    assert len(spec.actors) == 1
    assert spec.actors[0].kind == "kepler_bodies"
    names = [b["name"] for b in spec.actors[0].bodies]
    assert names[0] == "Ryugu"
    assert names[1] == "Bennu"
    # 1 full cyan bead + partial, 24 full gold beads + partial.
    assert names[2] == "Ryugu sample bead 1"
    assert names[3] == "Ryugu sample partial"
    assert names[4:28] == [f"Bennu sample bead {i}" for i in range(1, 25)]
    assert names[28] == "Bennu sample partial"
    gate_a = verify_spec(SPEC_PATH, script_path=SCRIPT_PATH)
    assert gate_a.passed, f"Gate A failed: {gate_a.errors}"


def test_ryugu_vs_bennu_mass_numbers() -> None:
    # The headline ratio and both minimums beaten.
    assert abs(BENNU_SAMPLE_G / RYUGU_SAMPLE_G - 22.52) < 0.01
    assert abs(RYUGU_SAMPLE_G / RYUGU_MINIMUM_G - 54.0) < 1e-9
    assert abs(BENNU_SAMPLE_G / BENNU_REQUIREMENT_G - 2.03) < 0.01
    # Bead counts reconstruct both masses.
    assert 1 * BEAD_G + 0.4 == RYUGU_SAMPLE_G
    assert abs(24 * BEAD_G + 1.6 - BENNU_SAMPLE_G) < 1e-9
    # Ryugu is the larger asteroid and gave the smaller sample.
    assert RYUGU_DIAMETER_M > BENNU_DIAMETER_M
    assert RYUGU_SAMPLE_G < BENNU_SAMPLE_G


def test_ryugu_vs_bennu_bake_layout(tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    summary = bake_film(SPEC_PATH, out_dir)
    assert summary["num_frames"] == 900
    assert summary["actors_count"] == 1

    gate_b1 = verify_truth(out_dir, spec_path=SPEC_PATH)
    assert gate_b1.passed, f"Gate B1 failed: {gate_b1.errors}"

    raw = yaml.safe_load(SPEC_PATH.read_text(encoding="utf-8"))
    bodies = raw["actors"][0]["bodies"]
    # Discs are true mean radii at 1.6 units per km.
    assert abs(bodies[0]["radius_units"] - RYUGU_DIAMETER_M / 2.0 / 1000.0 * 1.6) < 1e-9
    assert abs(bodies[1]["radius_units"] - BENNU_DIAMETER_M / 2.0 / 1000.0 * 1.6) < 1e-9
    # Partial beads: area matches mass share of a full bead.
    full_r = bodies[2]["radius_units"]
    assert abs(bodies[3]["radius_units"] - full_r * math.sqrt(0.4 / BEAD_G)) < 1e-9
    assert abs(bodies[28]["radius_units"] - full_r * math.sqrt(1.6 / BEAD_G)) < 1e-9

    with np.load(out_dir / "truth_frames.npz", allow_pickle=False) as data:
        pos = data["actor_comparison_scene_xyz"]
        assert pos.shape == (900, 29, 3)
        # Static comparison: nothing in the layout moves.
        assert float(np.max(np.abs(pos - pos[0]))) < 0.01
        # Ryugu sits left of Bennu in scene x at frame 0.
        assert pos[0, 0, 0] < pos[0, 1, 0]

    pkg = json.loads((out_dir / "scene_package.json").read_text(encoding="utf-8"))
    assert pkg["schema_version"] == 2
    assert len(pkg["actors"][0]["names"]) == 29
    manifest = json.loads((out_dir / "frame_manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["frames"]) == 900
