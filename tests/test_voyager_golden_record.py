"""F3-15 Voyager 1 at One Light-Day, Golden Record's Playlist.

Composable v2 spec, bake, and voyage truth: Jupiter and Saturn
at true relative radii (5.203, 9.537 AU) and periods; the
heliopause ring at 121.6 AU; the Voyager marker on its
schematic ellipse (a 87.07 AU, e 0.9885) out to 173.1 AU.
Live status at build: carrier only, no data, since 14 Nov 2026.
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
SPEC_PATH = REPO_ROOT / "films" / "voyager-golden-record" / "spec.yaml"
SCRIPT_PATH = REPO_ROOT / "films" / "voyager-golden-record" / "SCRIPT.md"


def test_voyager_golden_record_spec_loads_and_gate_a_passes() -> None:
    spec = load_spec(SPEC_PATH)
    assert spec.schema_version == 2
    assert spec.slug == "voyager-golden-record"
    assert spec.duration_sec == 30.0
    assert spec.fps == 30
    assert [b["name"] for b in spec.actors[0].bodies] == [
        "Sun", "Jupiter", "Saturn", "Heliopause", "Voyager1",
    ]
    gate_a = verify_spec(SPEC_PATH, script_path=SCRIPT_PATH)
    assert gate_a.passed, f"Gate A failed: {gate_a.errors}"


def test_voyager_golden_record_bake_orbits(tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    summary = bake_film(SPEC_PATH, out_dir)
    assert summary["num_frames"] == 900
    gate_b1 = verify_truth(out_dir, spec_path=SPEC_PATH)
    assert gate_b1.passed, f"Gate B1 failed: {gate_b1.errors}"
    with np.load(out_dir / "truth_frames.npz", allow_pickle=False) as data:
        pos = data["actor_voyage_pos_au"]
        assert pos.shape == (900, 5, 3)
        r = [np.linalg.norm(pos[:, i, :], axis=1) for i in range(5)]
        assert np.max(np.abs(r[1] - 5.203)) < 0.001
        assert np.max(np.abs(r[2] - 9.537)) < 0.001
        assert np.max(np.abs(r[3] - 121.6)) < 0.01
        # Schematic ellipse: starts at Earth's distance, ends at
        # one light-day, moving outward the whole film.
        assert abs(float(r[4][0]) - 1.0) < 0.05
        assert abs(float(r[4][-1]) - 173.1) < 1.0
        assert float(r[4][-1]) > float(r[4][450]) > float(r[4][0])
    pkg = json.loads((out_dir / "scene_package.json").read_text(encoding="utf-8"))
    assert pkg["actors"][0]["names"] == [
        "Sun", "Jupiter", "Saturn", "Heliopause", "Voyager1",
    ]


def test_voyager_golden_record_spec_yaml_values() -> None:
    raw = yaml.safe_load(SPEC_PATH.read_text(encoding="utf-8"))
    bodies = raw["actors"][0]["bodies"]
    assert bodies[3]["semi_major_au"] == 121.6
    assert bodies[4]["semi_major_au"] == 87.07
    assert bodies[4]["eccentricity"] == 0.9885
    assert raw["scale_map"]["units_per_phys"] == 0.04
