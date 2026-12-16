"""F2-28 New Horizons at Arrokoth: Closest Flyby of the Farthest Object.

Composable v2 schematic sim, not a SPICE replay. NASA Arrokoth
in-depth page and Stern et al. 2019: flyby 1 Jan 2019, closest
approach 3,538 km, 43.4 AU from the Sun. Spencer et al. 2020:
about 36 km long, lobes about 21 and 15 km. McKinnon et al.
2020: merger under about 3 m/s, a model estimate.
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
SPEC_PATH = REPO_ROOT / "films" / "arrokoth-flyby" / "spec.yaml"
SCRIPT_PATH = REPO_ROOT / "films" / "arrokoth-flyby" / "SCRIPT.md"


def test_arrokoth_flyby_spec_loads_and_gate_a_passes() -> None:
    spec = load_spec(SPEC_PATH)
    assert spec.schema_version == 2
    assert spec.slug == "arrokoth-flyby"
    assert spec.duration_sec == 30.0
    assert spec.fps == 30
    assert [a.kind for a in spec.actors] == ["kepler_bodies"] * 3
    counts = [len(a.bodies) for a in spec.actors]
    assert counts == [48, 2, 1]
    gate_a = verify_spec(SPEC_PATH, script_path=SCRIPT_PATH)
    assert gate_a.passed, f"Gate A failed: {gate_a.errors}"


def test_arrokoth_flyby_numbers() -> None:
    # Closest approach in body lengths: 3538 / 36 is about 98.
    assert abs(3538 / 36 - 98.3) < 0.1
    # 43.4 AU in km is about 6.5 billion km.
    assert abs(43.4 * 149.6e6 - 6.49e9) < 0.02e9
    # Clock: 30 s at 0.0333333 yr/s is 1 year of marker time,
    # half of its 2-year schematic period: one flyby pass.
    assert abs(0.0333333 * 30.0 - 1.0) < 1e-4

    raw = yaml.safe_load(SPEC_PATH.read_text(encoding="utf-8"))
    ring = raw["actors"][0]["bodies"]
    assert len(ring) == 48
    nh = raw["actors"][2]["bodies"][0]
    assert nh["name"] == "New Horizons"
    # Periapsis touches the range ring radius.
    periapsis = nh["semi_major_au"] * (1.0 - nh["eccentricity"])
    assert abs(periapsis - ring[0]["semi_major_au"]) < 1e-9


def test_arrokoth_flyby_bake_layout(tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    summary = bake_film(SPEC_PATH, out_dir)
    assert summary["num_frames"] == 900
    assert summary["actors_count"] == 3

    gate_b1 = verify_truth(out_dir, spec_path=SPEC_PATH)
    assert gate_b1.passed, f"Gate B1 failed: {gate_b1.errors}"

    with np.load(out_dir / "truth_frames.npz", allow_pickle=False) as data:
        pos = data["actor_new-horizons_scene_xyz"]
        radii = np.linalg.norm(pos[:, 0, :2], axis=1)
        # Closest approach at mid-film: scene radius 2 * 0.7425.
        assert abs(float(np.min(radii)) - 1.485) < 0.05
        mid = int(np.argmin(radii))
        assert 400 < mid < 500
        # Starts and ends well outside the range ring.
        assert float(radii[0]) > 2.5
        assert float(radii[-1]) > 2.5
        lobes = data["actor_arrokoth_scene_xyz"]
        assert lobes.shape[1] == 2
        # Lobes stay put: static schematic discs.
        assert float(np.max(np.linalg.norm(lobes[-1] - lobes[0], axis=1))) < 0.01

    pkg = json.loads((out_dir / "scene_package.json").read_text(encoding="utf-8"))
    assert pkg["schema_version"] == 2
    assert len(pkg["actors"]) == 3
    manifest = json.loads((out_dir / "frame_manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["frames"]) == 900
