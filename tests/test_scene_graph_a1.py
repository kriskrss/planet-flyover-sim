"""Phase 2 Proposal A1 tests: composable v2 scene graph, timelines, scene_package.json, and scene_runner."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import yaml

from sim_core.bake import bake_film
from sim_core.spec_schema import FilmSpec, load_spec
from verify.verify_spec import verify_spec
from verify.verify_truth import verify_truth

REPO_ROOT = Path(__file__).resolve().parent.parent


def _base_v2_spec(timeline: dict, actors: list[dict], slug: str = "test-v2-composable") -> dict:
    return {
        "schema_version": 2,
        "slug": slug,
        "template": "composable",
        "mode": "silent_sim",
        "duration_sec": 1.0,
        "fps": 24,
        "resolution": [540, 960],
        "hook": {"lines": ["Composable scene graph", "multi-actor test"], "color": "#A8E6CF"},
        "timeline": timeline,
        "actors": actors,
        "scale_map": {"scheme": "solar_system_log_v1", "inner_scale": 4.0, "log_base": 1.0},
        "camera": {
            "rig": "continuous_orbit_pullback",
            "keyframes": [
                {"t_sec": 0.0, "dist": 12.0, "elev_deg": 45.0, "azim_deg": -90.0, "target": "earth"},
                {"t_sec": 1.0, "dist": 15.0, "elev_deg": 40.0, "azim_deg": -70.0, "target": "earth"},
            ],
        },
        "hud": {"mode": "minimal_readout"},
    }


def test_v2_timeline_kinds_and_actor_schema() -> None:
    timelines = [
        {
            "kind": "integrated_clock",
            "start_yr": 0.0,
            "clock_schedule": [
                {"t_sec": 0.0, "rate_yr_per_sec": 0.5, "label": "PLANET CLOCK"},
                {"t_sec": 1.0, "rate_yr_per_sec": 0.5, "label": "PLANET CLOCK"},
            ],
        },
        {
            "kind": "calendar_utc",
            "start_yr": 2025.0,
            "start_utc": "2025-01-01T00:00:00",
            "end_utc": "2026-01-01T00:00:00",
            "label": "UTC CALENDAR",
        },
        {
            "kind": "parameter_sweep",
            "start_yr": 0.0,
            "param_name": "core_mass_msun",
            "param_start": 1.0,
            "param_end": 10.0,
            "label": "SOLAR EVOLUTION",
        },
        {
            "kind": "static_comparison",
            "start_yr": 0.0,
            "label": "STATIC COMPARISON",
        },
    ]
    actors = [
        {"id": "planets", "kind": "ephemeris_bodies", "bodies": ["Sun", "Earth"], "kernel": "de421"},
        {
            "id": "asteroids",
            "kind": "kepler_bodies",
            "bodies": [{"name": "TestRock", "semi_major_au": 1.05, "eccentricity": 0.1, "period_yr": 1.07}],
        },
        {"id": "hill", "kind": "reference_geometry", "geom_type": "hill_sphere", "center_body": "Earth", "radius_units": 0.8},
        {"id": "pole", "kind": "body_vectors", "body": "Earth", "vector_kind": "spin_pole", "length_units": 1.2},
    ]
    for tl in timelines:
        spec = FilmSpec.model_validate(_base_v2_spec(tl, actors))
        assert spec.schema_version == 2
        assert spec.epoch is not None
        assert len(spec.actors) == 4


def test_v2_composable_bake_gates_and_blender_scene_runner(tmp_path: Path) -> None:
    spec_dict = _base_v2_spec(
        timeline={
            "kind": "calendar_utc",
            "start_yr": 2025.0,
            "start_utc": "2025-01-01T00:00:00",
            "end_utc": "2025-06-01T00:00:00",
            "label": "2025 SKY",
        },
        actors=[
            {"id": "sol", "kind": "ephemeris_bodies", "bodies": ["Sun", "Earth", "Mars"], "kernel": "de421"},
            {
                "id": "rock",
                "kind": "kepler_bodies",
                "bodies": [{"name": "Kamo", "semi_major_au": 1.001, "eccentricity": 0.104, "period_yr": 1.001, "radius_units": 0.12}],
            },
            {"id": "hill", "kind": "reference_geometry", "geom_type": "hill_sphere", "center_body": "Earth", "radius_units": 0.6},
            {"id": "pole", "kind": "body_vectors", "body": "Earth", "vector_kind": "spin_pole", "length_units": 1.0},
            {
                "id": "sheet",
                "kind": "potential_sheet",
                "palette": "matte_grey",
                "grid_res": 96,
                "half_extent_units": 20.0,
                "wells": [{"name": "Sun", "x": 0.0, "y": 0.0, "W": 2.5, "eps": 1.0, "r_cut": 8.0}],
            },
        ],
    )
    spec_path = tmp_path / "spec.yaml"
    spec_path.write_text(yaml.safe_dump(spec_dict), encoding="utf-8")
    script_path = tmp_path / "SCRIPT.md"
    script_path.write_text(
        "Space itself is not a physical membrane. Ephemerides from NASA/JPL. Bodies are scaled for visibility.\n",
        encoding="utf-8",
    )

    gate_a = verify_spec(spec_path, script_path=script_path)
    assert gate_a.passed, f"Gate A failed: {gate_a.errors}"

    out_dir = tmp_path / "out"
    summary = bake_film(spec_path, out_dir)
    assert summary["actors_count"] == 5
    pkg_path = out_dir / "scene_package.json"
    assert pkg_path.exists()
    pkg = json.loads(pkg_path.read_text(encoding="utf-8"))
    assert pkg["schema_version"] == 2
    assert len(pkg["actors"]) == 5

    gate_b1 = verify_truth(out_dir, spec_path=spec_path)
    assert gate_b1.passed, f"Gate B1 failed: {gate_b1.errors}"

    # Verify scene_runner has zero pydantic/pyyaml/astropy imports
    runner_src = (REPO_ROOT / "blender_kit" / "scene_runner.py").read_text(encoding="utf-8")
    for forbidden in ("import pydantic", "import yaml", "import astropy", "from sim_core"):
        assert forbidden not in runner_src

    # Headless Blender 5.3 preview + sharded execution
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)
    proc = subprocess.run(
        [
            "blender", "-b", "--python-exit-code", "1", "--python-use-system-env",
            "--python", str(REPO_ROOT / "blender_kit" / "scene_runner.py"), "--",
            "--truth", str(out_dir / "truth_frames.npz"),
            "--out", str(out_dir),
            "--preview", "--force", "--samples", "4",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"scene_runner failed:\n{proc.stderr}\n{proc.stdout}"
    pngs = sorted((out_dir / "preview_3d").glob("frame_*.png"))
    assert len(pngs) >= 2
    assert (out_dir / "screen_anchors.json").exists()

    # Verify sharded execution via --frame-start / --frame-end / --anchors-out
    shard_anchors = out_dir / "anchors_shard0.json"
    proc_sh = subprocess.run(
        [
            "blender", "-b", "--python-exit-code", "1", "--python-use-system-env",
            "--python", str(REPO_ROOT / "blender_kit" / "scene_runner.py"), "--",
            "--truth", str(out_dir / "truth_frames.npz"),
            "--out", str(out_dir),
            "--frame-start", "0", "--frame-end", "2",
            "--anchors-out", str(shard_anchors),
            "--force", "--samples", "4",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_sh.returncode == 0, f"scene_runner shard failed:\n{proc_sh.stderr}"
    sh_data = json.loads(shard_anchors.read_text(encoding="utf-8"))
    assert len(sh_data["frames"]) == 2


def test_v1_bake_emits_scene_package_and_keeps_truth_bit_identical(tmp_path: Path) -> None:
    spec_path = REPO_ROOT / "films" / "the-closest-planet" / "spec.yaml"
    delivered_npz = REPO_ROOT / "films" / "the-closest-planet" / "out" / "truth_frames.npz"
    expected_sha = hashlib.sha256(delivered_npz.read_bytes()).hexdigest()

    out_dir = tmp_path / "tcp_out"
    bake_film(spec_path, out_dir)
    actual_sha = hashlib.sha256((out_dir / "truth_frames.npz").read_bytes()).hexdigest()
    assert actual_sha == expected_sha
    assert (out_dir / "scene_package.json").exists()
    pkg = json.loads((out_dir / "scene_package.json").read_text(encoding="utf-8"))
    assert pkg["schema_version"] == 1
    assert pkg["slug"] == "the-closest-planet"
