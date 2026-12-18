"""Rig v5 adversarial review fixes (Dec 15, 2026): regression tests.

Each test pins one BLOCKED finding so it cannot return silently:
sky-dome frame, peg table in git, Cassini parent orbit, eclipse
anchors, magnetosphere faces, SSIM comparability, bridge wiring,
DEM status reporting, mission segment consumer.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]


def test_sky_dome_equatorial_input_not_rotated_again():
    from sim_core.sky_dome import heliocentric_to_alt_az

    when = datetime(2024, 4, 8, 17, 0, tzinfo=timezone.utc)
    earth = np.array([1.0, 0.0, 0.0])
    # Target due north in equatorial coordinates: dec +90, altitude
    # equals observer latitude whatever the hour angle.
    target = earth + np.array([0.0, 0.0, 0.01])
    out = heliocentric_to_alt_az(
        target, earth, 39.0, -98.0, when,
        target_frame="equatorial", earth_frame="equatorial")
    assert out["dec_deg"] == pytest.approx(90.0, abs=0.01)
    assert out["alt_deg"] == pytest.approx(39.0, abs=0.01)
    # The same numbers read as ecliptic must give a different dec:
    # that difference was the 7.2 degree Moon altitude bug.
    wrong = heliocentric_to_alt_az(target, earth, 39.0, -98.0, when)
    assert abs(wrong["dec_deg"] - 90.0) > 5.0
    with pytest.raises(ValueError, match="unknown position frame"):
        heliocentric_to_alt_az(target, earth, 39.0, -98.0, when,
                               target_frame="galactic")


def test_peg_table_committed_and_honest():
    path = REPO / "data/pinned_tables/peg-visitor.json"
    assert path.exists(), "peg proof must bake from git alone"
    table = json.loads(path.read_text())
    meta = json.dumps(table.get("meta", table)).lower()
    assert "synthetic" in meta and "ecliptic" in meta


def test_cassini_orbits_saturn(tmp_path: Path):
    from sim_core.bake import bake_film

    summary = bake_film(REPO / "films/probes-saturn-cassini/spec.yaml",
                        tmp_path / "cassini")
    assert summary["cassini_parent"] == "Saturn"
    # Model orbit a=0.008 AU e=0.3: apoapsis 0.0104 AU from Saturn,
    # never the old 11.65 AU heliocentric separation.
    assert summary["cassini_parent_dist_max_au"] == pytest.approx(
        0.0104, abs=0.001)
    assert "cassini_perihelion_au" not in summary
    with np.load(tmp_path / "cassini/truth_frames.npz") as z:
        names = [str(n) for n in z["actor_sys_names"]]
        scene = z["actor_sys_scene_xyz"]
    sat = scene[:, names.index("Saturn"), :]
    cas = scene[:, names.index("Cassini"), :]
    scene_dist = np.linalg.norm(cas - sat, axis=-1)
    # Declared display orbit radius 2.3 units, constant by design.
    assert np.allclose(scene_dist, 2.3, atol=1e-6)


def test_eclipse_meta_carries_scene_anchors(tmp_path: Path):
    from sim_core.bake import bake_film

    bake_film(REPO / "films/sky-eclipse-track/spec.yaml",
              tmp_path / "sky")
    pkg = json.loads((tmp_path / "sky/scene_package.json").read_text())
    actors = pkg.get("actors") or pkg.get("actors_meta") or []
    eclipse = [a for a in actors if a.get("kind") == "eclipse"]
    assert eclipse, pkg.keys()
    moon = np.array(eclipse[0]["moon_scene_xyz"], dtype=float)
    earth = np.array(eclipse[0]["earth_scene_xyz"], dtype=float)
    display = np.array(eclipse[0]["moon_display_xyz"], dtype=float)
    # True scene separation is crushed by the log map; display Moon
    # sits at the declared distance along the true direction.
    assert np.linalg.norm(earth - moon) < 0.01
    assert np.linalg.norm(display - earth) == pytest.approx(2.2, abs=1e-6)
    true_dir = (moon - earth) / np.linalg.norm(moon - earth)
    disp_dir = (display - earth) / np.linalg.norm(display - earth)
    assert np.allclose(true_dir, disp_dir, atol=1e-6)
    assert np.linalg.norm(display) > 0.01  # not the origin


def test_magnetosphere_shell_faces_valid():
    from sim_core.magnetosphere import (magnetopause_shell,
                                        magnetopause_shell_faces)

    pts = magnetopause_shell(5.67, 0.89)
    faces = magnetopause_shell_faces()
    assert len(faces) == 24 * 48
    assert min(min(f) for f in faces) >= 0
    assert max(max(f) for f in faces) < len(pts)
    builder = (REPO / "blender_kit/v4_builders.py").read_text()
    assert "magnetopause_shell_faces()" in builder
    assert 'name + "_Earth"' in builder


def test_ssim_incomparable_preview_fails():
    from verify.verify_pixel_gate import _apply_pixel_depth

    errors, warnings, metrics = [], [], {}
    _apply_pixel_depth(Path("/nonexistent.mp4"), 0, [], metrics,
                       errors, warnings, "preview_sheet.png",
                       None, None, None)
    assert any("SSIM unavailable" in e for e in errors)
    gate = (REPO / "verify/verify_pixel_gate.py").read_text()
    assert 'glob("frame_*.png")' in gate
    assert "preview_sheet.png" not in gate.split("def main")[1]


def test_bridge_cards_written_by_build(tmp_path: Path):
    from tools.build_compilation import build

    episodes = [{"slug": f"ep{i}", "master": f"/tmp/ep{i}.mp4",
                 "duration_sec": 40.0} for i in range(3)]
    plan = build(episodes, tmp_path / "comp/master.mp4")
    assert len(plan["bridge_cards"]) == 2
    for card in plan["bridge_cards"]:
        assert Path(card).exists() and Path(card).stat().st_size > 0
    bridges = [s for s in plan["segments"] if s["kind"] == "bridge"]
    assert all(s.get("card_path") for s in bridges)


def test_dem_status_reported_by_bootstrap_main(tmp_path: Path, capsys):
    from tools.bootstrap_data import main

    (tmp_path / "checksums.sha256").write_text("")
    rc = main(["--verify-only", "--data-dir", str(tmp_path)])
    out = capsys.readouterr().out
    assert rc == 0  # UNPINNED is deferred, not a failure
    assert out.count("DEM UNPINNED") >= 6


def test_mission_segment_layer_consumes_bake_index():
    from hud_overlay.composite import _mission_segment_layer

    spec = SimpleNamespace(mission_segments=[
        SimpleNamespace(label="CRUISE", color_hex="#4CC9F0"),
        SimpleNamespace(label="GRAND FINALE", color_hex="#FFD27D"),
    ])
    arrays = {"mission_segment_index": np.array([0, 0, 1])}
    layer = _mission_segment_layer(spec, arrays, 2, 1080, 1920)
    assert layer is not None and layer.size == (1080, 1920)
    assert _mission_segment_layer(spec, {}, 0, 1080, 1920) is None


def test_bridge_execute_fails_loud(tmp_path: Path):
    from tools.build_compilation import build

    episodes = [{"slug": f"ep{i}", "master": f"/tmp/ep{i}.mp4",
                 "duration_sec": 40.0} for i in range(3)]
    # Execute now checks its inputs before any ffmpeg run (the old
    # RuntimeError about bridge card segments is obsolete: bridge
    # cards are written by build itself, pinned above). Missing
    # masters must fail loud by name, never concat around them.
    with pytest.raises(FileNotFoundError,
                       match="compilation execute inputs missing"):
        build(episodes, tmp_path / "comp/master.mp4", execute=True)


def test_ssim_absent_preview_warns_not_silent():
    from verify.verify_pixel_gate import _apply_pixel_depth

    errors, warnings, metrics = [], [], {}
    _apply_pixel_depth(Path("/nonexistent.mp4"), 0, [], metrics,
                       errors, warnings, None, None, None, None)
    assert any("SSIM not run" in w for w in warnings)


def test_sky_dome_untagged_body_fails_loud(tmp_path: Path):
    import yaml

    from sim_core.bake import bake_film

    spec_dict = {
        "schema_version": 2, "slug": "test-sky-untagged",
        "template": "composable", "mode": "silent_sim",
        "duration_sec": 2.0, "fps": 24, "resolution": [540, 960],
        "timeline": {"kind": "calendar_utc", "start_yr": 2025.0,
                     "start_utc": "2025-01-01T00:00:00",
                     "end_utc": "2025-03-01T00:00:00", "label": "2025"},
        "actors": [
            {"id": "sol", "kind": "ephemeris_bodies",
             "bodies": ["Sun", "Earth"], "kernel": "de421"},
            {"id": "kep", "kind": "kepler_bodies", "bodies": [
                {"name": "Wanderer", "semi_major_au": 2.5,
                 "eccentricity": 0.1, "period_yr": 4.0}]},
        ],
        "scale_map": {"scheme": "solar_system_log_v1",
                      "inner_scale": 4.0, "log_base": 1.0},
        "camera": {"rig": "continuous_orbit_pullback", "keyframes": [
            {"t_sec": 0.0, "dist": 12.0, "elev_deg": 45.0,
             "azim_deg": -90.0, "target": "earth"},
            {"t_sec": 2.0, "dist": 15.0, "elev_deg": 40.0,
             "azim_deg": -70.0, "target": "earth"}]},
        "hud": {"mode": "minimal_readout"},
        "sky_dome": {"target": "Wanderer", "lat_deg": 51.5,
                     "lon_deg": 0.0},
    }
    spec_path = tmp_path / "spec.yaml"
    spec_path.write_text(yaml.safe_dump(spec_dict), encoding="utf-8")
    with pytest.raises(ValueError, match="no tagged position frame"):
        bake_film(spec_path, tmp_path / "out")


def test_label_clamp_respects_lower_safe_zone():
    from hud_overlay.five_cards import _safe_clamp

    # Pill top above 920 but bottom inside the lower zone: right
    # edge must clamp to 890, matching Gate B2.
    x, y = _safe_clamp(900.0, 898.0, 200.0, 52.0, 1080, 1920)
    assert x + 200.0 <= 890.0
    # Pill fully in the upper zone keeps the wider edge.
    x2, _ = _safe_clamp(900.0, 400.0, 200.0, 52.0, 1080, 1920)
    assert x2 + 200.0 <= 1016.0
