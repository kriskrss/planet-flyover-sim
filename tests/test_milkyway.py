"""Phase 3 tests for sim_core/milkyway.py, format_distance, and pilot film Gate A."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from hud_overlay.draw_hud import format_distance
from sim_core.milkyway import (
    CameraAnchorInterpolator,
    LocalGalacticFrame,
    build_frame_manifest,
    format_rate_label,
    load_frame_manifest,
    load_hyg_slice,
    write_frame_manifest,
)
from verify.verify_spec import lint_text, verify_spec


def test_local_galactic_frame_initial_state_and_orbit() -> None:
    frame = LocalGalacticFrame(r0_pc=8200.0, v_circ_kms=230.0, z0_pc=20.8, z_amp_pc=68.0, z_period_myr=64.0)
    pos0_pc, vel0_kms = frame.sun_initial_state_pc()
    assert np.allclose(pos0_pc, [8200.0, 0.0, 20.8], atol=1e-9)
    assert np.isclose(vel0_kms[0], 0.0, atol=1e-9)
    assert np.isclose(vel0_kms[1], 230.0, atol=1e-9)
    assert vel0_kms[2] > 0.0

    period = frame.orbital_period_myr()
    assert 210.0 < period < 235.0

    states = frame.sun_state_at_myr(np.array([0.0, period * 0.25, 16.0]))
    assert states["pos_pc"].shape == (3, 3)
    assert np.allclose(states["pos_pc"][0], pos0_pc, atol=1e-9)
    # Quarter galactic orbit rotates +x toward +y.
    assert abs(states["pos_pc"][1, 0]) < 1e-6
    assert np.isclose(states["pos_pc"][1, 1], 8200.0, atol=1e-6)
    # Vertical oscillation stays bounded by z_amp_pc.
    assert np.all(np.abs(states["pos_pc"][:, 2]) <= 68.0 + 1e-9)


def test_hyg_slice_within_2000_ly_and_absmag_filtered() -> None:
    sl = load_hyg_slice(max_dist_ly=2000.0, max_absmag=2.0, max_stars=500)
    assert len(sl["hyg_id"]) == 500
    assert np.all(sl["dist_ly"] > 0.0)
    assert np.all(sl["dist_ly"] <= 2000.0)
    assert np.all(sl["absmag"] <= 2.0)
    assert np.all(np.isfinite(sl["pos_pc"]))
    assert np.all(np.diff(sl["absmag"]) >= 0.0)


def test_camera_anchor_interpolator_and_manifest_roundtrip(tmp_path: Path) -> None:
    keyframes = [
        {"t_sec": 0.0, "dist": 14.0, "elev_deg": 18.0, "azim_deg": -162.0, "target": "sun"},
        {"t_sec": 2.0, "dist": 40.0, "elev_deg": 50.0, "azim_deg": -80.0, "target": "galactic_center"},
    ]
    interp = CameraAnchorInterpolator(keyframes)
    t_sec = np.linspace(0.0, 2.0, 5)
    sun_xyz = np.column_stack([np.full(5, -22.9), np.linspace(0.0, 2.0, 5), np.zeros(5)])
    anchors = {"sun": sun_xyz, "galactic_center": np.zeros((5, 3))}
    poses = interp.evaluate_sequence(t_sec, anchors)
    assert len(poses) == 5
    assert np.allclose(poses[0]["cam_target"], sun_xyz[0])
    assert np.allclose(poses[-1]["cam_target"], [0.0, 0.0, 0.0])

    manifest = build_frame_manifest(
        slug="same-stars-every-night",
        template="solar_orbit",
        mode="silent_sim",
        width=1080,
        height=1920,
        fps=30,
        duration_sec=2.0,
        hook_lines=["This is why you see", "the same stars every night."],
        hook_color="#A8E6CF",
        hud_cfg={"star_label_mode": "right_column_docked"},
        scale_map_cfg={"scheme": "galactic_neighborhood_v1"},
        sun_galactic_cfg={"r0_kpc": 8.2, "v_circ_kms": 230.0},
        tracked_stars=["Sirius"],
        t_sec=t_sec,
        t_yr=np.array([0.0, 12.5, 5000.0, 100000.0, 500000.0]),
        rate_yr_per_sec=np.array([25.0, 25.0, 10000.0, 200000.0, 1000000.0]),
        schedule_labels=["HUMAN LIFETIME PACE"] * 5,
        sun_scene_xyz=sun_xyz,
        camera_poses=poses,
        galaxy_rotation_sign=-1.0,
        omega_gal_rad_per_myr=0.0287,
    )
    out_file = write_frame_manifest(manifest, tmp_path / "frame_manifest.json")
    loaded = load_frame_manifest(out_file)
    assert loaded["num_frames"] == 5
    assert loaded["frames"][0]["clock_text"] == "NOW (+0 YR)"
    assert "HUMAN LIFETIME PACE" in loaded["frames"][0]["rate_label"]


def test_format_distance_and_rate_label_wording() -> None:
    assert format_distance(8.601) == "8.6 ly"
    assert format_distance(25.044) == "25.0 ly"
    assert format_distance(1411.93) == "1,412 ly"
    assert format_distance(2754.47) == "2,754 ly"

    lbl_slow = format_rate_label(25.0)
    lbl_fast = format_rate_label(45000.0)
    assert lbl_slow == "HUMAN LIFETIME PACE  1 SEC = 25 YR"
    assert lbl_fast == "STAR CLOCK  1 SEC = 45,000 YR"
    assert lint_text(lbl_slow, "rate_slow") == []
    assert lint_text(lbl_fast, "rate_fast") == []


def test_pilot_film_gate_a_passes() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    spec_path = repo_root / "films" / "same-stars-every-night" / "spec.yaml"
    script_path = repo_root / "films" / "same-stars-every-night" / "SCRIPT.md"
    res = verify_spec(spec_path, script_path=script_path)
    assert res.passed, res.errors
    assert len(res.resolved_stars) == 18
