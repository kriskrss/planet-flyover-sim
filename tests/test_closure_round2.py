"""Closure round 2: gate routing, look caps, HUD boxes, sonification."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]


def test_look_contract_caps_fail_loud() -> None:
    from sim_core.spec_schema import LookSpec

    with pytest.raises(Exception):
        LookSpec(bloom_core_threshold=0.3)
    with pytest.raises(Exception):
        LookSpec(bloom_halo_strength=0.7)
    with pytest.raises(Exception):
        LookSpec(ambient_emission=0.05)
    with pytest.raises(Exception):
        LookSpec(phase6_field_width_start_rs=10.0,
                 phase6_field_width_end_rs=20.0)
    for path in sorted((REPO / "films").glob("*/spec.yaml")):
        raw = yaml.safe_load(path.read_text()) or {}
        look = raw.get("look") or {}
        assert look.get("bloom_core_threshold", 0.7) >= 0.7, path
        assert look.get("dither_amplitude_lsb", 4.0) <= 4.0, path


def test_gate_routing_fail_closed() -> None:
    raw = yaml.safe_load(
        (REPO / "films/ton618-vs-1000-pulsars/spec.yaml").read_text())
    from sim_core.spec_schema import FilmSpec

    raw["schema_version"] = 1
    with pytest.raises(Exception, match="schema_version"):
        FilmSpec.model_validate(raw)
    makefile = (REPO / "Makefile").read_text()
    assert "JOBS ?= 4" in makefile
    assert "--truth $(OUT_DIR)/truth_frames.npz" in makefile
    assert "spec_has_black_hole" in makefile


def test_hud_boxes_safe_and_shared() -> None:
    from hud_overlay.hud_boxes import (
        mission_segment_box, resolve_frame_hud_boxes)
    from sim_core.spec_schema import load_spec

    box = mission_segment_box(200.0)
    assert box[0] >= 64 and box[1] >= 180
    spec = load_spec(
        REPO / "films/jupiter-moons-laplace-resonance/spec.yaml")
    boxes = resolve_frame_hud_boxes(spec)
    assert "lissajous" in boxes


def test_pixel_gate_adaptive_contrast_and_dark_banding() -> None:
    from verify.verify_pixel_gate import (
        _apply_pixel_depth, card_contrast_ratio)

    crop = np.full((200, 800), 20, dtype=np.uint8)
    crop[90:100, 100:300] = 240  # ~1.25% ink
    got = card_contrast_ratio(crop)
    assert got["contrast"] is not None and got["contrast"] > 4.5

    errors, warnings, metrics = [], [], {}
    import verify.verify_pixel_gate as pg

    orig = pg.pixel_depth_metrics
    pg.pixel_depth_metrics = lambda *a, **k: {
        "contrast": 10.0, "banding": None, "ssim": None,
        "card_contrast": [], "contrast_source": "card_boxes_wcag",
        "banding_frames": [{"dark_total_px": 1080 * 1920}]}
    try:
        _apply_pixel_depth(
            Path("x.mp4"), 10.0, [], metrics, errors, warnings,
            None, None, None, None, cards=[{}])
    finally:
        pg.pixel_depth_metrics = orig
    assert any("dark-sky" in e for e in errors)


def test_horizon_annulus_and_stage() -> None:
    from blender_kit.phase6_builders import annulus_mesh_data
    from sim_core.spec_schema import load_spec

    data = annulus_mesh_data(2.0, 5.0)
    radii = np.linalg.norm(data["verts"][:, :2], axis=1)
    assert radii.min() == pytest.approx(2.0)
    spec = load_spec(
        REPO / "films/planets-at-moon-distance-horizon/spec.yaml")
    horizon = spec.scale_map.phase6.horizon_landmark
    assert horizon.disc_distance_units < horizon.plate_distance_units
    assert not horizon.dwell_stops


def test_sonification_stem_from_baked_series(tmp_path) -> None:
    from audio_kit.score_gen import _sonification_stem_from_truth
    from sim_core.spec_schema import load_spec

    spec = load_spec(
        REPO / "films/three-body-bh-ns-wd-tidal-stream/spec.yaml")
    t = np.linspace(0, spec.duration_sec, 200)
    omega = np.linspace(10.0, 300.0, 200)
    truth = tmp_path / "truth_frames.npz"
    np.savez(truth, sonification_t_sec=t,
             sonification_omega_rad_s=omega)
    stem = _sonification_stem_from_truth(
        spec, "orbital_true_pitch", truth, tmp_path,
        tmp_path / "score.wav")
    assert stem.duration_sec == pytest.approx(spec.duration_sec)
    assert (tmp_path / "sonification_stem.wav").exists()
    meta = json.loads((tmp_path / "sonification_stem.json").read_text())
    assert meta["mode"] == "orbital_true_pitch"


def test_pulsar_stem_beta_dot_n(tmp_path) -> None:
    from audio_kit.score_gen import _sonification_stem_from_truth
    from sim_core.spec_schema import load_spec

    spec = load_spec(REPO / "films/ton618-vs-1000-pulsars/spec.yaml")
    frames, n = 24, 30
    rng = np.random.default_rng(0)
    pos = rng.normal(size=(frames, n, 3)) * 10
    truth = tmp_path / "truth_frames.npz"
    np.savez(
        truth,
        sonification_t_sec=np.linspace(0, spec.duration_sec, frames),
        sonification_pulsar_periods_s=np.exp(
            rng.uniform(np.log(0.0014), np.log(8.51), n)),
        sonification_pulsar_radii_rs=np.linalg.norm(
            pos, axis=2).astype(np.float32),
        sonification_pulsar_beta=(rng.normal(size=(frames, n, 3))
                                  * 0.1).astype(np.float32),
        sonification_pulsar_pos_scene=pos.astype(np.float32))
    (tmp_path / "frame_manifest.json").write_text(json.dumps(
        {"frames": [{"cam_pos": [0, 0, -30]}] * 48}))
    stem = _sonification_stem_from_truth(
        spec, "pulsar_doppler_gr", truth, tmp_path,
        tmp_path / "score.wav")
    assert np.max(np.abs(stem.samples)) > 0


def test_variant_retime_absolute_fields() -> None:
    from tools.build_variant import retime_spec

    spec = {"duration_sec": 60.0, "hud": {},
            "actors": [{"hold_until_sec": 10.0, "ramp_end_sec": 20.0,
                        "lissajous_fade_end_sec": 30.0}],
            "camera": {"shot": {"dwell_sec": 2.0}}}
    out = retime_spec(spec, 30.0)
    assert out["actors"][0]["hold_until_sec"] == 5.0
    assert out["actors"][0]["lissajous_fade_end_sec"] == 15.0
    assert out["camera"]["shot"]["dwell_sec"] == 1.5


def test_render_stamp_assert_and_compilation_grain(tmp_path) -> None:
    from blender_kit.render_stamp import (
        assert_frames_fresh, compute_render_stamp, ensure_frames_fresh)
    from tools.build_compilation import ffmpeg_command, plan_compilation

    stamp = compute_render_stamp()
    ensure_frames_fresh(tmp_path, stamp)
    assert_frames_fresh(tmp_path, stamp)
    with pytest.raises(ValueError):
        assert_frames_fresh(tmp_path, {"digest": "stale"})
    episodes = [{"slug": f"ep{i}", "master": f"m{i}.mp4",
                 "duration_sec": 40.0} for i in range(3)]
    plan = plan_compilation(episodes)
    for seg in plan["segments"]:
        if seg["kind"] == "bridge":
            seg["card_path"] = "bridge.png"
    cmd = " ".join(ffmpeg_command(plan, "out.mp4", "score.wav"))
    assert "noise=alls=5" in cmd
