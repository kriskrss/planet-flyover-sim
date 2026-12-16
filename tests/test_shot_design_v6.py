"""Rig v6 Phase 1 camera tests: named shots, zoom curves, Gate B0 shot checks."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import yaml
from pydantic import ValidationError

from sim_core.shot_design import (
    ANGULAR_CAP_DEG_S,
    CARD_DEX_CAP,
    CRUISE_DEX_CAP,
    SHOT_NAMES,
    SHOT_PRESETS,
    ZOOM_CURVES,
    card_aware_screen_uv,
    check_shot_keyframes,
    compile_shot,
    fill_frac_at,
    fov_x_deg_from_lens,
    log_exp_cruise_g,
    periapsis_hyperbolic_dist,
    solve_distance,
    stepped_rung_distances,
)
from sim_core.spec_schema import CameraSpec, FilmSpec, ShotSpec, load_spec
from verify.verify_visibility import check_shot_spec, verify_visibility

REPO_ROOT = Path(__file__).resolve().parent.parent


def _default_shot(name: str) -> dict:
    shot = {"preset": name, "hero": "origin", "hero_radius_units": 2.6}
    if name == "scale_engulf_pullback":
        shot["rung_radii"] = [0.5, 2.0, 8.0, 32.0]
    return shot


def test_registry_matches_schema_literals() -> None:
    assert set(SHOT_NAMES) == {
        "periapsis_skim_to_system_reveal",
        "scale_engulf_pullback",
        "home_anchor_horizon_widening",
        "oblique_cutaway_orbit",
        "impact_corotating_lock",
        "observer_sky_to_space_handoff",
    }
    assert set(ZOOM_CURVES) == {"log_exp_cruise", "periapsis_hyperbolic", "stepped_rung_log"}
    for name in SHOT_NAMES:
        assert ShotSpec(preset=name, hero="origin").preset == name
    for curve in ZOOM_CURVES:
        assert ShotSpec(preset=SHOT_NAMES[0], hero="origin", zoom_curve=curve).zoom_curve == curve


@pytest.mark.parametrize("name", SHOT_NAMES)
def test_each_preset_compiles_inside_contract(name: str) -> None:
    preset = SHOT_PRESETS[name]
    compiled = compile_shot(_default_shot(name), duration_sec=45.0)
    kfs = compiled.keyframes
    assert 5 <= len(kfs) <= 9
    assert kfs[0]["t_sec"] == 0.0 and kfs[-1]["t_sec"] == 45.0
    assert compiled.zoom_curve == preset.zoom_curve
    assert preset.lens_band[0] <= compiled.lens_mm <= preset.lens_band[1]
    assert compiled.metrics["zoom_ratio"] >= preset.zoom_floor
    assert preset.fill_band[0] <= compiled.metrics["fill_frac_frame0"] <= preset.fill_band[1]
    assert 0.38 <= compiled.metrics["fill_frac_frame0"] <= 0.72
    for kf in kfs:
        assert preset.elev_band[0] <= kf["elev_deg"] <= preset.elev_band[1]
        assert kf["screen_uv"] != (0.5, 0.5)
    assert compiled.metrics["max_dex_per_sec"] <= CRUISE_DEX_CAP
    assert compiled.metrics["max_angular_deg_per_sec"] <= ANGULAR_CAP_DEG_S
    errors = check_shot_keyframes(
        name, kfs, duration_sec=45.0, hero_radius_units=2.6 if name != "scale_engulf_pullback" else 0.5,
        fov_x_deg=compiled.fov_x_deg, lens_mm=compiled.lens_mm,
    )
    assert errors == []


def test_solve_distance_inverts_fill_frac() -> None:
    fov = fov_x_deg_from_lens(35.0)
    dist = solve_distance(2.82, 0.58, fov)
    assert fill_frac_at(2.82, dist, fov) == pytest.approx(0.58)
    # Wider lens at the same fill sits closer.
    assert solve_distance(2.82, 0.58, fov_x_deg_from_lens(24.0)) < dist
    with pytest.raises(ValueError):
        solve_distance(0.0, 0.58, fov)


def test_zoom_curves() -> None:
    # log_exp_cruise holds through hook dwell and the Card 5 window.
    assert log_exp_cruise_g(0.0, 0.044) == 0.0
    assert log_exp_cruise_g(0.044, 0.044) == 0.0
    assert log_exp_cruise_g(0.82, 0.044) == 1.0
    assert log_exp_cruise_g(1.0, 0.044) == 1.0
    mid = log_exp_cruise_g(0.432, 0.044)
    assert mid == pytest.approx(0.5, abs=0.01)

    # periapsis_hyperbolic pins both ends and dips at closest approach.
    d0 = periapsis_hyperbolic_dist(0.0, 10.0, 4.8, 45.0)
    d_tp = periapsis_hyperbolic_dist(0.08 * 45.0, 10.0, 4.8, 45.0)
    d_end = periapsis_hyperbolic_dist(45.0, 10.0, 4.8, 45.0)
    assert d0 == pytest.approx(10.0)
    assert d_end == pytest.approx(48.0)
    assert d_tp < d0
    with pytest.raises(ValueError, match="too late"):
        periapsis_hyperbolic_dist(0.0, 10.0, 4.8, 45.0, periapsis_u=0.3)

    # stepped_rung_log distance is proportional to rung radius.
    dists = stepped_rung_distances([1.0, 4.0, 16.0], 0.58, fov_x_deg_from_lens(70.0))
    assert dists[1] / dists[0] == pytest.approx(4.0)
    assert dists[2] / dists[0] == pytest.approx(16.0)
    compiled = compile_shot(_default_shot("scale_engulf_pullback"), duration_sec=45.0)
    # Dwell segments hold distance flat on each rung.
    flat = [
        b["dist"] == a["dist"]
        for a, b in zip(compiled.keyframes, compiled.keyframes[1:])
    ]
    assert flat.count(True) == 4


def test_card_aware_screen_uv() -> None:
    # Hook frame: thirds point, disc clear of Card 1 and the icon stack.
    u, v = card_aware_screen_uv(0.58, "hook")
    assert u == pytest.approx(0.38)
    assert v - 0.58 * 1080 / (2 * 1920) >= 460 / 1920
    assert u + 0.29 <= 890 / 1080
    # Right-handed thirds would put the disc under the icon stack, so
    # card clearance clamps it left.
    u_r, _ = card_aware_screen_uv(0.58, "hook", handedness="right")
    assert u_r + 0.29 == pytest.approx(890 / 1080, abs=1e-3)
    # Open phase keeps the centre in the window between the cards.
    _, v_open = card_aware_screen_uv(0.30, "open")
    assert 360 / 1920 <= v_open <= 1160 / 1920
    # Symmetric shots sit at the optical centre, clear of the icons.
    u_s, _ = card_aware_screen_uv(0.58, "open", symmetric=True)
    assert u_s == pytest.approx(0.47)


@pytest.mark.parametrize(
    "shot,match",
    [
        ({"preset": "home_anchor_horizon_widening", "hero": "origin",
          "hero_radius_units": 2.6, "zoom_ratio": 2.0}, "under floor"),
        ({"preset": "home_anchor_horizon_widening", "hero": "origin",
          "hero_radius_units": 2.6, "fill_frac": 0.30}, "fill"),
        ({"preset": "home_anchor_horizon_widening", "hero": "origin",
          "hero_radius_units": 2.6, "elev_start_deg": 65.0}, "top-down"),
        ({"preset": "home_anchor_horizon_widening", "hero": "origin",
          "hero_radius_units": 2.6, "dwell_sec": 4.0}, "dwell"),
        ({"preset": "home_anchor_horizon_widening", "hero": "origin"}, "hero_radius_units"),
        ({"preset": "oblique_cutaway_orbit", "hero": "origin",
          "hero_radius_units": 2.6, "azim_start_deg": 5.0}, "bisector"),
        ({"preset": "oblique_cutaway_orbit", "hero": "origin",
          "hero_radius_units": 2.6, "orbit_deg": 40.0}, "orbit"),
        ({"preset": "nope", "hero": "origin", "hero_radius_units": 2.6}, "unknown"),
    ],
)
def test_compile_rejects_contract_breaks(shot: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        compile_shot(shot, duration_sec=45.0)


def test_compile_rejects_lens_outside_band_and_allows_top_down_reason() -> None:
    shot = _default_shot("home_anchor_horizon_widening")
    with pytest.raises(ValueError, match="lens"):
        compile_shot(shot, duration_sec=45.0, lens_mm=100.0)
    shot["elev_start_deg"] = 65.0
    shot["top_down_reason"] = "orbit shape is the claim"
    compiled = compile_shot(shot, duration_sec=45.0)
    assert compiled.keyframes[0]["elev_deg"] == 65.0


def test_raw_keyframes_stay_valid_and_shot_wins() -> None:
    raw = CameraSpec(
        rig="continuous_orbit",
        keyframes=[
            {"t_sec": 0.0, "dist": 15.0, "elev_deg": 20.0, "azim_deg": -40.0, "target": "Saturn"},
            {"t_sec": 45.0, "dist": 15.0, "elev_deg": 24.0, "azim_deg": 40.0, "target": "Saturn"},
        ],
    )
    assert raw.shot is None and len(raw.keyframes) == 2
    with pytest.raises(ValidationError, match="keyframes or a shot"):
        CameraSpec(rig="continuous_orbit")
    both = CameraSpec(
        rig="continuous_orbit",
        keyframes=[
            {"t_sec": 0.0, "dist": 15.0, "elev_deg": 20.0, "azim_deg": -40.0, "target": "Saturn"},
            {"t_sec": 45.0, "dist": 15.0, "elev_deg": 24.0, "azim_deg": 40.0, "target": "Saturn"},
        ],
        shot={"preset": "periapsis_skim_to_system_reveal", "hero": "Saturn",
              "hero_radius_units": 2.82, "zoom_ratio": 4.8, "duration_sec": 45.0},
    )
    assert len(both.keyframes) == 7
    assert both.keyframes[-1].dist / both.keyframes[0].dist == pytest.approx(4.8)
    assert both.lens_mm == 35.0 and both.dist_interp == "log"
    assert both.max_ang_vel_deg_s == ANGULAR_CAP_DEG_S


def test_proof_specs_compile_and_pass_gate_b0_shot_checks() -> None:
    cassini = load_spec(REPO_ROOT / "films/probes-saturn-cassini/spec.yaml")
    errors, metrics = check_shot_spec(cassini)
    assert errors == []
    assert metrics["shot_zoom_ratio_end_start"] == pytest.approx(4.8)
    assert metrics["shot_fill_frac_frame0"] == pytest.approx(0.58)
    assert metrics["shot_elev_start_deg"] == 15.0
    assert metrics["shot_sampled_max_dex_per_sec"] <= CRUISE_DEX_CAP
    assert metrics["shot_sampled_max_angular_deg_per_sec"] <= ANGULAR_CAP_DEG_S

    voyager = load_spec(REPO_ROOT / "films/voyager-light-day-v3/spec.yaml")
    errors, metrics = check_shot_spec(voyager)
    assert errors == []
    assert metrics["shot_zoom_ratio_end_start"] == pytest.approx(4.2)
    assert metrics["shot_elev_start_deg"] == 26.0
    assert metrics["shot_sampled_dwell_dex_per_sec"] <= CARD_DEX_CAP


def test_hero_radius_resolves_from_actor_body() -> None:
    raw = yaml.safe_load(
        (REPO_ROOT / "films/probes-saturn-cassini/spec.yaml").read_text(encoding="utf-8")
    )
    del raw["camera"]["shot"]["hero_radius_units"]
    spec = FilmSpec.model_validate(raw)
    assert spec.camera.shot.hero_radius_units == pytest.approx(1.2)


def test_gate_b0_catches_tampered_keyframes() -> None:
    spec = load_spec(REPO_ROOT / "films/voyager-light-day-v3/spec.yaml")
    spec.camera.keyframes[-1].dist = spec.camera.keyframes[0].dist * 1.2
    errors, _ = check_shot_spec(spec)
    assert any("under floor" in e for e in errors)
    spec = load_spec(REPO_ROOT / "films/voyager-light-day-v3/spec.yaml")
    spec.camera.keyframes[0].screen_uv = (0.5, 0.15)
    errors, _ = check_shot_spec(spec)
    assert any("Card 1" in e for e in errors)


def test_gate_b0_shot_spec_features_hero_and_secondary_only(tmp_path: Path) -> None:
    """Reveal framing: Neptune and Voyager start off frame by design.

    Gate B0 must check Earth (secondary) and the shot contract, not fail
    the film for bodies the pullback has not revealed yet.
    """
    from blender_kit.camera_rigs import ContinuousOrbitRig

    spec = load_spec(REPO_ROOT / "films/voyager-light-day-v3/spec.yaml")
    rig = ContinuousOrbitRig.from_spec_camera(spec.camera, width=1080, height=1920)
    frames = []
    for t in (0.0, 22.5, 45.0):
        cam_pos, aim, *_ = rig.evaluate_full(t, {"origin": np.zeros(3)})
        dist, _, _ = rig.evaluate_spherical(t)
        frames.append({
            "t_sec": t,
            "cam_pos": cam_pos.tolist(),
            "cam_target": aim.tolist(),
            "cam_dist": dist,
        })
    (tmp_path / "frame_manifest.json").write_text(
        json.dumps({"width": 1080, "height": 1920, "fps": 30, "frames": frames}),
        encoding="utf-8",
    )
    (tmp_path / "truth_summary.json").write_text("{}", encoding="utf-8")
    xyz = np.zeros((3, 3, 3))
    xyz[:, 0] = [1.5, 0.5, 0.0]    # Earth, secondary
    xyz[:, 1] = [10.3, 0.0, 0.0]   # Neptune, off frame at frame 0
    xyz[:, 2] = [-15.5, 0.0, 0.0]  # Voyager 1, off frame at frame 0
    np.savez(
        tmp_path / "truth_frames.npz",
        actor_main_scene_xyz=xyz,
        actor_main_names=np.array(["Earth", "Neptune", "Voyager 1"]),
    )
    res = verify_visibility(tmp_path, spec)
    assert res.passed, res.errors
    assert res.metrics["shot_preset"] == "home_anchor_horizon_widening"
    assert res.metrics["frames_checked"] == 3


def test_variant_retime_recompiles_shot() -> None:
    from tools.build_variant import retime_spec

    spec = load_spec(REPO_ROOT / "films/voyager-light-day-v3/spec.yaml")
    retimed = FilmSpec.model_validate(retime_spec(spec.model_dump(), 30.0))
    assert retimed.camera.keyframes[-1].t_sec == pytest.approx(30.0)
    errors, metrics = check_shot_spec(retimed)
    assert errors == []
    assert metrics["shot_zoom_ratio_end_start"] == pytest.approx(4.2)
    assert math.isclose(retimed.camera.lens_mm, 28.0)
