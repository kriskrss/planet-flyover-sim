"""Render polish (Dec 17): animated FOV, roll, group span, glow,
spiral depth, transparency sort, final grade.

Spark BLOCKED probes (Dec 17): apparent zoom everywhere, group
half width/height separate, grade occupancy guard, sampled
FOV/roll metrics, group schema, saturation 0, grade wiring on
every composite path, volumetric glow declaration.
"""

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image
from pydantic import ValidationError

from blender_kit.camera_rigs import ContinuousOrbitRig
from blender_kit.render_polish import (
    apply_final_grade,
    apply_volumetric_glow,
    composite_transparent_layers,
    dense_spiral_particles,
    sort_transparent_back_to_front,
    spiral_particle_depth,
    volumetric_glow_alpha,
    volumetric_glow_sprite,
)
from sim_core.shot_design import (
    check_shot_keyframes,
    compile_shot,
    group_span_framing,
)
from sim_core.spec_schema import CameraSpec, LookSpec, ShotSpec, load_spec
from verify.verify_claims import check_phase2_look_guards
from verify.verify_visibility import check_shot_spec

REPO_ROOT = Path(__file__).resolve().parent.parent


def _shot(**kw):
    base = {
        "preset": "scale_engulf_pullback",
        "hero": "origin",
        "hero_radius_units": 1.0,
        "rung_radii": [0.5, 1.0, 2.0, 4.0],
        "orbit_deg": 70.0,
    }
    base.update(kw)
    return base


def _group_shot(subjects, **kw):
    base = {
        "preset": "oblique_cutaway_orbit",
        "hero": "origin",
        "fill_frac": 0.62,
        "zoom_ratio": 1.65,
        "orbit_deg": 75.0,
        "group_subjects": subjects,
    }
    base.update(kw)
    return base


def test_animated_fov_compiles_and_holds_dwell():
    c = compile_shot(_shot(fov_start_deg=28.0, fov_end_deg=44.0), 45.0)
    fovs = [k["fov_x_deg"] for k in c.keyframes]
    assert fovs[0] == pytest.approx(28.0)
    assert fovs == sorted(fovs)
    assert fovs[-1] == pytest.approx(44.0)
    assert c.metrics["fov_end_deg"] == 44.0


def test_animated_fov_needs_both_ends():
    with pytest.raises(ValueError, match="authored together"):
        compile_shot(_shot(fov_start_deg=28.0), 45.0)


def test_authored_roll_compiles():
    c = compile_shot(_shot(roll_start_deg=-8.0, roll_end_deg=6.0), 45.0)
    rolls = [k["roll_deg"] for k in c.keyframes]
    assert rolls[0] == pytest.approx(-8.0)
    assert rolls[-1] == pytest.approx(6.0)
    assert rolls == sorted(rolls)


def test_unauthored_shot_keyframes_unchanged_shape():
    c = compile_shot(_shot(), 45.0)
    assert all("fov_x_deg" not in k and "roll_deg" not in k
               for k in c.keyframes)


def test_group_span_vertical_stack_height_binds():
    # Four stacked systems, portrait frame: height binds.
    subjects = [(0.0, -6.0, 1.6), (0.0, -2.0, 1.8),
                (0.0, 2.0, 2.0), (0.0, 6.0, 2.2)]
    g = group_span_framing(subjects, 0.62, 37.3)
    assert g["binding_axis"] == "y"
    assert g["fill_y"] == pytest.approx(0.62, abs=1e-6)
    assert g["fill_x"] < 0.62
    assert g["centroid"][1] == pytest.approx(0.3)


def test_group_span_shot_solves_distance():
    subjects = [[0.0, -6.0, 1.6], [0.0, -2.0, 1.8],
                [0.0, 2.0, 2.0], [0.0, 6.0, 2.2]]
    # Tall stack: open-window overflow needs the explicit waiver.
    with pytest.raises(ValueError, match="group_framing_waiver_reason"):
        compile_shot(_group_shot(subjects), 45.0)
    c = compile_shot(
        _group_shot(subjects,
                    group_framing_waiver_reason="tall stack test"),
        45.0)
    assert c.metrics["group_span"]["subjects"] == 4
    assert c.metrics["group_span"]["binding_axis"] == "y"
    assert c.metrics["group_span"]["half_width_units"] == pytest.approx(2.2)
    assert c.metrics["group_span"]["half_height_units"] == pytest.approx(7.9)
    assert c.metrics["group_span"]["fill_y"] == pytest.approx(0.62)
    assert c.metrics["group_span"]["fill_x"] < 0.62
    assert c.metrics["group_span"]["framing_waiver_count"] == 1
    # Frame 0 span top clears Card 1 with the real half height.
    kf0 = c.keyframes[0]
    assert kf0["screen_uv"][1] > 0.55


def test_rig_evaluates_fov_and_roll():
    rig = ContinuousOrbitRig([
        {"t_sec": 0.0, "dist": 10.0, "elev_deg": 20.0, "azim_deg": 0.0,
         "target": "origin", "fov_x_deg": 28.0, "roll_deg": -10.0},
        {"t_sec": 10.0, "dist": 20.0, "elev_deg": 20.0, "azim_deg": 30.0,
         "target": "origin", "fov_x_deg": 44.0, "roll_deg": 10.0},
    ], dist_interp="log")
    assert rig.has_animated_fov and rig.has_authored_roll
    assert rig.evaluate_fov_x_deg(0.0) == pytest.approx(28.0)
    assert rig.evaluate_fov_x_deg(10.0) == pytest.approx(44.0)
    mid = rig.evaluate_fov_x_deg(5.0)
    assert 28.0 < mid < 44.0
    assert rig.evaluate_roll_deg(5.0) == pytest.approx(0.0, abs=1.0)
    # Roll rotates the up vector: rolled y_up differs from unrolled.
    _p, _t, _x, y_up, _z = rig.evaluate_full(0.0, {"origin": np.zeros(3)})
    rig2 = ContinuousOrbitRig([
        {"t_sec": 0.0, "dist": 10.0, "elev_deg": 20.0, "azim_deg": 0.0,
         "target": "origin"},
        {"t_sec": 10.0, "dist": 20.0, "elev_deg": 20.0, "azim_deg": 30.0,
         "target": "origin"},
    ], dist_interp="log")
    _p2, _t2, _x2, y_up2, _z2 = rig2.evaluate_full(0.0, {"origin": np.zeros(3)})
    assert not np.allclose(y_up, y_up2)
    assert float(np.dot(y_up, y_up2)) == pytest.approx(
        math.cos(math.radians(10.0)), abs=1e-6)


def test_glow_alpha_no_hard_edge():
    a = volumetric_glow_alpha(np.array([0.0, 0.5, 0.9, 0.99, 1.0]))
    assert a[0] > a[1] > a[2] > a[3] > 0.0
    assert a[4] == 0.0
    sprite = volumetric_glow_sprite(64, (0.4, 0.6, 1.0), strength=0.6)
    assert sprite.shape == (64, 64, 4)
    assert sprite[0, 0, 3] == 0.0  # corner outside rim
    frame = np.zeros((100, 100, 3), dtype=np.float32)
    out = apply_volumetric_glow(frame, (0.5, 0.5), 0.4, (0.2, 0.4, 0.8))
    assert out[50, 50, 2] > out[50, 80, 2] > 0.0
    assert apply_volumetric_glow(frame, (0.5, 0.5), 0.4, (1, 1, 1),
                                 strength=0.0) is frame


def test_spiral_depth_and_density():
    pts = dense_spiral_particles(24000, radius_units=10.0, seed=17)
    assert pts["positions"].shape == (24000, 3)
    again = dense_spiral_particles(24000, radius_units=10.0, seed=17)
    assert np.array_equal(pts["positions"], again["positions"])
    d = spiral_particle_depth(
        np.array([[0.0, 0.0, 0.0], [90.0, 0.0, 0.0]]),
        camera_pos=(10.0, 0.0, 0.0), near_dist=10.0, far_dist=100.0)
    assert d["size_scale"][0] > d["size_scale"][1]
    assert d["alpha_scale"][0] > d["alpha_scale"][1]


def test_transparency_sort_back_to_front():
    layers = [
        {"name": "near", "centroid": (0.0, 0.0, 2.0)},
        {"name": "far", "centroid": (0.0, 0.0, 20.0)},
        {"name": "mid", "centroid": (0.0, 0.0, 8.0)},
    ]
    ordered = sort_transparent_back_to_front(layers, (0.0, 0.0, 0.0))
    assert [x["name"] for x in ordered] == ["far", "mid", "near"]
    # Order changes the blend: near red over far blue reads redder
    # than the reverse.
    red = np.zeros((2, 2, 4), dtype=np.float32); red[..., 0] = 1; red[..., 3] = 0.5
    blue = np.zeros((2, 2, 4), dtype=np.float32); blue[..., 2] = 1; blue[..., 3] = 0.5
    out = composite_transparent_layers(
        np.zeros((2, 2, 3), dtype=np.float32),
        [{"rgba": red, "centroid": (0, 0, 2)},
         {"rgba": blue, "centroid": (0, 0, 20)}],
        (0, 0, 0))
    assert out[0, 0, 0] > out[0, 0, 2]


def test_final_grade_identity_and_lift():
    frame = np.linspace(0, 1, 12, dtype=np.float32).reshape(2, 2, 3)
    assert np.allclose(apply_final_grade(frame), frame)
    lifted = apply_final_grade(frame, shadow_lift=0.03, saturation=1.1)
    assert lifted.min() >= 0.02 - 1e-6
    assert lifted.max() <= 1.0


# --- Spark BLOCKED probes -------------------------------------------

def _raw_spec(keyframes):
    return SimpleNamespace(
        schema_version=3,
        camera=CameraSpec(rig="continuous_orbit", keyframes=keyframes),
        duration_sec=45.0, resolution=(1080, 1920))


def _rkf(t, dist, fov=None, roll=0.0, azim=0.0):
    kf = {"t_sec": t, "dist": dist, "elev_deg": 20.0,
          "azim_deg": azim, "target": "origin", "roll_deg": roll}
    if fov is not None:
        kf["fov_x_deg"] = fov
    return kf


def test_raw_gate_apparent_zoom_and_roll_rate():
    # FOV-only zoom counts: constant distance, FOV 20 -> 50 deg
    # is apparent zoom tan(25)/tan(10) = 2.64x, over the floor.
    errors, metrics = check_shot_spec(_raw_spec([
        _rkf(0.0, 10.0, fov=20.0, azim=-40.0),
        _rkf(45.0, 10.0, fov=50.0, azim=40.0)]))
    assert errors == []
    assert metrics["raw_zoom_ratio"] == pytest.approx(2.64, abs=0.01)
    assert metrics["raw_dist_zoom_ratio"] == pytest.approx(1.0)
    assert metrics["raw_fov_min_deg"] == 20.0
    assert metrics["raw_fov_max_deg"] == 50.0
    # Distance zoom cancelled by FOV narrowing is not a zoom.
    errors, metrics = check_shot_spec(_raw_spec([
        _rkf(0.0, 10.0, fov=50.0, azim=-40.0),
        _rkf(45.0, 30.0, fov=20.0, azim=40.0)]))
    assert any("under floor" in e and "apparent" in e for e in errors)
    assert metrics["raw_zoom_ratio"] < 2.0
    assert metrics["raw_dist_zoom_ratio"] == pytest.approx(3.0)
    # Fast FOV move breaks the dex cap at constant distance.
    errors, _ = check_shot_spec(_raw_spec([
        _rkf(0.0, 10.0, fov=20.0), _rkf(0.5, 10.0, fov=60.0),
        _rkf(45.0, 30.0, fov=60.0, azim=40.0)]))
    assert any("zoom rate" in e and "apparent" in e for e in errors)
    # Roll rate is angular rate.
    errors, metrics = check_shot_spec(_raw_spec([
        _rkf(0.0, 10.0, roll=-20.0), _rkf(1.0, 10.0, roll=20.0),
        _rkf(45.0, 30.0, roll=20.0, azim=40.0)]))
    assert any("roll rate 40.0 deg/s" in e for e in errors)
    assert metrics["raw_max_roll_rate_deg_per_sec"] == pytest.approx(40.0)
    assert metrics["raw_max_angular_deg_per_sec"] >= 40.0


def test_named_shot_apparent_floor_direction_dwell():
    # Pullback 4.2x cancelled by FOV narrowing 44 -> 20 deg:
    # apparent end/start is 1.83x, under the 4.0x floor.
    with pytest.raises(ValueError, match="apparent zoom"):
        compile_shot({
            "preset": "home_anchor_horizon_widening", "hero": "origin",
            "hero_radius_units": 1.2, "zoom_ratio": 4.2,
            "foreground_element": "shell edge", "fill_frac": 0.60,
            "orbit_deg": 70.0, "fov_start_deg": 44.0,
            "fov_end_deg": 20.0}, 45.0)
    c = compile_shot({
        "preset": "home_anchor_horizon_widening", "hero": "origin",
        "hero_radius_units": 1.2, "zoom_ratio": 4.2,
        "foreground_element": "shell edge", "fill_frac": 0.60,
        "orbit_deg": 70.0, "fov_start_deg": 30.0,
        "fov_end_deg": 44.0}, 45.0)
    assert c.metrics["zoom_ratio"] > c.metrics["dist_zoom_ratio"]
    # Dwell: FOV moves during the hook dwell at constant
    # distance; apparent dex breaks the card-read cap.
    kfs = [dict(k) for k in c.keyframes]
    kfs[1]["fov_x_deg"] = 44.0
    errors = check_shot_keyframes(
        "home_anchor_horizon_widening", kfs, duration_sec=45.0,
        hero_radius_units=1.2, fov_x_deg=30.0,
        foreground_element="shell edge")
    assert any("card read cap" in e for e in errors)
    # Direction: apparent scale reverses off a card boundary.
    kfs = [dict(k) for k in c.keyframes]
    kfs[1]["fov_x_deg"] = 18.0
    errors = check_shot_keyframes(
        "home_anchor_horizon_widening", kfs, duration_sec=45.0,
        hero_radius_units=1.2, fov_x_deg=30.0,
        foreground_element="shell edge")
    assert any("zoom direction changes" in e for e in errors)


def test_loop_closure_fov_and_roll():
    base = {"preset": "impact_corotating_lock", "hero": "origin",
            "hero_radius_units": 1.0, "zoom_ratio": 2.2,
            "orbit_deg": 70.0}
    with pytest.raises(ValueError, match="loop closure"):
        compile_shot({**base, "fov_start_deg": 30.0,
                      "fov_end_deg": 44.0}, 36.0)
    with pytest.raises(ValueError, match="loop closure"):
        compile_shot({**base, "roll_start_deg": -6.0,
                      "roll_end_deg": 6.0}, 36.0)
    c = compile_shot({**base, "fov_start_deg": 34.0,
                      "fov_end_deg": 34.0, "roll_start_deg": 4.0,
                      "roll_end_deg": 4.0}, 36.0)
    kfs = [dict(k) for k in c.keyframes]
    kfs[-1]["fov_x_deg"] = 40.0
    kfs[-1]["roll_deg"] = -4.0
    errors = check_shot_keyframes(
        "impact_corotating_lock", kfs, duration_sec=36.0,
        hero_radius_units=1.0, fov_x_deg=34.0)
    assert any("end FOV" in e and "loop closure" in e for e in errors)
    assert any("end roll" in e and "loop closure" in e for e in errors)


def test_group_span_clamp_waiver_and_conflicts():
    # Centroid far left: raw screen_uv u past 0.95. No silent
    # clamp without a waiver; with one, clamped and counted.
    subjects = [[-5.0, 0.0, 1.0], [-3.0, 0.0, 1.0]]
    clamp_shot = {
        "preset": "home_anchor_horizon_widening", "hero": "origin",
        "fill_frac": 0.60, "zoom_ratio": 4.2, "orbit_deg": 70.0,
        "foreground_element": "shell edge",
        "group_subjects": subjects}
    with pytest.raises(ValueError, match="screen_uv"):
        compile_shot(clamp_shot, 45.0)
    c = compile_shot(
        {**clamp_shot,
         "group_framing_waiver_reason": "centroid clamp test"}, 45.0)
    assert c.metrics["group_span"]["screen_uv_clamped"] is True
    assert c.metrics["group_span"]["framing_waiver_count"] == 1
    # Group plus hero radius / stepped rungs both claim the hero.
    with pytest.raises(ValueError, match="both authored"):
        compile_shot(_group_shot(subjects, hero_radius_units=1.0), 36.0)
    with pytest.raises(ValueError, match="stepped_rung_log"):
        compile_shot(_shot(hero_radius_units=None,
                           group_subjects=subjects), 36.0)
    # Tampered frame-0 placement: span top inside Card 1 fails
    # with separate half height even though width fits.
    spec = load_spec(
        REPO_ROOT / "films/four-moon-systems-polish-proof/spec.yaml")
    errors, metrics = check_shot_spec(spec)
    assert errors == []
    assert metrics["shot_group_half_width_units"] == pytest.approx(2.5)
    assert metrics["shot_group_half_height_units"] == pytest.approx(6.75)
    # fill_frac 0.68 since Rig v7 Phase 1 hero-footprint calibration
    assert metrics["shot_group_fill_x"] == pytest.approx(0.448, abs=0.01)
    assert metrics["shot_group_fill_y"] == pytest.approx(0.68)
    assert metrics["shot_group_framing_waiver_count"] == 0
    spec.camera.keyframes[0].screen_uv = (0.47, 0.44)
    errors, _ = check_shot_spec(spec)
    assert any("group span top" in e and "Card 1" in e for e in errors)


def test_group_schema_needs_two_positive_radii():
    with pytest.raises(ValidationError, match="at least two"):
        ShotSpec(preset="oblique_cutaway_orbit", hero="origin",
                 group_subjects=[[0.0, 0.0, 1.0]])
    with pytest.raises(ValidationError, match="positive"):
        ShotSpec(preset="oblique_cutaway_orbit", hero="origin",
                 group_subjects=[[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
    with pytest.raises(ValidationError, match="positive"):
        ShotSpec(preset="oblique_cutaway_orbit", hero="origin",
                 group_subjects=[[0.0, 0.0, 1.0], [1.0, 0.0, -2.0]])
    with pytest.raises(ValueError, match="positive"):
        group_span_framing([(0.0, 0.0, 1.0), (1.0, 0.0, -1.0)],
                           0.62, 37.3)


def test_sampled_b0_fov_roll_metrics():
    spec = load_spec(
        REPO_ROOT / "films/four-moon-systems-polish-proof/spec.yaml")
    errors, metrics = check_shot_spec(spec)
    assert errors == []
    assert metrics["shot_sampled_fov_start_deg"] == pytest.approx(34.0)
    assert metrics["shot_sampled_fov_end_deg"] == pytest.approx(34.0)
    assert metrics["shot_sampled_roll_start_deg"] == pytest.approx(4.0)
    assert metrics["shot_sampled_roll_end_deg"] == pytest.approx(-4.0)
    assert metrics["shot_sampled_max_roll_rate_deg_per_sec"] > 0.0
    assert metrics["shot_sampled_apparent_zoom_ratio"] == pytest.approx(
        metrics["shot_zoom_ratio"], abs=0.02)
    assert metrics["shot_sampled_dwell_dex_per_sec"] == pytest.approx(0.0)


def test_grade_occupancy_guard_cap_and_mirror():
    with pytest.raises(ValidationError, match="grade_shadow_lift"):
        LookSpec(grade_shadow_lift=0.08)
    with pytest.raises(ValidationError, match="occupancy floor"):
        LookSpec(grade_gamma=1.9)
    with pytest.raises(ValidationError, match="occupancy floor"):
        LookSpec(grade_gain=1.9)
    with pytest.raises(ValidationError, match="occupancy floor"):
        LookSpec(grade_shadow_lift=0.01, grade_gamma=1.2,
                 grade_gain=1.2)
    # Proof grade passes; saturation 0 is a real grade.
    LookSpec(grade_shadow_lift=0.01, grade_saturation=1.08)
    LookSpec(grade_saturation=0.0)
    # Raw mirror catches a spec that bypassed schema load.
    errors = check_phase2_look_guards(
        {"look": {"grade_shadow_lift": 0.08}})
    assert any("grade_shadow_lift" in e for e in errors)
    errors = check_phase2_look_guards({"look": {"grade_gamma": 1.9}})
    assert any("occupancy floor" in e for e in errors)
    assert check_phase2_look_guards(
        {"look": {"grade_shadow_lift": 0.01,
                  "grade_saturation": 0.0}}) == []


def test_volumetric_glow_declaration_fails_loud():
    with pytest.raises(ValidationError, match="volumetric_glow_strength"):
        LookSpec(volumetric_glow_strength=0.5)
    errors = check_phase2_look_guards(
        {"look": {"volumetric_glow_strength": 0.5}})
    assert any("volumetric_glow_strength" in e for e in errors)
    LookSpec(volumetric_glow_strength=0.0)


def test_pre_grade_occupancy_measure():
    from verify.verify_visual_craft import check_visual_craft

    graded = np.zeros((480, 270, 3), dtype=np.uint8)
    graded[:48] = 255  # 10% occupancy, contrast reads
    pre = np.zeros((480, 270, 3), dtype=np.uint8)
    report = check_visual_craft(
        graded, graded, pre_grade_frame_0=pre,
        pre_grade_frame_mid=pre)
    assert any("pre-grade" in e for e in report["errors"])
    assert report["metrics"]["frames"]["frame_0000"][
        "pre_grade_occupancy"] == 0.0
    report = check_visual_craft(
        graded, graded, pre_grade_frame_0=graded,
        pre_grade_frame_mid=graded)
    assert not any("pre-grade" in e for e in report["errors"])


def test_grade_saturation_zero_and_path_wiring(tmp_path):
    from hud_overlay.composite import (
        _composite_cards_only_frame,
        _grade_from_spec,
        composite_layers_float,
    )
    from hud_overlay.draw_hud import composite_hud_over_3d

    spec = SimpleNamespace(look=SimpleNamespace(
        grade_shadow_lift=0.0, grade_gamma=1.0, grade_gain=1.0,
        grade_saturation=0.0))
    grade = _grade_from_spec(spec)
    assert grade is not None and grade["saturation"] == 0.0
    identity = SimpleNamespace(look=SimpleNamespace(
        grade_shadow_lift=0.0, grade_gamma=1.0, grade_gain=1.0,
        grade_saturation=1.0))
    assert _grade_from_spec(identity) is None
    # Five-card float path desaturates.
    red = np.zeros((4, 4, 3), dtype=np.float32)
    red[..., 0] = 0.8
    out = composite_layers_float(red, [], vignette_strength=0.0,
                                 grade=grade)
    assert np.allclose(out[..., 0], out[..., 1])
    assert np.allclose(out[..., 1], out[..., 2])
    # Legacy/no-HUD path: cards-only frame with no cards must
    # grade, not hardlink the saturated base.
    src = tmp_path / "frame_0000.png"
    Image.fromarray(
        np.tile(np.array([[[204, 0, 0]]], dtype=np.uint8), (8, 8, 1))
    ).save(src)
    dst = tmp_path / "out.png"
    _composite_cards_only_frame(
        (str(src), str(dst), [], 8, 8, 1, grade))
    got = np.asarray(Image.open(dst).convert("RGB"), dtype=float)
    assert abs(got[..., 0].mean() - got[..., 1].mean()) < 2.0
    # Legacy HUD composite grades the base under the HUD.
    dst2 = tmp_path / "out2.png"
    composite_hud_over_3d(
        src, Image.new("RGBA", (8, 8), (0, 0, 0, 0)), dst2,
        dither=False, grade=grade)
    got2 = np.asarray(Image.open(dst2).convert("RGB"), dtype=float)
    assert abs(got2[..., 0].mean() - got2[..., 1].mean()) < 2.0
