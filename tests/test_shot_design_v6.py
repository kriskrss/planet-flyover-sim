"""Rig v6 Phase 1 camera tests: named shots, zoom curves, Gate B0 shot checks."""

from __future__ import annotations

import json
import math
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pytest
import yaml
from pydantic import ValidationError

from sim_core.shot_design import (
    ANGULAR_CAP_DEG_S,
    CARD_DEX_CAP,
    CARD_WINDOWS_U,
    CRUISE_DEX_CAP,
    FOREGROUND_REQUIRED_PRESETS,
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
    segment_overlaps_card_window,
    solve_distance,
    stepped_rung_distances,
)
from sim_core.spec_schema import CameraSpec, FilmSpec, ShotSpec, load_spec
from verify.verify_visibility import _shot_anchor_resolution, check_shot_spec, verify_visibility

REPO_ROOT = Path(__file__).resolve().parent.parent


def _default_shot(name: str) -> dict:
    shot = {
        "preset": name,
        "hero": "origin",
        "hero_radius_units": 2.6,
        "foreground_element": "test foreground edge",
    }
    if name == "top_down_to_side_tracking":
        shot["top_down_reason"] = "plane view opens the film"
    if name == "oblique_to_polar_mandala":
        # Phase 3: the mandala reason is declared by the film,
        # never auto-filled by the compiler.
        shot["top_down_reason"] = "planar pattern reads from over the plane"
    if name == "scale_engulf_pullback":
        # Rung ratio 2 per jump: segment dex 0.067 at 45 s, inside the
        # card-read cap. Ratio 4 jumps (dex 0.134) now fail that cap;
        # see test_card_window_dex_cap.
        shot["rung_radii"] = [0.5, 1.0, 2.0, 4.0]
    return shot


def test_registry_matches_schema_literals() -> None:
    assert set(SHOT_NAMES) == {
        "periapsis_skim_to_system_reveal",
        "scale_engulf_pullback",
        "home_anchor_horizon_widening",
        "oblique_cutaway_orbit",
        "impact_corotating_lock",
        "top_down_to_side_tracking",
        "observer_sky_to_space_handoff",
        "oblique_to_polar_mandala",
        "vertical_stack_infographic",
        "group_stack_pullback_orbit",
        "hero_crop_pullback",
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
    if name != "hero_crop_pullback":  # cropped by a frame edge on purpose
        assert 0.38 <= compiled.metrics["fill_frac_frame0"] <= 0.72
    for kf in kfs:
        assert preset.elev_band[0] <= kf["elev_deg"] <= preset.elev_band[1]
        assert kf["screen_uv"] != (0.5, 0.5)
    assert compiled.metrics["max_dex_per_sec"] <= CRUISE_DEX_CAP
    assert compiled.metrics["max_angular_deg_per_sec"] <= ANGULAR_CAP_DEG_S
    errors = check_shot_keyframes(
        name, kfs, duration_sec=45.0, hero_radius_units=2.6 if name != "scale_engulf_pullback" else 0.5,
        fov_x_deg=compiled.fov_x_deg, lens_mm=compiled.lens_mm,
        foreground_element="test foreground edge",
        top_down_reason=_default_shot(name).get("top_down_reason"),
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
          "foreground_element": "Earth trail ring",
          "hero_radius_units": 2.6, "zoom_ratio": 2.0}, "under floor"),
        ({"preset": "home_anchor_horizon_widening", "hero": "origin",
          "foreground_element": "Earth trail ring",
          "hero_radius_units": 2.6, "fill_frac": 0.30}, "fill"),
        ({"preset": "home_anchor_horizon_widening", "hero": "origin",
          "foreground_element": "Earth trail ring",
          "hero_radius_units": 2.6, "elev_start_deg": 65.0}, "top-down"),
        ({"preset": "home_anchor_horizon_widening", "hero": "origin",
          "foreground_element": "Earth trail ring",
          "hero_radius_units": 2.6, "dwell_sec": 4.0}, "dwell"),
        ({"preset": "home_anchor_horizon_widening", "hero": "origin",
          "foreground_element": "Earth trail ring"}, "hero_radius_units"),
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
              "hero_radius_units": 2.82, "zoom_ratio": 4.8, "duration_sec": 45.0,
              "foreground_element": "Saturn ring plane edge"},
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
    assert metrics["shot_fill_frac_frame0"] == pytest.approx(0.66)
    assert metrics["shot_elev_start_deg"] == 15.0
    assert metrics["shot_sampled_max_dex_per_sec"] <= CRUISE_DEX_CAP
    assert metrics["shot_sampled_max_angular_deg_per_sec"] <= ANGULAR_CAP_DEG_S

    voyager = load_spec(REPO_ROOT / "films/voyager-light-day-v3/spec.yaml")
    errors, metrics = check_shot_spec(voyager)
    assert errors == []
    assert metrics["shot_zoom_ratio_end_start"] == pytest.approx(4.2)
    assert metrics["shot_elev_start_deg"] == 26.0
    assert metrics["shot_sampled_dwell_dex_per_sec"] <= CARD_DEX_CAP
    # Frame-0 thumbnail contrast measured 0.145 vs the 0.15 floor
    # at fill 0.60 / trail_px 3.0 (Mac build, Dec 16 2026), then
    # 0.008 at fill 0.65 / trail_px 4.0 (Dec 17, 2026). Fill is
    # now the band edge, trails 6.0px, and a Sun disc is drawn at
    # the origin; ambient/bloom stay at house caps.
    assert metrics["shot_fill_frac_frame0"] == pytest.approx(0.679)
    assert voyager.actors[0].trail_px == pytest.approx(6.0)
    assert voyager.look.ambient_emission <= 0.01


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
    assert res.metrics["shot_anchor_resolved"] is True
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


def _raw_spec(keyframes: list[dict], waiver: str | None = None, schema_version: int = 3):
    cam = CameraSpec(
        rig="continuous_orbit",
        keyframes=keyframes,
        raw_keyframe_waiver_reason=waiver,
    )
    return SimpleNamespace(
        schema_version=schema_version,
        camera=cam,
        duration_sec=45.0,
        resolution=(1080, 1920),
    )


def _kf(t: float, dist: float, elev: float = 20.0, azim: float = 0.0) -> dict:
    return {"t_sec": t, "dist": dist, "elev_deg": elev, "azim_deg": azim, "target": "origin"}


def test_raw_keyframe_generic_floors() -> None:
    # Zoom under 2.0x.
    errors, metrics = check_shot_spec(_raw_spec([_kf(0.0, 10.0, azim=-40.0), _kf(45.0, 12.0, azim=40.0)]))
    assert any("raw keyframe zoom 1.20x under floor" in e for e in errors)
    assert metrics["raw_zoom_ratio"] == pytest.approx(1.2)
    assert metrics["raw_waiver_count"] == 0
    # Elevation over 60 deg (zoom itself is fine).
    errors, _ = check_shot_spec(_raw_spec([_kf(0.0, 10.0, elev=70.0), _kf(45.0, 30.0, elev=20.0)]))
    assert any("raw keyframe elevation 70.0 deg over 60 deg" in e for e in errors)
    # Segment dex over 0.55 dex/s.
    errors, _ = check_shot_spec(_raw_spec([_kf(0.0, 10.0), _kf(1.0, 40.0), _kf(45.0, 40.0)]))
    assert any("raw keyframe zoom rate" in e and "dex/s" in e for e in errors)
    # Segment angular rate over 12 deg/s.
    errors, _ = check_shot_spec(
        _raw_spec([_kf(0.0, 10.0, azim=0.0), _kf(1.0, 10.0, azim=30.0), _kf(45.0, 30.0, azim=40.0)])
    )
    assert any("raw keyframe angular rate 30.0 deg/s" in e for e in errors)
    # A raw film inside every floor passes with metrics and no waiver.
    errors, metrics = check_shot_spec(_raw_spec([_kf(0.0, 10.0, azim=-40.0), _kf(45.0, 30.0, azim=40.0)]))
    assert errors == []
    assert metrics["raw_zoom_ratio"] == pytest.approx(3.0)
    assert metrics["raw_waiver_count"] == 0
    # Schema < 3 raw specs keep the legacy pass, no metrics.
    errors, metrics = check_shot_spec(
        _raw_spec([_kf(0.0, 10.0), _kf(45.0, 12.0)], schema_version=2)
    )
    assert errors == [] and metrics == {}


def test_raw_keyframe_waiver_is_counted_not_silent() -> None:
    reason = "legacy v3 raw keyframes zoom 1.20x, re-shot in Rig v6 Phase 2/3"
    spec = _raw_spec(
        [_kf(0.0, 10.0, elev=70.0), _kf(45.0, 12.0, elev=20.0)], waiver=reason
    )
    errors, metrics = check_shot_spec(spec)
    assert errors == []
    assert metrics["raw_waiver_count"] == 1
    assert metrics["raw_waiver_reason"] == reason
    assert metrics["raw_zoom_ratio"] == pytest.approx(1.2)
    assert metrics["raw_max_elev_deg"] == pytest.approx(70.0)
    # An empty waiver string is no waiver.
    errors, metrics = check_shot_spec(
        _raw_spec([_kf(0.0, 10.0), _kf(45.0, 12.0)], waiver="  ")
    )
    assert any("under floor" in e for e in errors)
    assert metrics["raw_waiver_count"] == 0


# Current on-disk waiver set (Spark review, Dec 16, 2026): the three
# films re-shot in Phase 2/3 (black-holes-bh1-to-ton618,
# inside-europa-ocean, star-types-ladder) left this list when they
# gained named shots; test_waiver_list_matches_specs_on_disk keeps
# this list from going stale again.
RAW_WAIVED_FILMS = [
    "dart-dimorphos-loop-v3",
    "earth-in-the-cosmic-web",
    "g5-solar-storm",
    "ladder-stars-data-only",
    "our-cosmic-address-fermi-bubbles",
    "peg-visitor-data-only",
    "probes-mercury-parker-messenger",
    "sky-eclipse-track",
]

# Formerly waived, now re-shot with a named shot and no waiver.
RESHOT_FILMS = {
    "black-holes-bh1-to-ton618": "scale_engulf_pullback",
    "inside-europa-ocean": "oblique_cutaway_orbit",
    "star-types-ladder": "scale_engulf_pullback",
    "galaxy-sizes-segue2-to-ic1101": "scale_engulf_pullback",
}


@pytest.mark.parametrize("film", RAW_WAIVED_FILMS)
def test_legacy_raw_v3_specs_carry_counted_waiver(film: str) -> None:
    spec = load_spec(REPO_ROOT / f"films/{film}/spec.yaml")
    assert spec.camera.shot is None
    assert spec.camera.raw_keyframe_waiver_reason
    errors, metrics = check_shot_spec(spec)
    assert errors == []
    assert metrics["raw_waiver_count"] == 1
    assert "re-shot in Rig v6 Phase 2/3" in metrics["raw_waiver_reason"]
    assert metrics["raw_zoom_ratio"] < 2.0


@pytest.mark.parametrize("film,preset", sorted(RESHOT_FILMS.items()))
def test_reshot_films_have_named_shot_and_no_waiver(film: str, preset: str) -> None:
    spec = load_spec(REPO_ROOT / f"films/{film}/spec.yaml")
    assert spec.camera.shot is not None
    assert spec.camera.shot.preset == preset
    assert not spec.camera.raw_keyframe_waiver_reason
    errors, metrics = check_shot_spec(spec)
    assert errors == []
    assert metrics.get("raw_waiver_count", 0) == 0


def test_waiver_list_matches_specs_on_disk() -> None:
    """RAW_WAIVED_FILMS is exactly the set of specs carrying a waiver.

    Scans raw spec text so a film that gains or drops a waiver (or a
    named shot) fails here until the list above is updated, instead
    of the parametrized test silently covering a stale set.
    """
    import re

    on_disk = set()
    for spec_path in sorted((REPO_ROOT / "films").glob("*/spec.yaml")):
        text = spec_path.read_text(encoding="utf-8")
        match = re.search(
            r"raw_keyframe_waiver_reason:\s*[\"']?([^\"'\n]+)", text)
        if match and match.group(1).strip() not in ("", "null", "~"):
            on_disk.add(spec_path.parent.name)
    assert on_disk == set(RAW_WAIVED_FILMS)
    assert not on_disk & set(RESHOT_FILMS)


@pytest.mark.parametrize("preset", sorted(FOREGROUND_REQUIRED_PRESETS))
def test_foreground_required_for_hero_awe_presets(preset: str) -> None:
    shot = {"preset": preset, "hero": "origin", "hero_radius_units": 2.6}
    with pytest.raises(ValueError, match="foreground_element or foreground_none_reason"):
        compile_shot(shot, duration_sec=45.0)
    shot["foreground_none_reason"] = "empty interstellar space, no edge element exists"
    compiled = compile_shot(shot, duration_sec=45.0)
    assert compiled.metrics["foreground_none_reason"].startswith("empty interstellar")
    shot["foreground_element"] = "ring plane edge"
    del shot["foreground_none_reason"]
    assert compile_shot(shot, duration_sec=45.0).metrics["foreground_element"] == "ring plane edge"


def test_foreground_not_required_for_other_presets_and_gate_errors() -> None:
    # Oblique cutaway declares no foreground and still compiles.
    compiled = compile_shot(
        {"preset": "oblique_cutaway_orbit", "hero": "origin", "hero_radius_units": 2.6},
        duration_sec=45.0,
    )
    assert compiled.metrics["foreground_element"] is None
    # Gate layer: a shot spec with the declaration cleared errors in
    # check_shot_spec, not only at compile time.
    cam = CameraSpec(
        rig="continuous_orbit",
        shot={
            "preset": "home_anchor_horizon_widening",
            "hero": "origin",
            "secondary": "Earth",
            "hero_radius_units": 2.6,
            "duration_sec": 45.0,
            "foreground_element": "Earth trail ring",
        },
    )
    spec = SimpleNamespace(
        schema_version=3, camera=cam, duration_sec=45.0, resolution=(1080, 1920)
    )
    errors, metrics = check_shot_spec(spec)
    assert errors == []
    assert metrics["shot_foreground_element"] == "Earth trail ring"
    cam.shot.foreground_element = None
    errors, _ = check_shot_spec(spec)
    assert any("foreground_element or foreground_none_reason" in e for e in errors)


def test_card_window_dex_cap() -> None:
    assert CARD_WINDOWS_U == ((0.0, 0.16), (0.21, 0.36), (0.41, 0.56), (0.61, 0.76), (0.82, 0.98))
    # The compiled u 0.76 to 0.82 segment sits in the card gap.
    assert not segment_overlaps_card_window(0.76, 0.82)
    assert segment_overlaps_card_window(0.75, 0.82)
    assert segment_overlaps_card_window(0.82, 1.0)
    assert segment_overlaps_card_window(0.044, 0.36)
    # Short home-anchor cruise: segment dex about 0.088 dex/s under
    # Cards 2 to 4. Dwell-only enforcement passed this; the card-window
    # cap rejects it (still under the 0.55 cruise cap).
    shot = _default_shot("home_anchor_horizon_widening")
    with pytest.raises(ValueError, match="card read cap"):
        compile_shot(shot, duration_sec=12.0)
    # Stepped rung jumps of ratio 4 run 0.134 dex/s across card windows
    # at 45 s and fail; ratio 2 jumps pass (the default fixture).
    with pytest.raises(ValueError, match="card read cap"):
        compile_shot(
            {
                "preset": "scale_engulf_pullback",
                "hero": "origin",
                "hero_radius_units": 0.5,
                "rung_radii": [0.5, 2.0, 8.0, 32.0],
            },
            duration_sec=45.0,
        )
    # Proof-film rates sit far inside the cap (computed from the
    # compiled shots): Cassini max card segment 0.02145 dex/s,
    # Voyager 0.01786 dex/s, cap 0.08 dex/s.
    for film in ("probes-saturn-cassini", "voyager-light-day-v3"):
        raw = yaml.safe_load((REPO_ROOT / f"films/{film}/spec.yaml").read_text(encoding="utf-8"))
        duration = float(raw["duration_sec"])
        compiled = compile_shot(raw["camera"]["shot"], duration_sec=duration)
        card_dex = [
            abs(math.log10(b["dist"] / a["dist"])) / (b["t_sec"] - a["t_sec"])
            for a, b in zip(compiled.keyframes, compiled.keyframes[1:])
            if segment_overlaps_card_window(a["t_sec"] / duration, b["t_sec"] / duration)
        ]
        assert max(card_dex) <= CARD_DEX_CAP


def test_shot_anchor_resolution() -> None:
    resolved, errors = _shot_anchor_resolution(
        SimpleNamespace(hero="Saturn", secondary="Cassini"),
        {"saturn": object(), "cassini": object()},
    )
    assert resolved and errors == []
    # Origin hero resolves via its secondary.
    resolved, errors = _shot_anchor_resolution(
        SimpleNamespace(hero="origin", secondary="Earth"), {"earth": object()}
    )
    assert resolved and errors == []
    # Origin with no secondary does not resolve.
    resolved, errors = _shot_anchor_resolution(
        SimpleNamespace(hero="origin", secondary=None), {"earth": object()}
    )
    assert not resolved and any("shot hero 'origin'" in e for e in errors)
    # Missing secondary fails even when the hero resolves.
    resolved, errors = _shot_anchor_resolution(
        SimpleNamespace(hero="Saturn", secondary="Cassini"), {"saturn": object()}
    )
    assert not resolved and any("shot secondary 'Cassini'" in e for e in errors)
    # Unknown hero fails even when the secondary resolves.
    resolved, errors = _shot_anchor_resolution(
        SimpleNamespace(hero="Nope", secondary="Earth"), {"earth": object()}
    )
    assert not resolved and any("shot hero 'Nope'" in e for e in errors)


def test_gate_b0_shot_film_zero_featured_is_an_error(tmp_path: Path) -> None:
    """No shot exemption: unresolved anchors feature zero frames and fail."""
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
    xyz = np.zeros((3, 2, 3))
    xyz[:, 0] = [10.3, 0.0, 0.0]   # Neptune; Earth (secondary) is absent
    xyz[:, 1] = [-15.5, 0.0, 0.0]  # Voyager 1
    np.savez(
        tmp_path / "truth_frames.npz",
        actor_main_scene_xyz=xyz,
        actor_main_names=np.array(["Neptune", "Voyager 1"]),
    )
    res = verify_visibility(tmp_path, spec)
    assert not res.passed
    assert res.metrics["frames_checked"] == 0
    assert res.metrics["shot_anchor_resolved"] is False
    assert any("zero featured frames" in e for e in res.errors)
    assert any("shot secondary 'Earth'" in e for e in res.errors)
