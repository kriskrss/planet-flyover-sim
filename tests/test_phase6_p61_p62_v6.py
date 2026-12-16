"""Rig v6 Phase 6 P6.1 + P6.2: limb, landmark, script shapes, grids.

Covers the Sun engulfment guard (T6.1), exact angular size, the
caption essay schema (D16/T6.7), the four script shapes, landmark
dwell, foreground parallax context (T6.8), the reference grid
companion (D12), and the three proof film specs loading under the
current schema with their Phase 6 declarations intact.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
PROOF_SLUGS = ("earthset-over-lunar-limb",
               "planets-at-moon-distance-horizon",
               "planet-day-lengths-spin-race")


def _phase6(slug: str) -> dict:
    spec = yaml.safe_load(
        (REPO / "films" / slug / "spec.yaml").read_text(encoding="utf-8"))
    return spec["scale_map"]["phase6"]


# ------------------------------------------------------------ P6.1 guard

def test_angular_diameter_is_exact_asin_not_small_angle():
    from sim_core.horizon_landmark import (
        MEAN_LUNAR_DISTANCE_KM, angular_diameter_deg,
        body_angular_diameter_deg, moon_widths)

    for body, radius in (("Moon", 1737.4), ("Earth", 6371.0),
                         ("Jupiter", 69911.0), ("Saturn", 58232.0)):
        expected = math.degrees(
            2.0 * math.asin(radius / MEAN_LUNAR_DISTANCE_KM))
        assert body_angular_diameter_deg(body) == pytest.approx(expected)
    # Plan numbers at mean lunar distance.
    assert body_angular_diameter_deg("Moon") == pytest.approx(0.518, abs=0.001)
    assert body_angular_diameter_deg("Earth") == pytest.approx(1.90, abs=0.01)
    assert body_angular_diameter_deg("Jupiter") == pytest.approx(20.96, abs=0.01)
    assert body_angular_diameter_deg("Saturn Rings") == pytest.approx(
        41.69, abs=0.01)
    assert moon_widths(body_angular_diameter_deg("Jupiter")) == pytest.approx(
        40.46, abs=0.05)
    # Exact form differs from 2R/d at Jupiter scale by more than the
    # Gate A2 tolerance, so the shortcut would fail this test.
    small_angle = math.degrees(2.0 * 69911.0 / MEAN_LUNAR_DISTANCE_KM)
    assert abs(angular_diameter_deg(69911.0, MEAN_LUNAR_DISTANCE_KM)
               - small_angle) > 0.05


def test_sun_at_moon_distance_engulfment_guard():
    from sim_core.horizon_landmark import (
        EngulfmentError, check_sky_disc, horizon_truth_table,
        validate_horizon_declaration)

    with pytest.raises(EngulfmentError, match="311,300"):
        check_sky_disc("Sun", 695700.0, 384400.0)
    reveal = check_sky_disc("Sun", 695700.0, 384400.0,
                            sun_engulfment_reveal=True)
    assert reveal["mode"] == "engulfment_reveal"
    assert reveal["angular_diameter_deg"] is None
    assert reveal["engulfment_depth_centre_km"] == 311300.0
    assert reveal["orbit_inside_photosphere"] is True
    # Jupiter is large and still a legal disc.
    assert check_sky_disc("Jupiter", 69911.0, 384400.0)["mode"] == "sky_disc"
    rows = horizon_truth_table(["Moon", "Jupiter", "Sun"],
                               sun_engulfment_reveal=True)
    assert [r["mode"] for r in rows] == [
        "sky_disc", "sky_disc", "engulfment_reveal"]
    errors = validate_horizon_declaration({
        "landmark": "golden_gate_south_tower",
        "bodies": ["Moon", "Sun"]})
    assert any("engulfs" in e for e in errors)
    assert validate_horizon_declaration({
        "landmark": "golden_gate_south_tower",
        "bodies": ["Moon", "Jupiter", "Sun"],
        "sun_engulfment_reveal": True}) == []


def test_landmark_plate_angular_height_and_pixel_diameter():
    from sim_core.horizon_landmark import (
        disc_pixel_diameter, get_landmark, landmark_plate_points,
        plate_height_units, vertical_fov_deg)

    tower = get_landmark("golden_gate_south_tower")
    assert tower.angular_height_deg == pytest.approx(3.10, abs=0.01)
    assert get_landmark("great_pyramid_giza").angular_height_deg == \
        pytest.approx(3.17, abs=0.01)
    points = landmark_plate_points("golden_gate_south_tower", 20.0, 30.0)
    peak = max(y for _, y in points)
    assert peak == pytest.approx(
        plate_height_units(tower.angular_height_deg, 30.0))
    # Jupiter disc pixels against the portrait vertical FOV: the
    # projected diameter must match the exact angle within 0.5%.
    fov_y = vertical_fov_deg(37.3)
    pixels = disc_pixel_diameter(20.9575, fov_y, height_px=1920)
    back = math.degrees(2.0 * math.atan(
        pixels / 1920.0 * math.tan(math.radians(fov_y) / 2.0)))
    assert back == pytest.approx(20.9575, rel=0.005)


def test_limb_patch_displacement_skirt_and_dem_pin_honesty():
    from sim_core.limb_foreground import (
        check_dem_claim, dem_claim_allowed, height_from_uint16,
        limb_patch_mesh, sample_height_grid,
        validate_limb_declaration, vertical_exaggeration_disclosure)

    heights = np.zeros((181, 361))
    heights[80:100, 170:190] = 5000.0
    mesh = limb_patch_mesh(height_m=heights, grid_n=33, sector_deg=20.0)
    radii = np.linalg.norm(mesh["verts"], axis=1)
    assert mesh["verts"].shape == (33 * 33, 3)
    assert mesh["faces"].shape == (32 * 32 * 2, 3)
    # Skirt sits on the analytical sphere; interior is displaced.
    assert radii.min() == pytest.approx(6.0, abs=1e-6)
    assert radii.max() > 6.0
    flat = limb_patch_mesh(grid_n=9)
    assert np.linalg.norm(flat["verts"], axis=1) == pytest.approx(
        np.full(81, 6.0))
    # Bilinear sampling wraps longitude.
    grid = np.arange(8, dtype=float).reshape(2, 4) * 100.0
    assert sample_height_grid(grid, np.array([0.0]),
                              np.array([180.0]))[0] == pytest.approx(
        sample_height_grid(grid, np.array([0.0]),
                           np.array([-180.0]))[0])
    assert height_from_uint16(np.array([10]), 0.5, -100.0)[0] == -95.0
    # Unpinned DEM: no real-topography claim.
    assert dem_claim_allowed() is False
    with pytest.raises(ValueError, match="UNPINNED"):
        check_dem_claim()
    assert "true scale" in vertical_exaggeration_disclosure(1.0)
    assert "amplified 3 times" in vertical_exaggeration_disclosure(3.0)
    errors = validate_limb_declaration({"claim_real_topography": True})
    assert any("UNPINNED" in e for e in errors)
    assert validate_limb_declaration(
        {"opening_mode": "limb_pov", "grid_n": 160}) == []


def test_foreground_parallax_truth_gate():
    from sim_core.limb_foreground import (
        parallax_defaults, validate_foreground_parallax)

    assert validate_foreground_parallax(
        parallax_defaults("asteroid_belt")) == []
    errors = validate_foreground_parallax(
        {"foreground_parallax": True, "context": "deep_space"})
    assert any("T6.8" in e for e in errors)
    with pytest.raises(ValueError):
        parallax_defaults("galactic_halo")
    assert validate_foreground_parallax({}) == []


# ------------------------------------------------------------ P6.2 shapes

def test_caption_essay_schema_and_card_ban():
    from sim_core.script_shapes import (
        parse_caption_essay, render_caption_essay, validate_caption_essay)

    essay = {
        "established_physics": "The shadow radius is 2.598 r_s.",
        "theoretical_interpretation": (
            "What an infalling observer meets is an open question."),
    }
    assert validate_caption_essay(essay) == []
    rendered = render_caption_essay(essay)
    assert rendered.startswith("Established physics:")
    assert "Theoretical interpretation (open question):" in rendered
    assert parse_caption_essay(rendered) == essay
    assert validate_caption_essay(None)
    assert validate_caption_essay({"established_physics": "x"})
    settled = dict(essay, theoretical_interpretation="It is settled fact.")
    assert any("open" in e for e in validate_caption_essay(settled))
    on_card = validate_caption_essay(
        essay, card_texts=[essay["theoretical_interpretation"]])
    assert any("on-screen card" in e for e in on_card)


def test_four_script_shapes_validate():
    from sim_core.script_shapes import validate_script_shape

    assert validate_script_shape({
        "script_shape": "scale_ambiguity_reveal", "fill_frac": 0.68,
        "card1_text": "Sparks in a lab, or a star torn apart?",
        "pullback_zoom": 8.0, "reveal_u": 0.2}) == []
    assert validate_script_shape({
        "script_shape": "scale_ambiguity_reveal", "fill_frac": 0.5,
        "card1_text": "A claim.", "pullback_zoom": 3.0,
        "reveal_u": 0.5})
    assert validate_script_shape({
        "script_shape": "existential_physics_question",
        "card1_text": "What does your watch read inside a black hole?",
        "contrast_frames": ["free fall proper time",
                            "distant observer redshift"],
        "caption_essay": {
            "established_physics": "Photons redshift without limit.",
            "theoretical_interpretation": "The interior fate is unresolved."},
    }) == []
    assert validate_script_shape({
        "script_shape": "misconception_flip",
        "card1_text": "Why does gravity pull toward the bottom of space?",
        "flip_u": 0.2,
        "source_note": "Source: Dziewonski and Anderson 1981 (PREM)",
        "source_note_card_index": 4}) == []
    assert any("Card 5" in e for e in validate_script_shape({
        "script_shape": "misconception_flip", "card1_text": "Why?",
        "flip_u": 0.2, "source_note": "Source: x",
        "source_note_card_index": 1}))
    assert validate_script_shape({
        "script_shape": "simultaneous_spin_race",
        "bodies": ["Earth", "Jupiter"],
        "layout_mode": "comparative_lineup",
        "clock_hours_per_sec": 6.0, "reference_grid": True}) == []
    assert validate_script_shape({"script_shape": "static_grid"})


def test_landmark_dwell_warp_monotonic_with_rate_dip():
    from sim_core.script_shapes import landmark_dwell_g, landmark_dwell_rate

    u = np.linspace(0.0, 1.0, 501)
    g = landmark_dwell_g(u, [0.36, 0.62], duration_sec=54.0)
    assert g[0] == 0.0 and g[-1] == pytest.approx(1.0)
    assert np.all(np.diff(g) > 0.0)
    rate = landmark_dwell_rate(np.array([0.36, 0.5, 0.62]), [0.36, 0.62],
                               duration_sec=54.0)
    assert rate[0] == pytest.approx(0.28)
    assert rate[1] == pytest.approx(1.0)
    assert rate[2] == pytest.approx(0.28)
    with pytest.raises(ValueError, match="never freeze"):
        landmark_dwell_g(0.5, [0.36], 54.0, azimuth_rate_deg_s=0.5)
    with pytest.raises(ValueError):
        landmark_dwell_g(0.5, [0.36, 0.37], 54.0)


def test_thermal_age_ramp_cools_blue_white_to_ember():
    from sim_core.script_shapes import thermal_age_ramp

    out = thermal_age_ramp(np.array([0.0, 0.5, 1.0]))
    assert out["temperature_k"][0] == pytest.approx(9500.0)
    assert out["temperature_k"][-1] == pytest.approx(1800.0)
    assert np.all(np.diff(out["temperature_k"]) < 0.0)
    hot, cold = out["linear_rgb"][0], out["linear_rgb"][-1]
    assert hot[2] > cold[2] and cold[0] >= hot[0]


def test_spin_race_lineup_shared_clock_and_retrograde():
    from sim_core.script_shapes import comparative_lineup, spin_race_truth

    rows = comparative_lineup(duration_sec=45.0, clock_hours_per_sec=6.0)
    by_body = {r["body"]: r for r in rows}
    assert len(rows) == 8
    assert by_body["Jupiter"]["sidereal_period_hours"] == pytest.approx(
        9.92, abs=0.01)
    assert by_body["Jupiter"]["revolutions_in_film"] == pytest.approx(
        27.20, abs=0.01)
    assert by_body["Venus"]["retrograde"] is True
    assert by_body["Venus"]["revolutions_in_film"] < 0.0
    assert by_body["Uranus"]["axial_tilt_deg"] == pytest.approx(
        97.72, abs=0.05)
    assert by_body["Earth"]["revolutions_in_film"] == pytest.approx(
        270.0 / 23.9345, abs=0.01)
    truth = spin_race_truth()
    assert truth["spin_race_body_count"] == 8.0
    assert truth["venus_sidereal_period_hours"] == pytest.approx(
        5832.44, abs=0.1)


# --------------------------------------------------------- reference grid

def test_reference_grid_export_sizes_contrast_and_overflow(tmp_path):
    from PIL import Image

    from tools.export_covers import contrast_ratio, export_reference_grid

    cells = _phase6("planet-day-lengths-spin-race")["reference_grid"]["cells"]
    paths = export_reference_grid(cells, "Planet spin periods", tmp_path,
                                  footer="Sidereal spin period, IAU 2018.")
    assert Image.open(paths["reference_grid_9x16"]).size == (1080, 1920)
    assert Image.open(paths["reference_grid_4x5"]).size == (1080, 1350)
    assert contrast_ratio((255, 255, 255), (5, 7, 11)) >= 5.0
    with pytest.raises(ValueError):
        export_reference_grid(
            [{"label": "x" * 80, "value": "1"},
             {"label": "y", "value": "2"}], "T", tmp_path)
    with pytest.raises(ValueError):
        export_reference_grid([{"label": "only", "value": "1"}], "T",
                              tmp_path)


def test_phase6_builder_pure_geometry():
    from blender_kit.phase6_builders import (
        disc_mesh_data, disc_radius_units, lineup_spin_keyframes,
        plate_mesh_data, ring_points)
    from sim_core.script_shapes import comparative_lineup

    radius = disc_radius_units(20.9575, 30.0)
    assert math.degrees(2.0 * math.atan(radius / 30.0)) == pytest.approx(
        20.9575)
    disc = disc_mesh_data(radius, segments=32)
    assert disc["verts"].shape == (33, 3)
    plate = plate_mesh_data([(-1, 0), (-1, 1), (0, 2), (1, 1), (1, 0)],
                            depth_units=0.1)
    assert plate["verts"].shape[0] == 10
    assert ring_points(2.0).shape == (128, 3)
    venus = {r["body"]: r for r in comparative_lineup()}["Venus"]
    keys = lineup_spin_keyframes(venus, duration_sec=45.0)
    assert keys[0] == (0, 0.0) and keys[-1][1] < 0.0


# ------------------------------------------------------------- proof films

def test_proof_specs_load_declare_and_pass_script_contract():
    from sim_core.horizon_landmark import validate_horizon_declaration
    from sim_core.limb_foreground import validate_limb_declaration
    from sim_core.script_shapes import (
        parse_caption_essay, validate_caption_essay, validate_script_shape)
    from sim_core.spec_schema import load_spec
    from verify.verify_claims import check_script_contract
    from verify.verify_spec import lint_text

    for slug in PROOF_SLUGS:
        spec_path = REPO / "films" / slug / "spec.yaml"
        script = (REPO / "films" / slug / "SCRIPT.md").read_text(
            encoding="utf-8")
        spec = load_spec(spec_path)
        assert spec.slug == slug
        assert "phase6" in spec.scale_map.model_dump()
        raw = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
        errors, warnings = check_script_contract(raw, script)
        assert errors == [] and warnings == [], slug
        assert lint_text(script) == [], slug

    limb = _phase6("earthset-over-lunar-limb")["limb_foreground"]
    assert validate_limb_declaration(limb) == []
    assert limb["claim_real_topography"] is False

    horizon = _phase6("planets-at-moon-distance-horizon")["horizon_landmark"]
    assert validate_horizon_declaration(horizon) == []
    assert horizon["sun_engulfment_reveal"] is True

    spin = _phase6("planet-day-lengths-spin-race")["script_shape"]
    assert validate_script_shape(spin) == []
    script = (REPO / "films/planet-day-lengths-spin-race/SCRIPT.md").read_text(
        encoding="utf-8")
    parsed = parse_caption_essay(script)
    assert parsed is not None
    assert validate_caption_essay(parsed) == []
    assert parsed["established_physics"] == \
        spin["caption_essay"]["established_physics"]
