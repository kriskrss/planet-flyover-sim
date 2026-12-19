"""Rig v7 Phase 1: visual bar V1-V7, shader fixes, calibrator parity.

Each test pins a Dec 17 defect: dim TON disc, hidden/camouflaged
Neptune, empty Fermi outline, calibrator measuring HUD pixels the
gate excludes, moons inside the planet disc, fake strand shear.
"""
import json
import math

import numpy as np
import pytest
from PIL import Image

from verify.visual_bar_v7 import anchor_contrast, check_v7


def _structured_frame(seed=0):
    """Textured bright disc on dark space, RGB uint8 1080x1920-ish."""
    rng = np.random.default_rng(seed)
    h, w = 960, 540
    yy, xx = np.mgrid[0:h, 0:w]
    dist = np.sqrt((xx - w / 2) ** 2 + (yy - h / 2) ** 2)
    frame = np.zeros((h, w, 3), dtype=float)
    disc = dist <= 150
    texture = 0.55 + 0.35 * np.sin(xx / 9.0) * np.cos(yy / 13.0) \
        + rng.normal(0, 0.05, (h, w))
    for c, tint in enumerate((0.35, 0.55, 1.0)):
        frame[..., c] = np.where(disc, texture * tint, 0.01)
    halo = np.clip(1.0 - dist / 320.0, 0, 1) ** 2 * 0.16
    frame += halo[..., None] * np.array([0.4, 0.5, 1.0])
    frame[disc & (dist < 40)] = 1.0
    return np.clip(frame * 255, 0, 255).astype(np.uint8)


def _samples(frame, anchor):
    return [{"u": u, "frame": frame, "exclude_boxes": [],
             "anchors": [anchor]}
            for u in (0.0, 0.25, 0.50, 0.85)]


NEPTUNE = {"name": "Neptune", "u": 270, "v": 480, "r_px": 150,
           "in_frame": True, "visual_kind": "world", "emissive": False,
           "featured": True, "swarm_color_hex": "#E3F6FE"}


def test_v7_passes_structured_world():
    report = check_v7(
        _samples(_structured_frame(), NEPTUNE),
        banding=0.01, wcag=7.0,
        adjacent_occupancies=[(0.20, 0.21)] * 4)
    assert report["passed"], report["errors"]


def test_v7_catches_hidden_neptune():
    frame = np.full((960, 540, 3), 8, dtype=np.uint8)
    report = check_v7(
        _samples(frame, NEPTUNE), banding=0.01, wcag=7.0,
        adjacent_occupancies=[(0.0, 0.0)] * 4)
    assert not report["passed"]
    assert any(e.startswith("V6 Neptune") for e in report["errors"])
    assert any(e.startswith("V1") for e in report["errors"])


def test_v7_catches_same_tint_swarm_camouflage():
    anchor = dict(NEPTUNE, swarm_color_hex="#3355AA")
    report = check_v7(
        _samples(_structured_frame(), anchor),
        banding=0.01, wcag=7.0,
        adjacent_occupancies=[(0.20, 0.20)] * 4)
    # Disc mean is blue; a blue swarm tint must not separate.
    assert any("swarm tint" in e for e in report["errors"]), report


def test_v7_unmeasured_checks_are_errors_not_passes():
    report = check_v7(
        _samples(_structured_frame(), NEPTUNE),
        banding=0.01, wcag=None, adjacent_occupancies=None)
    assert any("WCAG unmeasurable" in e for e in report["errors"])
    assert any("temporal" in e for e in report["errors"])


def test_v7_dim_disc_fails_v5_and_v3():
    frame = (_structured_frame().astype(float) * 0.18).astype(np.uint8)
    anchor = {"name": "TON 618", "u": 270, "v": 480, "r_px": 150,
              "in_frame": True, "visual_kind": "plasma",
              "emissive": True, "featured": True}
    report = check_v7(
        _samples(frame, anchor), banding=0.01, wcag=7.0,
        adjacent_occupancies=[(0.2, 0.2)] * 4, awe=True)
    assert any(e.startswith("V5") for e in report["errors"]), report


def test_anchor_contrast_disc_vs_annulus():
    frame = _structured_frame()
    assert anchor_contrast(frame, (270, 480), 150) > 0.12
    flat = np.full((960, 540), 30, dtype=np.uint8)
    assert anchor_contrast(flat, (270, 480), 150) < 0.01


def test_strand_shells_carry_true_kerr_shear():
    from blender_kit.morphology import mri_disc_strand_mesh_data

    shells = mri_disc_strand_mesh_data(
        rs_units=2.0, spin_a_star=0.6, disc_strength=1.1)
    ratios = [s["omega_ratio_to_inner"] for s in shells]
    assert ratios == sorted(ratios, reverse=True)
    assert ratios[0] > 0.7
    assert ratios[-1] < 0.35
    assert shells[0]["omega_shear_ratio"] > 3.0
    # Radial bands overlap and together span ISCO to outer edge.
    assert shells[0]["inner_radius"] < shells[-1]["inner_radius"]
    assert shells[-1]["outer_radius"] == pytest.approx(4.5 * 2.0)
    peak = max(max(s["strengths"]) for s in shells)
    assert peak > 3.5  # HDR beaming peak at disc_strength 1.1


def test_moon_clearance_and_swarm_tint():
    from sim_core.moon_systems import (
        MOON_CLEARANCE_FACTOR, moon_swarm_tint, moon_system_positions)

    systems = [
        {"name": "Neptune", "count": 16, "center": [0, 0, -4.5],
         "radius_units": 0.8, "extent_units": 2.0, "regular_frac": 0.44},
        {"name": "Jupiter", "count": 115, "center": [0, 0, 1.5],
         "radius_units": 1.1, "extent_units": 2.3, "regular_frac": 0.12},
        {"name": "Saturn", "count": 293, "center": [0, 0, 4.5],
         "radius_units": 1.0, "extent_units": 2.5, "regular_frac": 0.08},
    ]
    t = np.linspace(0, 36, 37)
    pos = moon_system_positions(systems, t, 36.0, seed=17)
    for system in systems:
        centre = np.array(system["center"], dtype=float)
        dist = np.linalg.norm(pos[system["name"]] - centre, axis=-1)
        assert dist.min() >= (
            MOON_CLEARANCE_FACTOR * system["radius_units"] - 1e-5)
    tint = moon_swarm_tint("#4CC9F0")
    assert tint != "#4CC9F0"
    rgb = [int(tint[i:i + 2], 16) for i in (1, 3, 5)]
    assert min(rgb) > 180  # pale, far from the blue disc fill
    with pytest.raises(ValueError):
        moon_system_positions(
            [{"name": "Neptune", "count": 16, "center": [0, 0, 0],
              "radius_units": 1.0, "extent_units": 1.2,
              "regular_frac": 0.4}], t, 36.0)


def test_fermi_assembly_is_volumetric():
    from blender_kit.cosmic_builders import (
        fermi_bubble_assembly, fermi_filament_points)

    plan = fermi_bubble_assembly(1.08, guide_boost=1.0)
    assert [layer["scale"] for layer in plan["layers"]] == [1.0, 0.82, 0.58]
    assert all(layer["interior_alpha"] > 0 for layer in plan["layers"])
    boosted = fermi_bubble_assembly(1.08, guide_boost=2.0)
    assert boosted["layers"][2]["strength"] > plan["layers"][2]["strength"]
    ribs = fermi_filament_points(1.08, sign=1.0)
    assert len(ribs) == 6
    for rib in ribs:
        assert rib[:, 2].max() == pytest.approx(1.08)
        radial = np.hypot(rib[:, 0], rib[:, 1])
        assert radial.max() <= 0.32 * 1.08  # inside the lobe ellipsoid


def test_dense_spiral_attributes_24k():
    from blender_kit.galaxy_builder import dense_spiral_galaxy_attributes

    attrs = dense_spiral_galaxy_attributes(
        n_stars=24000, radius_units=2.16, seed=100, arms=2)
    assert len(attrs["positions"]) == 24000
    again = dense_spiral_galaxy_attributes(
        n_stars=24000, radius_units=2.16, seed=100, arms=2)
    assert np.array_equal(attrs["positions"], again["positions"])
    assert attrs["strengths"].max() > 1.5
    assert attrs["radii"].max() <= 2.16 * 0.010 + 1e-6


def test_calibrator_parity_excludes_hud_boxes(tmp_path):
    from tools.calibrate_proofs import measure_frames

    frame = np.zeros((1920, 1080), dtype=np.uint8)
    frame[700:1100, 300:780] = 160          # scene disc
    frame[1500:1850, 60:1020] = 255         # card pill (HUD)
    p0 = tmp_path / "frame_0000.png"
    pm = tmp_path / "frame_mid.png"
    Image.fromarray(frame).save(p0)
    Image.fromarray(frame).save(pm)
    card = [(60, 1500, 1020, 1850)]
    with_boxes = measure_frames(p0, pm, card, card)
    without = measure_frames(p0, pm)
    assert with_boxes["frame0_occupancy"] < without["frame0_occupancy"]
    assert with_boxes["white_frac"] == 0.0   # card white is not scene
    assert without["white_frac"] > 0.1
    assert with_boxes["exclude_boxes_mid"] == 1


def test_calibrator_v7_targets_and_disc_knob():
    from tools.calibrate_proofs import read_spec_values, solve

    result = solve(
        {"frame0_occupancy": 0.20, "mid_occupancy": 0.20,
         "thumbnail_contrast": 0.30, "banding": 0.005, "p995": 0.40,
         "white_frac": 0.01},
        {"fill_frac": 0.52, "zoom_ratio": 9.0, "visual_bar": "v7",
         "disc_strength": 0.8})
    assert result["changes"]["disc_strength"] == pytest.approx(1.0)
    assert "fill_frac" not in result["changes"]


def test_spec_schema_v7_fields(tmp_path):
    from sim_core.spec_schema import FilmSpec, LookSpec

    look = LookSpec(disc_strength=1.1, hybrid_guide_boost=1.5)
    assert look.disc_strength == 1.1
    with pytest.raises(Exception):
        LookSpec(disc_strength=2.0)
    spec = {
        "schema_version": 3, "slug": "x-film", "duration_sec": 10,
        "visual_bar": "v7",
        "scale_map": {"scheme": "linear_v1"},
        "camera": {"rig": "continuous_orbit",
                   "shot": {"preset": "oblique_cutaway_orbit",
                            "hero": "origin"}},
        "look": {"occupancy_waiver_reason": "line art"},
    }
    with pytest.raises(Exception, match="occupancy_waiver"):
        FilmSpec.model_validate(spec)


def test_proof_specs_declare_v7_without_waiver():
    import yaml
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    for slug in ("ton618-kerr-strands-and-subrings",
                 "four-moon-systems-polish-proof",
                 "cosmic-address-polish-proof"):
        raw = yaml.safe_load(
            (root / "films" / slug / "spec.yaml").read_text())
        assert raw["visual_bar"] == "v7", slug
        assert not (raw.get("look") or {}).get(
            "occupancy_waiver_reason"), slug
    ton = yaml.safe_load((root / "films" / "ton618-kerr-strands-and-subrings"
                          / "spec.yaml").read_text())
    assert ton["look"]["disc_strength"] == 1.1


def test_dem_derive_mac_plan_and_synthetic_derive(tmp_path):
    from tools import fetch_dem as fd

    manifest = fd.load_manifest()
    plan = fd.derive_mac_plan(manifest)
    assert len(plan) == 6
    assert all(row["state"] in ("UNPINNED", "PINNED") for row in plan)
    # Synthetic source GeoTIFF (Pillow TIFF) -> derived product.
    product = dict(fd.get_product(manifest, "titan_mosaic_2k"))
    rng = np.random.default_rng(3)
    src = tmp_path / "titan.tif"
    Image.fromarray(
        rng.integers(0, 255, (512, 1024, 3), dtype=np.uint8)).save(src)
    report = fd.derive_product_from_source(product, src, root=tmp_path)
    assert report["size_bytes"] <= product["max_bytes"]
    assert len(report["sha256"]) == 64
    with Image.open(tmp_path / product["local_path"]) as img:
        assert img.size == (2048, 1024)
    # Pin with provenance validates; unpinned without reason fails.
    manifest_path = tmp_path / "dem_manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    fd.pin_derived_product(
        manifest_path, "titan_mosaic_2k", sha256=report["sha256"],
        size_bytes=report["size_bytes"],
        source_url=product["source"]["direct_product_url"],
        source_sha256=report["source_sha256"])
    pinned = fd.load_manifest(manifest_path)
    titan = fd.get_product(pinned, "titan_mosaic_2k")
    assert titan["pin"]["derived"]["tool"].endswith("derive-mac")
    broken = json.loads(json.dumps(manifest))
    broken["products"][0]["pin"] = {"sha256": None, "size_bytes": None,
                                    "download_url": None,
                                    "retrieved_on": None}
    broken["products"][0].pop("unpinned_reason", None)
    assert any("unpinned_reason" in e
               for e in fd.validate_manifest(broken))


def test_score_missing():
    from tools.score_idea import score

    assert score({"selection": {"awe": "x"}})["missing"]


def test_gate_fields(tmp_path):
    from tools.gate_record import compile_pack

    (tmp_path / "spec.yaml").write_text(
        "slug: x\nhybrid:\n  enabled: true\n")
    pack = compile_pack(tmp_path)
    assert pack["instagram_ai_label"] is True
    assert pack["generation_route"] == "hybrid_restyle"
    assert pack["publish_approved"] is False


def test_v7_offframe_annulus_skips_not_zero_fails():
    # TON frame 0 geometry: anchor radius larger than the frame,
    # camera inside the disc. V4/V6 must skip that sample and
    # measure at a later u, not score a fake 0.000.
    frame = _structured_frame()
    huge = {"name": "TON 618", "u": 270, "v": 480, "r_px": 1400,
            "in_frame": True, "visual_kind": "plasma",
            "emissive": True, "featured": True}
    normal = dict(huge, r_px=150)
    samples = [
        {"u": 0.0, "frame": frame, "exclude_boxes": [],
         "anchors": [huge]},
        {"u": 0.25, "frame": frame, "exclude_boxes": [],
         "anchors": [huge]},
        {"u": 0.50, "frame": frame, "exclude_boxes": [],
         "anchors": [normal]},
        {"u": 0.85, "frame": frame, "exclude_boxes": [],
         "anchors": [normal]},
    ]
    report = check_v7(samples, banding=0.01, wcag=7.0,
                      adjacent_occupancies=[(0.2, 0.2)] * 4)
    assert not any(e.startswith(("V4", "V6")) and
                   ("u=0.00" in e or "u=0.25" in e)
                   for e in report["errors"]), report["errors"]
    row0 = report["metrics"]["samples"][0]["anchors"][0]
    assert "v4_skipped" in row0 and "v6_skipped" in row0


def test_v7_group_footprint_hero_area():
    # Four small discs in a stack: no single disc reaches 8% of
    # frame, the occupied group footprint does.
    rng = np.random.default_rng(3)
    h, w = 960, 540
    yy, xx = np.mgrid[0:h, 0:w]
    frame = np.full((h, w, 3), 3, dtype=float)
    anchors = []
    for i, cy in enumerate((180, 380, 580, 780)):
        dist = np.sqrt((xx - w / 2) ** 2 + (yy - cy) ** 2)
        disc = dist <= 70
        texture = 0.6 + 0.3 * np.sin(xx / 7.0) * np.cos(yy / 11.0) \
            + rng.normal(0, 0.04, (h, w))
        for c in range(3):
            frame[..., c] = np.where(disc, texture * 255,
                                     frame[..., c])
        anchors.append({
            "name": f"Planet{i}", "u": w / 2, "v": cy, "r_px": 70,
            "in_frame": True, "visual_kind": "world",
            "emissive": False, "featured": True})
    samples = [{"u": u, "frame": frame.astype(np.uint8),
                "exclude_boxes": [], "anchors": anchors}
               for u in (0.0, 0.25, 0.50, 0.85)]
    report = check_v7(samples, banding=0.01, wcag=7.0,
                      adjacent_occupancies=[(0.2, 0.2)] * 4)
    assert report["metrics"]["hero_footprint_frac"] >= 0.08
    assert not any(e.startswith("V2 hero")
                   for e in report["errors"]), report["errors"]


def test_preview_banding_measures_post_dither_pixels():
    # Undithered preview PNG of a smooth gradient terraces hard;
    # the master encode dithers, so preview banding must too.
    from verify.verify_pixel_gate import (
        mach_banding_score, preview_banding_luma)

    h, w = 960, 540
    yy, xx = np.mgrid[0:h, 0:w]
    grad = np.clip(8 + (xx + yy) / 40.0, 0, 72)
    rgb = np.repeat(grad[..., None], 3, axis=2).astype(np.uint8)
    raw = mach_banding_score(rgb[..., 0])
    dithered = mach_banding_score(
        preview_banding_luma(rgb, seed=0, amplitude_lsb=4.0))
    assert raw["score"] > 0.02
    assert dithered["score"] <= 0.02
