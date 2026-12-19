"""Rig v7 Phase 4: stacked infographic + deep scale ladders.

Catalogue truth, range truth emission, arc staging, cross-dissolve,
nebula morphology plans, stacked HUD safe zone and anchor lock,
schema wiring, and bake output for the proof films.
"""
import json
from pathlib import Path

import pytest

from blender_kit.morphology import nebula_geometry
from blender_kit.scene_runner import (
    _dissolve_alpha, scale_journey_rung_intervals)
from hud_overlay.stacked_infographic import (
    ROWS, check_anchor_lock, highlight_index, render_stacked_image,
    row_boxes, row_text_contrast, static_row_centres, validate_rows)
from sim_core.bake import bake_film
from sim_core.scale_journey import (
    arc_positions, cross_dissolve_alpha, range_truth_value,
    rung_disputed, rung_range)
from sim_core.script_shapes import vertical_solar_stack, vertical_stack_truth
from sim_core.spec_schema import load_spec
from tools.check_catalogue_consistency import check_ladders

REPO = Path(__file__).resolve().parent.parent
LADDERS = json.loads((REPO / "data/scale_ladders_pinned.json").read_text())


def rung(ladder, name):
    return next(r for r in LADDERS[ladder] if r["name"] == name)


def test_ladder_counts_sort_home_units():
    assert check_ladders(LADDERS) == []
    assert len(LADDERS["planets"]) == 12
    assert len(LADDERS["moons"]) == 12
    assert len(LADDERS["nebulae"]) == 9
    assert LADDERS["planets"][0]["name"] == "Ceres"
    assert LADDERS["planets"][-1]["name"] == "HAT-P-67 b"
    assert LADDERS["moons"][0]["name"] == "Deimos"
    assert LADDERS["moons"][-1]["name"] == "Ganymede"
    assert LADDERS["nebulae"][0]["name"] == "Cat's Eye NGC 6543"
    assert LADDERS["nebulae"][-1]["name"] == "Tarantula Nebula 30 Doradus"


def test_nebula_morphology_classes():
    kinds = {r["name"]: r["morphology"] for r in LADDERS["nebulae"]}
    assert kinds["Ring Nebula M57"] == "planetary_nebula_shell"
    assert kinds["Crab Nebula M1"] == "supernova_remnant_filaments"
    assert kinds["Orion Nebula M42"] == "hii_emission_complex"
    assert kinds["Tarantula Nebula 30 Doradus"] == "hii_emission_complex"


def test_ic1101_stellar_sort_halo_veil_rejected():
    ic = rung("galaxies", "IC 1101")
    assert ic["size_ly"] == 475000.0
    assert [float(v) for v in ic["diameter_core_range_ly"]] == \
        [400000.0, 550000.0]
    assert ic["rejected_value"]["size_ly"] == 3000000.0
    names = [r["name"] for r in LADDERS["galaxies"]]
    assert names.index("IC 1101") < names.index("NGC 6872 Condor")
    assert names[-1] == "ESO 383-76"


def test_stephenson_disputed_woh_confirmed():
    st = rung("stars", "Stephenson 2-18")
    assert rung_disputed(st)
    assert st["radius_range_rsun"] == [1900, 2150]
    assert "Fok et al. 2012" in st["disputed_citation"]
    assert "Humphreys et al. 2020" in st["disputed_citation"]
    woh = rung("stars", "WOH G64")
    assert not rung_disputed(woh)
    assert "largest confirmed" in woh["display_range_text"]


def test_range_truth_emits_range_not_midpoint():
    ton = rung("black_holes", "TON 618")
    assert range_truth_value(ton) == {"min": 4.0e10, "max": 6.6e10}
    truth = range_truth_value(rung("stars", "Stephenson 2-18"))
    assert truth["min"] == pytest.approx(1900 * 695700.0)
    assert truth["max"] == pytest.approx(2150 * 695700.0)
    assert range_truth_value(rung("stars", "Crab Pulsar")) == \
        {"min": 10.0, "max": 12.0}
    assert rung_range(rung("planets", "Kepler-22b"))["key"] == \
        "diameter_range_km"
    assert range_truth_value(rung("planets", "Earth")) == 12742.0


def test_arc_positions_active_centred_neighbours_split():
    radii = [1.5 + 0.8 * i for i in range(12)]
    pos = arc_positions(0.5, radii)
    assert pos[5][0] < 0 < pos[6][0]
    assert pos[4][0] < pos[5][0]
    assert pos[7][0] > pos[6][0]
    assert all(p[1] <= 0 and p[2] <= 0 for p in pos)
    assert arc_positions(0.0, radii)[0] == (0.0, 0.0, 0.0)
    assert arc_positions(1.0, radii)[-1] == (0.0, 0.0, 0.0)
    assert arc_positions(0.4, radii)[-1][0] > 2.0
    assert arc_positions(0.8, radii)[-1][0] < \
        arc_positions(0.6, radii)[-1][0]


def test_arc_neighbour_stands_beside_not_over_active():
    # Planets hook frame: Pluto drawn r 3.04 beside Ceres r 1.5.
    # Compressed spacing put Pluto's centre at x 1.41 and its disc
    # swallowed Ceres and filled the frame in preview.
    radii = [1.5, 3.04, 4.24]
    pos = arc_positions(0.0, radii)
    assert pos[1][0] >= 0.5 * (radii[0] + radii[1])
    assert pos[1][0] > radii[0]  # neighbour centre clears active disc


def test_cross_dissolve_alpha_18_frames():
    intervals = [(100, 300)]
    assert cross_dissolve_alpha(99, intervals, 18, 1000) == 0.0
    assert 0.0 < cross_dissolve_alpha(100, intervals, 18, 1000) < 0.05
    assert 0.0 < cross_dissolve_alpha(109, intervals, 18, 1000) < 1.0
    assert cross_dissolve_alpha(118, intervals, 18, 1000) == 1.0
    assert 0.0 < cross_dissolve_alpha(300, intervals, 18, 1000) < 0.05
    assert cross_dissolve_alpha(0, [(0, 300)], 18, 1000) == 1.0
    assert cross_dissolve_alpha(999, [(700, 999)], 18, 1000) == 1.0
    for frame in (99, 100, 109, 118, 200, 291, 300):
        assert _dissolve_alpha(frame, intervals, 18, 1000) == \
            cross_dissolve_alpha(frame, intervals, 18, 1000)


def test_arc_intervals_adjacent_windows():
    names = [f"R{i}" for i in range(12)]
    radii = [1.5 + 0.8 * i for i in range(12)]
    home = [i == 5 for i in range(12)]
    intervals = scale_journey_rung_intervals(
        names, radii, home, "planets", 1620, staging="side_by_side_arc")
    assert intervals[0][0][0] == 0
    assert intervals[0][0][1] < 1620 // 4
    assert intervals[5][0][1] < 1619
    assert intervals[1][0][0] < intervals[0][0][1]
    assert intervals[-1] == [(int(0.58 * 1620), 1619)]


def test_nebula_geometry_plans_draw_structure():
    shell = nebula_geometry("planetary_nebula_shell", 2.0)
    assert len(shell["shells"]) == 2
    assert len(shell["knots"]) == 90
    crab = nebula_geometry("supernova_remnant_filaments", 2.0)
    assert len(crab["filaments"]) == 64
    assert all(len(f["points"]) == 14 for f in crab["filaments"])
    hii = nebula_geometry("hii_emission_complex", 2.0)
    assert len(hii["shells"]) == 3
    assert len(hii["cluster"]) == 260
    assert len(hii["pillars"]) == 3
    with pytest.raises(ValueError):
        nebula_geometry("bogus", 1.0)


STACK_ROWS = [{"body": b, "fact": "fact text here"} for b in ROWS]


def test_stacked_rows_validate_and_safe_zone():
    assert validate_rows(STACK_ROWS) == []
    bad = [dict(r) for r in STACK_ROWS]
    bad[0], bad[1] = bad[1], bad[0]
    assert validate_rows(bad)
    boxes = row_boxes()
    assert len(boxes) == 9
    for entry in boxes:
        x0, y0, x1, y1 = entry["box"]
        assert x1 <= 890
        assert 180 <= y0 and y1 <= 1540
    centres = static_row_centres()
    assert centres[0] == pytest.approx(323.0)
    assert centres[-1] == pytest.approx(1443.0)


def test_stacked_anchor_lock_and_contrast():
    centres = static_row_centres()
    frame = {"anchors": {b: {"x_px": 260.0, "y_px": c, "r_px": 60.0}
                         for b, c in zip(ROWS, centres)}}
    assert check_anchor_lock([frame], STACK_ROWS) == []
    missing = {"anchors": dict(frame["anchors"])}
    del missing["anchors"]["Mars"]
    assert check_anchor_lock([missing], STACK_ROWS)
    assert row_text_contrast() >= 4.5
    assert highlight_index(0.0, 45.0) == 0
    assert highlight_index(44.9, 45.0) == 8


def test_stacked_render_image():
    centres = static_row_centres()
    anchors = {b: {"x_px": 260.0, "y_px": c, "r_px": 60.0}
               for b, c in zip(ROWS, centres)}
    img = render_stacked_image(STACK_ROWS, anchors, 1.0, 45.0, (1080, 1920))
    assert img.size == (1080, 1920)
    assert img.getchannel("A").getextrema()[1] > 200


def test_vertical_stack_rows_and_truth():
    rows = vertical_solar_stack()
    assert [r["body"] for r in rows] == list(ROWS)
    assert rows[0]["position_units"][2] == 4.0
    assert rows[-1]["position_units"][2] == -4.0
    truth = vertical_stack_truth()
    assert truth["stack_body_count"] == 9
    assert truth["jupiter_diameter_km"] == pytest.approx(139822.0)
    assert truth["venus_sidereal_period_hours"] > 5000
    # Adjacent globes clear the 1.0-unit row step; Saturn's ring
    # outer edge (2.35x radius) stays inside one step too.
    radii = [r["display_radius_units"] for r in rows]
    assert all(a + b < 1.0 for a, b in zip(radii, radii[1:]))
    saturn = rows[[r["body"] for r in rows].index("Saturn")]
    assert 2.35 * saturn["display_radius_units"] < 1.0


PROOFS = ["solar-system-stacked-infographic", "scale-ladder-planets",
          "scale-ladder-moons", "scale-ladder-nebulae",
          "star-types-ladder", "black-holes-bh1-to-ton618",
          "galaxy-sizes-segue2-to-ic1101"]


def test_proof_specs_load_with_arc_staging():
    for slug in PROOFS:
        spec = load_spec(REPO / "films" / slug / "spec.yaml")
        assert spec.slug == slug
        if slug == "solar-system-stacked-infographic":
            assert spec.hud.format == "stacked_infographic_v1"
            assert len(spec.hud.stacked_rows) == 9
        else:
            actor = spec.actors[0]
            assert actor.staging == "side_by_side_arc"
            assert actor.cross_dissolve_frames == 18


def test_bake_stars_range_disputed_arc(tmp_path):
    summary = bake_film(REPO / "films/star-types-ladder/spec.yaml",
                        tmp_path / "out")
    assert summary["stars_first_rung_size"] == {"min": 10.0, "max": 12.0}
    assert summary["stars_last_rung_size"]["min"] == \
        pytest.approx(1900 * 695700.0)
    assert summary["stars_disputed_rungs"] == ["Stephenson 2-18"]
    assert summary["stars_staging"] == "side_by_side_arc"
    ratio = summary["stars_size_ratio_range"]
    assert ratio["min"] < 128_000_000 < ratio["max"]
    pkg = json.loads((tmp_path / "out/scene_package.json").read_text())
    actor = pkg["actors"][0]
    assert actor["disputed"][-1] is True
    assert actor["rung_ranges"][-1]["min"] == 1900


def test_bake_nebulae_morphology_and_stacked(tmp_path):
    summary = bake_film(REPO / "films/scale-ladder-nebulae/spec.yaml",
                        tmp_path / "neb")
    assert summary["nebulae_rung_count"] == 9
    pkg = json.loads((tmp_path / "neb/scene_package.json").read_text())
    morphs = pkg["actors"][0]["morphology"]
    assert morphs[0] == "planetary_nebula_shell"
    assert "supernova_remnant_filaments" in morphs
    assert morphs[-1] == "hii_emission_complex"
    summary = bake_film(
        REPO / "films/solar-system-stacked-infographic/spec.yaml",
        tmp_path / "stack")
    assert summary["stack_body_count"] == 9
    pkg = json.loads((tmp_path / "stack/scene_package.json").read_text())
    actor = pkg["actors"][0]
    assert actor["layout_mode"] == "vertical_solar_stack"
    assert [r["body"] for r in actor["lineup_rows"]] == list(ROWS)


def test_black_hole_ladder_dispatch_never_builds_galaxy():
    # Mac Phase 5 preview: BH rungs built, then fell through to
    # build_galaxy("relativistic_shadow") and crashed the ladder.
    src = (REPO / "blender_kit/scene_runner.py").read_text()
    assert 'if ladder == "black_holes":\n                            pass' in src
