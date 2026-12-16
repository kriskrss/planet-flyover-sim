"""Review findings 2 and 3: cosmic scale honesty and scale-map dispatch."""

import numpy as np
import pytest

from blender_kit.cosmic_builders import (
    MIN_GALAXY_DIAMETER_SCENE,
    local_group_diameter_scene,
    local_group_distance_scene,
    local_group_members,
)
from blender_kit.cosmic_data import disclosure_text
from sim_core.composable_bake import _map_positions
from sim_core.spec_schema import load_spec

FERMI_SPEC = "films/our-cosmic-address-fermi-bubbles/spec.yaml"
EARTH_SPEC = "films/earth-in-the-cosmic-web/spec.yaml"


def _cosmic_radii(spec_path):
    spec = load_spec(spec_path)
    return {
        a.structure: a.scene_radius
        for a in spec.actors
        if a.kind == "cosmic_structure"
    }


def test_cosmic_radii_nest_monotonically():
    radii = _cosmic_radii(FERMI_SPEC)
    assert radii["heliosphere_shell"] < radii["galactic_structure"]
    assert radii["galactic_structure"] < radii["local_group_field"]
    earth = _cosmic_radii(EARTH_SPEC)
    assert earth["local_group_field"] < earth["cosmic_web_filament"]


def test_fermi_and_erosita_spans_keep_true_ratio_to_milky_way():
    radii = _cosmic_radii(FERMI_SPEC)
    mw_diameter = local_group_diameter_scene(radii["local_group_field"], 100_000.0)
    fermi_span = 2.0 * radii["galactic_structure"]
    erosita_span = 2.0 * radii["galactic_structure"] * 1.8
    # True ratios: 50,000/100,000 and 90,000/100,000.
    assert fermi_span / mw_diameter == pytest.approx(0.5, abs=0.01)
    assert erosita_span / mw_diameter == pytest.approx(0.9, abs=0.01)


def test_local_group_members_exclude_nearby_groups():
    names = [g["name"] for g in local_group_members()]
    assert "M31" in names and "M33" in names and "Milky Way" in names
    for outsider in ("Centaurus A", "M81", "M87"):
        assert outsider not in names
    assert all(
        g["distance_ly"] <= 5_000_000.0 for g in local_group_members()
    )


def test_segue2_not_inflated_by_diameter_floor():
    segue = local_group_diameter_scene(11.0, 220.0)
    mw = local_group_diameter_scene(11.0, 100_000.0)
    assert segue > MIN_GALAXY_DIAMETER_SCENE
    assert segue / mw == pytest.approx(220.0 / 100_000.0, rel=1e-9)
    # M31 sits at the declared field radius.
    assert local_group_distance_scene(11.0, 2_540_000.0) == pytest.approx(11.0)


def test_disclosures_are_honest_about_schematic_parts():
    local = disclosure_text("local_group_field")
    assert "directions on screen are schematic" in local
    assert "enlarged tenfold" in local
    assert "at its catalogue size" not in local
    web = disclosure_text("cosmic_web_filament")
    assert "seeded schematic network, nodes included" in web
    assert "pinned catalogue positions" not in web
    galactic = disclosure_text("galactic_structure")
    assert "eROSITA" in galactic
    assert "published size ratios" in galactic


def test_map_positions_dispatches_cosmic_zoom_and_scale_journey():
    pos = np.array([[[1.0, 0.0, 0.0], [121.0, 0.0, 0.0]]])
    zoomed = _map_positions(
        "cosmic_zoom_v1", pos,
        {"r_ref": 3.0, "log_field_radius_au": 0.3, "alpha": 1.0},
    )
    # Compressed, not raw AU passthrough, and order preserving.
    assert zoomed[0, 0, 0] == pytest.approx(1.447, abs=0.01)
    assert 0.0 < zoomed[0, 0, 0] < zoomed[0, 1, 0] < 121.0
    journey = _map_positions("scale_journey_v1", pos, {"units_per_phys": 2.0})
    assert journey[0, :, 0] == pytest.approx([2.0, 242.0])


def test_map_positions_unknown_scheme_fails_loud():
    pos = np.zeros((1, 1, 3))
    with pytest.raises(ValueError, match="cannot map body positions"):
        _map_positions("bogus_v9", pos, {})
    with pytest.raises(ValueError, match="cannot map body positions"):
        _map_positions("galactic_neighborhood_v1", pos, {})
