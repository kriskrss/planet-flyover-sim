"""Unit tests for the rogue well constants bake."""

from __future__ import annotations

import pytest

from sim_core import gravity_sheet as gs
from sim_core.rogue_well import rogue_well_table
from sim_core.rogue_well_math import (
    body_stats,
    ladder_depth,
    orbit_escape_speed_km_s,
    planet_mass_kg,
    planet_radius_km,
    star_pull_ms2,
)
from sim_core.spec_schema import load_spec

# The published values declared in the film spec: Jupiter and
# the Sun from the NASA Planetary and Sun Fact Sheets, the
# planet PSO J318.5-22 from Liu et al. 2013 (ApJ 777, L20) at
# the Beta Pictoris age the paper adopts, and the Moon rung of
# the-well-ladder as the depth scale's reference.
JUPITER_RADIUS_KM = 69911.0
JUPITER_MASS_KG = 1.8982e27
SUN_RADIUS_KM = 695700.0
SUN_MASS_KG = 1.9885e30
PLANET_MASS_MJUP = 6.5
PLANET_RADIUS_RJUP = 1.53
MOON_MASS_MSUN = 3.694e-8
MOON_RADIUS_KM = 1737.0
AU_KM = 149597870.7


def test_planet_conversions_from_the_paper() -> None:
    mass_kg = planet_mass_kg(PLANET_MASS_MJUP, JUPITER_MASS_KG)
    radius_km = planet_radius_km(PLANET_RADIUS_RJUP, JUPITER_RADIUS_KM)
    assert mass_kg == pytest.approx(1.23383e28, rel=1e-5)
    assert radius_km == pytest.approx(106963.83, abs=0.01)
    # In Suns the planet is a small fraction of one percent.
    assert mass_kg / SUN_MASS_KG == pytest.approx(0.00620, abs=0.00001)


def test_planet_stats_match_the_papers_gravity() -> None:
    stats = body_stats(
        planet_radius_km(PLANET_RADIUS_RJUP, JUPITER_RADIUS_KM),
        planet_mass_kg(PLANET_MASS_MJUP, JUPITER_MASS_KG),
    )
    assert stats["density_kg_m3"] == pytest.approx(2406.9, abs=6.0)
    assert stats["g_ms2"] == pytest.approx(71.98, abs=0.05)
    assert stats["v_esc_kms"] == pytest.approx(124.09, abs=0.15)
    # Liu et al. 2013 give log g = 3.86 (-0.08, +0.10) from
    # their evolutionary models at the same mass and radius;
    # the bake's surface gravity from the declared values lands
    # on the same figure.
    import math

    log_g_cgs = math.log10(stats["g_ms2"] * 100.0)
    assert log_g_cgs == pytest.approx(3.86, abs=0.02)


def test_ladder_scale_reference_and_map_agreement() -> None:
    v_ref = gs.ladder_reference_v_esc(
        [
            {
                "name": "Moon",
                "mass_msun": MOON_MASS_MSUN,
                "radius_km": MOON_RADIUS_KM,
                "kind": "body",
            }
        ]
    )
    assert v_ref == pytest.approx(2.376, abs=0.001)
    # The Moon, the reference rung, lands at about 0.5 units.
    assert gs.ladder_display_depth(v_ref, v_ref) == pytest.approx(0.50, abs=0.01)
    # The pure math module's map is the gravity sheet module's
    # map, checked across the film's speed range.
    for v in (2.376, 42.12, 124.09, 617.69, 299792.458):
        assert ladder_depth(v, v_ref) == pytest.approx(
            gs.ladder_display_depth(v, v_ref), rel=1e-12
        )
    # A black hole (v_esc = c) lands on the 17-unit cap.
    assert ladder_depth(299792.458, v_ref) == pytest.approx(17.0, abs=1e-9)


def test_well_depths_on_the_ladder_scale() -> None:
    spec = load_spec("films/a-well-with-no-sun/spec.yaml")
    table = rogue_well_table(spec)
    planet = table["planet"]
    sun = table["sun"]
    assert planet["depth_units"] == pytest.approx(5.73, abs=0.02)
    assert sun["depth_units"] == pytest.approx(8.05, abs=0.02)
    # The star's well runs deeper, and both wells sit far below
    # the cap a black hole reaches.
    assert sun["depth_units"] > planet["depth_units"]
    assert planet["depth_units"] < table["depth_cap"]
    # The ladder film's own Sun rung, from its declared inputs
    # (1.0 solar mass on the gravity sheet constant, 696,000 km),
    # reads the same depth: the two films share one scale.
    v_ref = table["v_ref_km_s"]
    ladder_sun_v = gs.escape_velocity_km_s(1.0, 696000.0)
    assert gs.ladder_display_depth(ladder_sun_v, v_ref) == pytest.approx(
        sun["depth_units"], abs=0.01
    )


def test_contrast_at_one_au() -> None:
    v_orbit = orbit_escape_speed_km_s(SUN_MASS_KG, AU_KM)
    pull = star_pull_ms2(SUN_MASS_KG, AU_KM)
    assert v_orbit == pytest.approx(42.12, abs=0.05)
    assert pull * 1000.0 == pytest.approx(5.93, abs=0.02)
    spec = load_spec("films/a-well-with-no-sun/spec.yaml")
    table = rogue_well_table(spec)
    # The sheet at 1 AU sits sunk 4.16 units on the ladder
    # scale: deep inside the Sun's 8.05 well, and far below the
    # flat zero of the rogue sheet.
    assert table["sink_depth_units"] == pytest.approx(4.16, abs=0.02)
    assert 0.0 < table["sink_depth_units"] < table["sun"]["depth_units"]
    assert table["star_pull_mms2"] == pytest.approx(5.93, abs=0.02)


def test_drawn_sizes_follow_the_ladder_power_map() -> None:
    spec = load_spec("films/a-well-with-no-sun/spec.yaml")
    table = rogue_well_table(spec)
    planet = table["planet"]
    sun = table["sun"]
    assert planet["radius_units"] == pytest.approx(
        gs.ladder_display_radius(planet["radius_km"]), rel=1e-12
    )
    assert sun["radius_units"] == pytest.approx(
        gs.ladder_display_radius(sun["radius_km"]), rel=1e-12
    )
    assert planet["radius_units"] == pytest.approx(0.447, abs=0.001)
    assert sun["radius_units"] == pytest.approx(0.675, abs=0.001)


def test_wells_and_seats() -> None:
    spec = load_spec("films/a-well-with-no-sun/spec.yaml")
    table = rogue_well_table(spec)
    planet = table["planet"]
    sun = table["sun"]
    # Each funnel's centre depth is its ladder depth: W = depth
    # times eps under the sheet line's Plummer profile.
    assert table["sun_well"]["W"] == pytest.approx(
        sun["depth_units"] * table["sun_well"]["eps"], rel=1e-12
    )
    assert table["planet_well_rogue"]["W"] == pytest.approx(
        planet["depth_units"] * table["planet_well_rogue"]["eps"], rel=1e-12
    )
    assert table["planet_well_rogue"]["x"] == pytest.approx(66.0)
    # The rogue planet seats at the bottom of its own well on
    # the flat sheet: centre = -depth + seat lift.
    rogue_z = float(table["planet_rogue_seat_xyz"][2])
    expect = -planet["depth_units"] + 0.92 * planet["radius_units"]
    assert rogue_z == pytest.approx(expect, abs=0.01)
    # Bound, the same seat sits lower by more than a unit: the
    # Sun's well has sunk the sheet under it.
    bound_z = float(table["planet_bound_seat_xyz"][2])
    assert bound_z < rogue_z - 1.0
