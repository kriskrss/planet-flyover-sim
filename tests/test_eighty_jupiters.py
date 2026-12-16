"""Unit tests for the eighty Jupiters constants bake."""

from __future__ import annotations

import math

import pytest

from sim_core.eighty_jupiters import eighty_jupiters_table
from sim_core.eighty_jupiters_math import (
    body_stats,
    burning_limit_mjup,
    star_mass_kg,
    star_radius_km,
)
from sim_core.spec_schema import load_spec

# The published values declared in the film spec: Jupiter from the
# NASA Planetary Fact Sheet, the Sun's mass from the NASA Sun Fact
# Sheet, the star from von Boetticher et al. 2017 (A&A 604, L6),
# and the hydrogen-burning limit from Chabrier et al. 2023.
JUPITER_RADIUS_KM = 69911.0
JUPITER_MASS_KG = 1.8982e27
SUN_MASS_KG = 1.9885e30
STAR_MASS_MJUP = 85.2
STAR_RADIUS_RJUP = 0.84
LIMIT_MSUN = 0.075


def test_jupiter_stats_match_fact_sheet_derivations() -> None:
    stats = body_stats(JUPITER_RADIUS_KM, JUPITER_MASS_KG)
    assert stats["density_kg_m3"] == pytest.approx(1326.0, abs=4.0)
    # Gravity and escape speed are computed at the declared mean
    # radius, 69,911 km. The fact sheet quotes 24.79 m/s2 and
    # 59.5 km/s at the equatorial radius (71,492 km) of the
    # flattened planet; at the mean radius the same mass gives
    # 25.92 m/s2 and 60.2 km/s.
    assert stats["g_ms2"] == pytest.approx(25.92, abs=0.05)
    assert stats["v_esc_kms"] == pytest.approx(60.2, abs=0.2)


def test_star_conversions_from_the_paper() -> None:
    mass_kg = star_mass_kg(STAR_MASS_MJUP, JUPITER_MASS_KG)
    radius_km = star_radius_km(STAR_RADIUS_RJUP, JUPITER_RADIUS_KM)
    assert mass_kg == pytest.approx(1.6173e29, rel=1e-3)
    # The paper's own rounded solar forms: 0.081 Suns, and a radius
    # of about 59,000 km.
    assert mass_kg / SUN_MASS_KG == pytest.approx(0.081, abs=0.001)
    assert radius_km == pytest.approx(58725.0, abs=30.0)


def test_star_is_smaller_but_far_heavier() -> None:
    spec = load_spec("films/eighty-jupiters/spec.yaml")
    table = eighty_jupiters_table(spec)
    star = table["star"]
    assert star["mass_mjup"] == pytest.approx(85.2, abs=0.05)
    assert table["radius_share"] == pytest.approx(0.84, abs=1e-9)
    assert table["radius_share"] < 1.0
    # The star's radius is 11,186 km smaller; across the diameter
    # the gap is twice that.
    assert table["radius_diff_km"] == pytest.approx(11186.0, abs=2.0)
    assert table["diameter_diff_km"] == pytest.approx(22372.0, abs=4.0)


def test_density_contrast_and_surface_gravity() -> None:
    spec = load_spec("films/eighty-jupiters/spec.yaml")
    table = eighty_jupiters_table(spec)
    star = table["star"]
    # The star packs 85 Jupiter masses into 0.84 of the radius, so
    # its mean density runs about 144 times Jupiter's.
    assert star["density_kg_m3"] == pytest.approx(190500.0, abs=1500.0)
    assert table["density_ratio"] == pytest.approx(143.7, abs=1.5)
    # The paper measures log g = 5.50 for the star; the bake's
    # surface gravity from the declared mass and radius lands on
    # the same value.
    log_g_cgs = math.log10(star["g_ms2"] * 100.0)
    assert log_g_cgs == pytest.approx(5.50, abs=0.01)


def test_burning_limit_and_the_star_above_it() -> None:
    limit = burning_limit_mjup(LIMIT_MSUN, SUN_MASS_KG, JUPITER_MASS_KG)
    # Chabrier et al. 2023 quote 0.075 solar masses as 78.5 Jupiter
    # masses; the declared Sun and Jupiter masses give the same.
    assert limit == pytest.approx(78.5, abs=0.3)
    spec = load_spec("films/eighty-jupiters/spec.yaml")
    table = eighty_jupiters_table(spec)
    assert table["burning_limit_mjup"] == pytest.approx(limit, rel=1e-12)
    # The star sits above the limit: it burns hydrogen.
    assert table["star"]["mass_mjup"] > table["burning_limit_mjup"]
    assert table["star_above_limit_mjup"] == pytest.approx(6.6, abs=0.3)


def test_drawn_sizes_keep_the_true_ratio() -> None:
    spec = load_spec("films/eighty-jupiters/spec.yaml")
    table = eighty_jupiters_table(spec)
    jup = table["jupiter"]
    star = table["star"]
    # One shared display factor: the drawn radius ratio is the
    # true radius share, and Jupiter's drawn radius is the
    # declared 3.0 units.
    assert jup["radius_units"] == pytest.approx(3.0)
    assert star["radius_units"] / jup["radius_units"] == pytest.approx(
        table["radius_share"], rel=1e-12
    )
    assert star["radius_units"] == pytest.approx(2.52, abs=1e-9)
