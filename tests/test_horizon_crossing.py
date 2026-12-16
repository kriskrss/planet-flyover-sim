"""Unit tests for the horizon crossing constants bake."""

from __future__ import annotations

import numpy as np
import pytest

from sim_core.horizon_crossing import _star_track, horizon_crossing_table
from sim_core.horizon_crossing_math import (
    circle_points,
    schwarzschild_radius_km,
    tidal_radius_km,
    tidal_stretch,
)
from sim_core.spec_schema import load_spec

SUN_MASS_KG = 1.9885e30
SUN_RADIUS_KM = 695700.0
SGRA_MASS_MSUN = 4.15e6
M87_MASS_MSUN = 6.5e9


def test_schwarzschild_known_values() -> None:
    # One solar mass: the textbook 2.95 km.
    assert schwarzschild_radius_km(SUN_MASS_KG) == pytest.approx(2.953, abs=0.01)
    # Sagittarius A* at 4.15 million Suns: about 12.26 million km.
    sgra = schwarzschild_radius_km(SGRA_MASS_MSUN * SUN_MASS_KG)
    assert sgra == pytest.approx(12_256_500.0, abs=5_000.0)
    # M87* at 6.5 billion Suns: about 19.2 billion km.
    m87 = schwarzschild_radius_km(M87_MASS_MSUN * SUN_MASS_KG)
    assert m87 == pytest.approx(19_197_000_000.0, abs=10_000_000.0)


def test_tidal_radius_known_values() -> None:
    # The same Sun-like star at both holes.
    sgra = tidal_radius_km(
        SUN_RADIUS_KM, SGRA_MASS_MSUN * SUN_MASS_KG, SUN_MASS_KG
    )
    m87 = tidal_radius_km(SUN_RADIUS_KM, M87_MASS_MSUN * SUN_MASS_KG, SUN_MASS_KG)
    assert sgra == pytest.approx(111_800_000.0, abs=400_000.0)
    assert m87 == pytest.approx(1_298_400_000.0, abs=4_000_000.0)


def test_table_ratios_decide_the_outcomes() -> None:
    spec = load_spec("films/crossing-the-horizon-whole/spec.yaml")
    table = horizon_crossing_table(spec)
    sgra = table["by_name"]["Sagittarius A*"]
    m87 = table["by_name"]["M87*"]
    # At Sagittarius A* the disruption radius sits far outside the
    # horizon: the star breaks in the open.
    assert sgra["ratio"] == pytest.approx(9.12, abs=0.05)
    assert sgra["ratio"] > 1.0
    # At M87* it sits well inside: the star crosses whole.
    assert m87["ratio"] == pytest.approx(0.0676, abs=0.002)
    assert m87["ratio"] < 1.0
    # The horizons themselves differ by a factor of about 1,566,
    # which is why the film draws each encounter at its own scale.
    assert m87["rs_km"] / sgra["rs_km"] == pytest.approx(1566.0, abs=5.0)


def test_drawn_geometry_keeps_true_ratios() -> None:
    spec = load_spec("films/crossing-the-horizon-whole/spec.yaml")
    table = horizon_crossing_table(spec)
    for hole in table["holes"]:
        # Inside each encounter the drawn radii keep the true ratio.
        drawn = hole["rt_units"] / hole["rs_units"]
        assert drawn == pytest.approx(hole["ratio"], rel=1e-9)
        # The star is enlarged at both scales, and far more at
        # M87*'s scale, where its true size is a speck.
        assert hole["star_enlargement"] > 1.0
    sgra = table["by_name"]["Sagittarius A*"]
    m87 = table["by_name"]["M87*"]
    assert sgra["star_enlargement"] == pytest.approx(9.6, abs=0.3)
    assert m87["star_enlargement"] > 100.0 * sgra["star_enlargement"]


def test_tidal_stretch_formula() -> None:
    rt = 111_799_030.0
    # At the disruption radius the drawn stretch is 2.4.
    assert tidal_stretch(rt, rt) == pytest.approx(2.4)
    # Far out it fades toward 1.
    assert tidal_stretch(2.2 * rt, rt) == pytest.approx(
        1.0 + 1.4 / (2.2**3), abs=1e-9
    )
    # At M87*'s horizon the same formula gives no visible stretch:
    # the disruption radius there is 0.0676 of the horizon radius.
    rs_m87 = 19_196_995_604.0
    rt_m87 = 1_298_354_006.0
    assert tidal_stretch(rs_m87, rt_m87) == pytest.approx(1.0004, abs=0.0002)


def test_star_tracks_reach_the_computed_radii() -> None:
    spec = load_spec("films/crossing-the-horizon-whole/spec.yaml")
    table = horizon_crossing_table(spec)
    sgra = table["by_name"]["Sagittarius A*"]
    m87 = table["by_name"]["M87*"]
    fps = 30.0
    t_sec = np.arange(900, dtype=np.float64) / fps
    ones = np.ones(900)
    star1 = _star_track(
        t_sec,
        sgra["centre_units"],
        2.2 * sgra["rt_units"],
        sgra["rt_units"],
        130.0,
        96.0,
        0.0,
        8.0,
        2.2,
        1.3,
        sgra["km_per_unit"],
        sgra["rt_km"],
        0.30,
        ones,
    )
    dis_frame = int(round(8.0 * fps))
    # At the disruption second the star's centre stands on the
    # computed disruption radius, stretched by the full factor.
    assert star1["r_units"][dis_frame] == pytest.approx(sgra["rt_units"])
    assert star1["stretch"][dis_frame] == pytest.approx(2.4)
    star2 = _star_track(
        t_sec,
        m87["centre_units"],
        2.6 * m87["rs_units"],
        m87["rs_units"],
        125.0,
        101.0,
        15.5,
        24.0,
        2.0,
        1.2,
        m87["km_per_unit"],
        m87["rt_km"],
        0.30,
        ones,
    )
    cross_frame = int(round(24.0 * fps))
    # At the crossing second the second star stands on the horizon
    # radius, whole: its stretch is still 1.0004.
    assert star2["r_units"][cross_frame] == pytest.approx(m87["rs_units"])
    assert star2["stretch"][cross_frame] < 1.001


def test_circle_points_geometry() -> None:
    for plane, zero_axis in (("xy", 2), ("xz", 1), ("yz", 0)):
        pts = circle_points(3.25, plane, n=129)
        assert pts.shape == (129, 3)
        radii = np.linalg.norm(pts, axis=1)
        assert radii == pytest.approx(np.full(129, 3.25))
        assert pts[:, zero_axis] == pytest.approx(np.zeros(129))
        assert pts[0] == pytest.approx(pts[-1])
