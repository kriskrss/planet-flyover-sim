"""Unit tests for the Hill spheres constants bake."""

from __future__ import annotations

import numpy as np
import pytest

from sim_core.hill_spheres import hill_spheres_table
from sim_core.hill_spheres_math import circle_points, hill_radius_km, hill_share
from sim_core.spec_schema import load_spec

SUN_MASS = 1.9885e30
AU_KM = 149597870.7


def test_hill_radius_known_planets() -> None:
    # The published Hill radii, computed from the fact-sheet masses
    # and distances: Mercury about 220,000 km, Venus about
    # 1,010,000 km, Earth about 1,500,000 km.
    mercury = hill_radius_km(0.387 * AU_KM, 3.301e23, SUN_MASS)
    venus = hill_radius_km(0.723 * AU_KM, 4.867e24, SUN_MASS)
    earth = hill_radius_km(1.000 * AU_KM, 5.972e24, SUN_MASS)
    assert mercury == pytest.approx(220_600.0, abs=1_500.0)
    assert venus == pytest.approx(1_010_600.0, abs=2_500.0)
    assert earth == pytest.approx(1_496_500.0, abs=3_000.0)


def test_table_hill_radii_and_stable_zones() -> None:
    spec = load_spec("films/why-venus-has-no-moon/spec.yaml")
    table = hill_spheres_table(spec)
    rows = table["by_name"]
    assert rows["Mercury"]["hill_radius_km"] == pytest.approx(220_600.0, abs=1_500.0)
    assert rows["Venus"]["hill_radius_km"] == pytest.approx(1_010_600.0, abs=2_500.0)
    assert rows["Earth"]["hill_radius_km"] == pytest.approx(1_496_500.0, abs=3_000.0)
    # Pluto's sphere comes from the whole system's mass and is the
    # widest of the four by a large factor.
    assert rows["Pluto"]["hill_radius_km"] == pytest.approx(7_962_000.0, abs=25_000.0)
    assert rows["Pluto"]["hill_radius_km"] > 5.0 * rows["Earth"]["hill_radius_km"]
    # The stable zone drawn is one half of each Hill radius.
    for row in table["planets"]:
        assert row["stable_radius_km"] == pytest.approx(0.5 * row["hill_radius_km"])


def test_pluto_system_mass_and_alone_figure() -> None:
    spec = load_spec("films/why-venus-has-no-moon/spec.yaml")
    table = hill_spheres_table(spec)
    # The system mass is Pluto and Charon together, the values
    # film 16 declared.
    assert table["pluto_system_mass_kg"] == pytest.approx(1.303e22 + 1.586e21)
    # Pluto alone would give a smaller sphere; the bake records it
    # so SCRIPT.md can state the choice.
    assert table["pluto_hill_alone_km"] == pytest.approx(7_663_000.0, abs=20_000.0)
    assert table["pluto_hill_alone_km"] < table["by_name"]["Pluto"]["hill_radius_km"]


def test_moon_shares() -> None:
    spec = load_spec("films/why-venus-has-no-moon/spec.yaml")
    table = hill_spheres_table(spec)
    # Earth's Moon sits at about a quarter of Earth's sphere.
    assert table["moon_share"] == pytest.approx(0.2569, abs=0.0015)
    moons = {m["name"]: m for m in table["moons"]}
    # Hydra, Pluto's outermost moon, sits at about one percent.
    assert moons["Hydra"]["share"] == pytest.approx(0.00813, abs=0.00025)
    # Every Pluto moon sits far inside the stable zone's edge.
    for moon in table["moons"]:
        assert moon["share"] < 0.02
    assert hill_share(384_400.0, 1_496_500.0) == pytest.approx(0.2569, abs=0.0015)


def test_pair_split_matches_film_16() -> None:
    spec = load_spec("films/why-venus-has-no-moon/spec.yaml")
    table = hill_spheres_table(spec)
    # The same split film 16 baked: the barycenter stands 2,126 km
    # from Pluto's centre and Charon circles it at 17,470 km.
    assert table["d_pluto_km"] == pytest.approx(2_126.4, abs=1.0)
    assert table["d_charon_km"] == pytest.approx(17_469.6, abs=1.0)


def test_drawn_geometry_keeps_true_ratios() -> None:
    spec = load_spec("films/why-venus-has-no-moon/spec.yaml")
    table = hill_spheres_table(spec)
    rows = table["by_name"]
    # One shared sphere scale: the drawn ratio is the true ratio.
    drawn = rows["Venus"]["hill_radius_units"] / rows["Pluto"]["hill_radius_units"]
    true = rows["Venus"]["hill_radius_km"] / rows["Pluto"]["hill_radius_km"]
    assert drawn == pytest.approx(true, rel=1e-9)
    assert rows["Pluto"]["hill_radius_units"] == pytest.approx(9.00, abs=0.01)
    # The moon rings keep the true distance ratios.
    moons = {m["name"]: m for m in table["moons"]}
    ring_ratio = moons["Hydra"]["ring_units"] / moons["Styx"]["ring_units"]
    assert ring_ratio == pytest.approx(64_738.0 / 42_656.0, rel=1e-9)
    # Pluto and Charon stand on opposite sides of the barycenter.
    charon_pos = moons["Charon"]["pos_units"]
    pluto_pos = table["pluto_pos_units"]
    assert float(np.dot(charon_pos, pluto_pos)) < 0.0


def test_circle_points_geometry() -> None:
    for plane, zero_axis in (("xy", 2), ("xz", 1), ("yz", 0)):
        pts = circle_points(3.25, plane, n=129)
        assert pts.shape == (129, 3)
        radii = np.linalg.norm(pts, axis=1)
        assert radii == pytest.approx(np.full(129, 3.25))
        assert pts[:, zero_axis] == pytest.approx(np.zeros(129))
        # The circle closes on itself.
        assert pts[0] == pytest.approx(pts[-1])
