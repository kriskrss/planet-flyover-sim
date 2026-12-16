"""Unit tests for the Pluto and Charon shared saddle bake."""

from __future__ import annotations

import numpy as np
import pytest

from sim_core.pluto_charon import pluto_charon_table
from sim_core.pluto_charon_math import (
    barycentric_distances_km,
    circular_speed_kms,
    mean_density_kg_m3,
    mu_km3_s2,
    period_sec,
    two_body_positions,
)
from sim_core.spec_schema import load_spec

SPEC_PATH = "films/pluto-and-charons-shared-saddle/spec.yaml"


def test_barycenter_split_from_published_inputs() -> None:
    spec = load_spec(SPEC_PATH)
    table = pluto_charon_table(spec)
    # The split balances: each mass times its distance is equal,
    # and the two distances add back to the separation.
    m_p = float(spec.subjects.pluto_charon.pluto_mass_kg)
    m_c = float(spec.subjects.pluto_charon.charon_mass_kg)
    assert m_p * table["d_pluto_km"] == pytest.approx(m_c * table["d_charon_km"], rel=1e-12)
    assert table["d_pluto_km"] + table["d_charon_km"] == pytest.approx(19596.0, abs=1e-9)
    # The point stands 2,126 km from Pluto's centre, 938 km above
    # its surface: outside the body, in open space.
    assert table["d_pluto_km"] == pytest.approx(2126.4, abs=0.1)
    assert table["bary_height_pluto_km"] == pytest.approx(938.1, abs=0.1)
    assert table["d_pluto_km"] > float(spec.subjects.pluto_charon.pluto_radius_km)
    # Charon's own circle is wide: 17,470 km from the point.
    assert table["d_charon_km"] == pytest.approx(17469.6, abs=0.1)


def test_kepler_period_matches_the_published_period() -> None:
    spec = load_spec(SPEC_PATH)
    table = pluto_charon_table(spec)
    # From the published masses and separation alone, Kepler's
    # third law returns the published 6.387-day period.
    assert table["period_days"] == pytest.approx(6.387, abs=0.001)
    mu = mu_km3_s2(1.303e22 + 1.586e21)
    assert table["mu_total_km3_s2"] == pytest.approx(mu, rel=1e-12)
    assert period_sec(19596.0, mu) / 86400.0 == pytest.approx(6.387, abs=0.001)


def test_speeds_and_mass_ratio() -> None:
    spec = load_spec(SPEC_PATH)
    table = pluto_charon_table(spec)
    # Charon carries about an eighth of Pluto's mass.
    assert table["mass_ratio_charon_pluto"] == pytest.approx(0.12172, abs=0.0001)
    assert table["mass_ratio_pluto_charon"] == pytest.approx(8.216, abs=0.001)
    # Pluto creeps at 24 metres per second; Charon moves at 199.
    assert table["pluto_speed_kms"] == pytest.approx(0.02421, abs=0.0001)
    assert table["charon_speed_kms"] == pytest.approx(0.19891, abs=0.0001)
    # The speeds stand in the inverse ratio of the distances, and
    # their sum is the relative orbital speed.
    assert table["charon_speed_kms"] / table["pluto_speed_kms"] == pytest.approx(
        table["d_charon_km"] / table["d_pluto_km"], rel=1e-9
    )
    assert table["pluto_speed_kms"] + table["charon_speed_kms"] == pytest.approx(
        table["relative_speed_kms"], rel=1e-9
    )
    assert table["relative_speed_kms"] == pytest.approx(0.22312, abs=0.0001)


def test_positions_stay_opposite_and_locked() -> None:
    d_p, d_c = barycentric_distances_km(19596.0, 1.303e22, 1.586e21)
    phase = np.linspace(0.0, 4.0 * np.pi, 200)
    pluto, charon = two_body_positions(phase, d_p, d_c)
    # The separation never changes, and the barycenter stays on
    # the line between the bodies at every phase.
    sep = np.linalg.norm(charon - pluto, axis=1)
    assert np.allclose(sep, 19596.0, rtol=0.0, atol=1e-9)
    bary = (1.303e22 * pluto + 1.586e21 * charon) / (1.303e22 + 1.586e21)
    assert np.allclose(bary, 0.0, atol=1e-9)
    # Face lock: the direction from Pluto to Charon turns at the
    # same rate as the pair, so a fixed face on Pluto keeps
    # facing Charon. The angle between the Pluto-to-Charon line
    # and Pluto's own outward saddle direction stays zero.
    to_charon = charon - pluto
    outward = pluto / np.linalg.norm(pluto, axis=1, keepdims=True)
    facing = to_charon / np.linalg.norm(to_charon, axis=1, keepdims=True)
    assert np.allclose(np.sum(facing * -outward, axis=1), 1.0, atol=1e-12)


def test_densities_from_published_mass_and_radius() -> None:
    spec = load_spec(SPEC_PATH)
    table = pluto_charon_table(spec)
    assert table["pluto_density_kg_m3"] == pytest.approx(1853.9, abs=0.5)
    assert table["charon_density_kg_m3"] == pytest.approx(1701.4, abs=0.5)
    assert mean_density_kg_m3(1.303e22, 1188.3) == pytest.approx(1853.9, abs=0.5)


def test_drawn_sizes_keep_the_true_ratios() -> None:
    spec = load_spec(SPEC_PATH)
    table = pluto_charon_table(spec)
    k = float(spec.subjects.pluto_charon.display_units_per_km)
    # One shared scale: separation drawn at 9.0 units, and every
    # drawn size is the true size times that one factor.
    assert table["separation_units"] == pytest.approx(9.0, abs=1e-9)
    assert table["pluto_radius_units"] == pytest.approx(1188.3 * k)
    assert table["charon_radius_units"] == pytest.approx(606.0 * k)
    assert table["pluto_radius_units"] / table["charon_radius_units"] == pytest.approx(
        1188.3 / 606.0, rel=1e-9
    )
    # The saddle sits outside Pluto's drawn disc, with clear
    # space between the disc edge and the point.
    assert table["d_pluto_units"] > table["pluto_radius_units"]
    assert table["d_pluto_units"] - table["pluto_radius_units"] == pytest.approx(
        938.1 * k, abs=0.001
    )
    # Circular speed helper agrees with the table.
    assert circular_speed_kms(2126.4, 6.387 * 86400.0) == pytest.approx(0.02421, abs=0.0001)
