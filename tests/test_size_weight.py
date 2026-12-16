"""Unit tests for the size-and-weight constants bake."""

from __future__ import annotations

import numpy as np
import pytest

from sim_core.size_weight import size_weight_table
from sim_core.size_weight_math import body_stats, funnel_z, well_ramp
from sim_core.spec_schema import load_spec

# The published values declared in the film spec (NASA planetary
# fact sheet for Mercury; NASA/JPL satellite fact sheets for
# Ganymede and Titan).
MERCURY = {"radius_km": 2439.7, "mass_kg": 3.301e23}
GANYMEDE = {"radius_km": 2634.1, "mass_kg": 1.4819e23}
TITAN = {"radius_km": 2574.7, "mass_kg": 1.3452e23}


def test_mercury_stats_match_fact_sheet_derivations() -> None:
    stats = body_stats(MERCURY["radius_km"], MERCURY["mass_kg"])
    assert stats["g_ms2"] == pytest.approx(3.70, abs=0.01)
    assert stats["density_kg_m3"] == pytest.approx(5426.0, abs=6.0)
    assert stats["v_esc_kms"] == pytest.approx(4.25, abs=0.01)


def test_moon_stats_match_fact_sheet_derivations() -> None:
    gan = body_stats(GANYMEDE["radius_km"], GANYMEDE["mass_kg"])
    tit = body_stats(TITAN["radius_km"], TITAN["mass_kg"])
    assert gan["g_ms2"] == pytest.approx(1.43, abs=0.01)
    assert tit["g_ms2"] == pytest.approx(1.35, abs=0.01)
    assert gan["density_kg_m3"] == pytest.approx(1936.0, abs=6.0)
    assert tit["density_kg_m3"] == pytest.approx(1881.0, abs=6.0)
    assert gan["v_esc_kms"] == pytest.approx(2.74, abs=0.01)
    assert tit["v_esc_kms"] == pytest.approx(2.64, abs=0.01)


def test_table_ratios_and_well_depths() -> None:
    spec = load_spec("films/bigger-than-a-planet/spec.yaml")
    rows = {row["name"]: row for row in size_weight_table(spec)}
    # Both moons are wider than Mercury; neither has half its mass.
    assert rows["Ganymede"]["width_ratio"] == pytest.approx(1.0797, abs=1e-3)
    assert rows["Titan"]["width_ratio"] == pytest.approx(1.0553, abs=1e-3)
    assert rows["Ganymede"]["mass_ratio"] == pytest.approx(0.4489, abs=1e-3)
    assert rows["Titan"]["mass_ratio"] == pytest.approx(0.4075, abs=1e-3)
    # Well depth is surface gravity at 1 unit per m/s^2, so the
    # smaller planet's well is more than 2.5 times deeper than
    # either wider moon's.
    assert rows["Mercury"]["depth_units"] == pytest.approx(3.70, abs=0.01)
    assert rows["Mercury"]["depth_units"] > 2.5 * rows["Ganymede"]["depth_units"]
    assert rows["Mercury"]["depth_units"] > 2.5 * rows["Titan"]["depth_units"]
    # Drawn radii keep the true relative sizes under one factor.
    assert rows["Ganymede"]["radius_units"] / rows["Mercury"]["radius_units"] == (
        pytest.approx(1.0797, abs=1e-3)
    )


def test_funnel_profile_endpoints_and_shape() -> None:
    depth, eps, rim = 3.70, 1.6, 4.0
    assert funnel_z(0.0, depth, eps, rim) == pytest.approx(-depth)
    assert funnel_z(rim, depth, eps, rim) == pytest.approx(0.0, abs=1e-9)
    # At r = eps the untapered Plummer profile is at depth/sqrt(2);
    # eps sits inside the taper start, so the taper is still 1.
    assert funnel_z(eps, depth, eps, rim) == pytest.approx(-depth / np.sqrt(2.0))
    rs = np.linspace(0.0, rim, 41)
    zs = funnel_z(rs, depth, eps, rim)
    assert np.all(np.diff(zs) >= -1e-12)  # rises monotonically to the sheet
    assert np.all(zs <= 0.0)


def test_well_ramp_smoothstep() -> None:
    t = np.array([0.0, 6.9, 7.0, 10.0, 13.0, 20.0, 30.0])
    ramp = well_ramp(t, 7.0, 13.0)
    assert ramp[0] == 0.0 and ramp[2] == 0.0
    assert ramp[3] == pytest.approx(0.5)
    assert ramp[4] == 1.0 and ramp[-1] == 1.0
    assert np.all(np.diff(ramp) >= 0.0)
