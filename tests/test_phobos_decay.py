"""Unit tests for the Phobos decay bake."""

from __future__ import annotations

import numpy as np
import pytest

from sim_core.phobos_decay import phobos_decay_table
from sim_core.phobos_decay_math import (
    crossing_time_yr,
    mu_km3_s2,
    orbital_speed_kms,
    period_sec,
    radius_at_time_km,
    roche_limit_km,
    synchronous_orbit_km,
    window_u,
)
from sim_core.spec_schema import load_spec

SPEC_PATH = "films/the-moon-that-is-falling-in/spec.yaml"


def test_today_values_from_published_inputs() -> None:
    spec = load_spec(SPEC_PATH)
    table = phobos_decay_table(spec)
    # Mars's gravitational parameter from its published mass.
    assert table["mu_km3_s2"] == pytest.approx(42829.65, abs=0.5)
    # Phobos today: 9,376 km out, about 6,000 km above the surface,
    # one turn in about 7 hours 39 minutes at about 2.14 km/s.
    assert table["altitude_now_km"] == pytest.approx(5986.5, abs=0.1)
    assert table["period_now_hr"] == pytest.approx(7.6565, abs=0.001)
    assert table["speed_now_kms"] == pytest.approx(2.137, abs=0.002)
    # It circles faster than Mars turns: the synchronous orbit sits
    # far outside Phobos's orbit, which is why the tide drags it in.
    assert table["sync_orbit_km"] == pytest.approx(20427.9, abs=1.0)
    assert table["a0_km"] < table["sync_orbit_km"]


def test_roche_limits_from_the_two_densities() -> None:
    spec = load_spec(SPEC_PATH)
    table = phobos_decay_table(spec)
    # Rigid limit from the published densities: 5,466 km from the
    # centre, 1.61 Mars radii, about 2,077 km above the surface.
    assert table["roche_rigid_km"] == pytest.approx(5466.0, abs=0.5)
    assert table["roche_alt_km"] == pytest.approx(2076.5, abs=0.5)
    assert table["roche_rigid_km"] / 3389.5 == pytest.approx(1.6126, abs=0.001)
    # The fluid limit sits outside today's orbit: Phobos is already
    # inside it and holds together because it is a rigid body.
    assert table["roche_fluid_km"] == pytest.approx(10585.0, abs=1.0)
    assert table["roche_fluid_km"] > table["a0_km"] > table["roche_rigid_km"]
    # The two limits differ by the textbook factor ratio alone.
    rigid = roche_limit_km(3389.5, 3933.0, 1876.0, 1.26)
    fluid = roche_limit_km(3389.5, 3933.0, 1876.0, 2.44)
    assert fluid / rigid == pytest.approx(2.44 / 1.26, abs=1e-9)


def test_decay_model_and_crossing_time() -> None:
    spec = load_spec(SPEC_PATH)
    table = phobos_decay_table(spec)
    a0 = table["a0_km"]
    v0 = table["v0_km_yr"]
    roche = table["roche_rigid_km"]
    # The model starts at today's radius and falls monotonically.
    t = np.linspace(0.0, table["crossing_time_yr"], 500)
    a = radius_at_time_km(t, a0, v0)
    assert a[0] == pytest.approx(a0)
    assert np.all(np.diff(a) < 0.0)
    # At the crossing time the model stands on the Roche limit.
    assert a[-1] == pytest.approx(roche, abs=0.5)
    # The crossing falls about 77.7 million years out under this
    # model, outside the published 30 to 50 million year range.
    assert table["crossing_myr"] == pytest.approx(77.73, abs=0.02)
    assert table["crossing_myr"] > 50.0
    # A constant drift would take far longer; the model's steepening
    # is what brings the crossing in.
    t_const = (a0 - roche) / v0
    assert t_const > 2.5 * table["crossing_time_yr"]
    # The period shortens as it falls: 7.66 hours to 3.41 hours.
    assert table["period_roche_hr"] == pytest.approx(3.408, abs=0.002)
    assert table["speed_roche_kms"] == pytest.approx(2.799, abs=0.002)


def test_crossing_time_round_trip() -> None:
    a0, v0 = 9376.0, 1.8e-5
    for target in (8000.0, 6500.0, 5466.0):
        t = crossing_time_yr(a0, v0, target)
        back = float(radius_at_time_km(np.asarray(t), a0, v0))
        assert back == pytest.approx(target, abs=0.5)
    # Kepler checks against the same constants the bake uses.
    mu = mu_km3_s2(6.4171e23)
    assert period_sec(9376.0, mu) / 3600.0 == pytest.approx(7.6565, abs=0.001)
    assert orbital_speed_kms(9376.0, mu) == pytest.approx(2.137, abs=0.002)
    sync = synchronous_orbit_km(mu, 24.6229 * 3600.0)
    assert period_sec(sync, mu) == pytest.approx(24.6229 * 3600.0, abs=1.0)


def test_drawn_sizes_and_enlargement() -> None:
    spec = load_spec(SPEC_PATH)
    table = phobos_decay_table(spec)
    k = float(spec.subjects.phobos_decay.display_units_per_km)
    # Mars and the orbit keep their true relative sizes.
    assert table["mars_radius_units"] == pytest.approx(3389.5 * k)
    assert table["orbit_radius_units"] == pytest.approx(9376.0 * k)
    assert table["orbit_radius_units"] / table["mars_radius_units"] == (
        pytest.approx(9376.0 / 3389.5, abs=1e-9)
    )
    assert table["roche_radius_units"] == pytest.approx(5466.0 * k, abs=0.001)
    # Phobos is drawn enlarged about 29 times, and the bake says so.
    assert table["phobos_enlargement"] == pytest.approx(28.94, abs=0.05)


def test_windows() -> None:
    t = np.array([0.0, 24.0, 26.25, 28.5, 30.0])
    u = window_u(t, 24.0, 28.5)
    assert u[0] == 0.0 and u[1] == 0.0
    assert u[2] == pytest.approx(0.5)
    assert u[3] == 1.0 and u[4] == 1.0
    assert np.all(np.diff(u) >= 0.0)
