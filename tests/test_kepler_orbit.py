"""Unit tests for the Kepler propagation and S2 orbit statistics."""

from __future__ import annotations

import numpy as np

from sim_core.kepler_orbit import kepler_stats, propagate_kepler

S2 = dict(
    semi_major_au=970.0,
    eccentricity=0.885,
    period_yr=16.05,
    central_mass_msun=4.15e6,
)
TWO_PI = 2.0 * np.pi


def _dense(years: float = 32.10, step_days: float = 0.5, **elements) -> dict:
    n = int(round(years * 365.25 / step_days)) + 1
    t = np.arange(n) * (step_days / 365.25)
    return propagate_kepler(t_yr=t, **elements)


def test_circular_orbit_stays_on_its_circle() -> None:
    dense = _dense(
        years=3.0,
        semi_major_au=1.0,
        eccentricity=0.0,
        period_yr=1.0,
        central_mass_msun=1.0,
    )
    np.testing.assert_allclose(dense["r_au"], 1.0, atol=1e-10)
    # One year at 1 AU around one solar mass: 29.78 km/s everywhere.
    assert np.all(np.abs(dense["speed_kms"] - 29.78) < 0.01)


def test_s2_extremes_match_the_elements() -> None:
    dense = _dense(**S2)
    stats = kepler_stats(dense, **S2)
    # a(1-e) = 111.55 AU and a(1+e) = 1828.5 AU.
    assert abs(stats["pericenter_au"] - 111.55) < 0.5
    assert abs(stats["apocenter_au"] - 1828.5) < 0.5
    # The film starts at apocenter.
    assert abs(float(dense["r_au"][0]) - 1828.5) < 0.5


def test_s2_period_measured_from_pericenter_passages() -> None:
    dense = _dense(**S2)
    stats = kepler_stats(dense, **S2)
    assert abs(stats["period_yr_measured"] - 16.05) < 0.01
    assert len(stats["pericenter_passage_times_yr"]) == 2


def test_s2_peak_speed_and_light_share() -> None:
    dense = _dense(**S2)
    stats = kepler_stats(dense, **S2)
    # Vis-viva at 111.55 AU with 4.15 million solar masses.
    assert abs(stats["peak_speed_kms"] - 7888.0) < 25.0
    assert abs(stats["peak_speed_pct_c"] - 2.63) < 0.02
    # The slowest point is apocenter, a few hundred km/s.
    assert float(np.min(dense["speed_kms"])) < 600.0


def test_s2_dwell_share_within_twice_pericenter() -> None:
    dense = _dense(**S2)
    stats = kepler_stats(dense, **S2)
    # Kepler's second law: the star races through the inner stretch,
    # so it spends only about 2.5% of the orbit there.
    assert abs(stats["share_within_2x_pct"] - 2.52) < 0.15


def test_sampled_states_conserve_energy_and_angular_momentum() -> None:
    dense = _dense(**S2)
    stats = kepler_stats(dense, **S2)
    assert stats["energy_drift_max"] < 1e-9
    assert stats["angmom_drift_max"] < 1e-9
    # The velocity state is tangent to the path at the apsides:
    # position dot velocity vanishes at the exact pericenter time
    # (half a period after the apocenter start) and at apocenter.
    for t_apsis in (0.0, 0.5 * S2["period_yr"]):
        state = propagate_kepler(t_yr=np.array([t_apsis]), **S2)
        dot = float(np.dot(state["pos_au"][0], state["vel_au_yr"][0]))
        scale = float(
            np.linalg.norm(state["pos_au"][0])
            * np.linalg.norm(state["vel_au_yr"][0])
        )
        assert abs(dot) < 1e-9 * scale


HALLEY = dict(
    semi_major_au=17.834,
    eccentricity=0.967143,
    period_yr=75.32,
    central_mass_msun=1.0,
)


def test_halley_extremes_and_speeds() -> None:
    dense = _dense(years=75.32, **HALLEY)
    stats = kepler_stats(dense, ref_distance_au=30.1, **HALLEY)
    # a(1-e) = 0.586 AU and a(1+e) = 35.08 AU.
    assert abs(stats["pericenter_au"] - 0.586) < 0.01
    assert abs(stats["apocenter_au"] - 35.08) < 0.01
    # Vis-viva around one solar mass: 0.91 km/s at aphelion and
    # 54.6 km/s at perihelion.
    assert abs(stats["apocenter_speed_kms"] - 0.91) < 0.01
    assert abs(stats["peak_speed_kms"] - 54.57) < 0.1
    # A single-orbit span holds one pericenter passage, at half the
    # period, and the measured period doubles that passage time.
    assert len(stats["pericenter_passage_times_yr"]) == 1
    assert abs(stats["period_yr_measured"] - 75.32) < 0.01
    # The film starts at aphelion.
    assert abs(float(dense["r_au"][0]) - 35.08) < 0.01


def test_halley_share_beyond_neptune() -> None:
    dense = _dense(years=75.32, **HALLEY)
    stats = kepler_stats(dense, ref_distance_au=30.1, **HALLEY)
    # Kepler's second law: the comet crawls at the far end, so it
    # spends close to half of each orbit beyond 30 AU.
    assert abs(stats["share_beyond_ref_pct"] - 46.9) < 0.5
