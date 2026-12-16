"""Unit tests for the hyperbolic propagation and visitor statistics."""

from __future__ import annotations

import numpy as np
import pytest

from sim_core.hyperbolic import (
    hyperbolic_stats,
    propagate_hyperbolic,
    window_half_days,
)
from sim_core.spec_schema import HyperbolicVisitorSpec

OUMUAMUA = dict(eccentricity=1.20113, perihelion_au=0.255912)
BORISOV = dict(eccentricity=3.3571, perihelion_au=2.00662)
ATLAS = dict(eccentricity=6.144, perihelion_au=1.3570)
VISITORS = (OUMUAMUA, BORISOV, ATLAS)


def _dense(elements: dict, half_days: float, step_days: float = 0.25) -> dict:
    n_half = int(np.ceil(half_days / step_days))
    t = np.arange(-n_half, n_half + 1) * step_days
    return propagate_hyperbolic(t_days=t, **elements)


def _stats(elements: dict, window_au: float = 7.0) -> dict:
    half = window_half_days(
        elements["eccentricity"], elements["perihelion_au"], window_au
    )
    dense = _dense(elements, half)
    return hyperbolic_stats(dense, **elements)


def test_published_excess_and_peak_speeds() -> None:
    # Element-derived speeds checked against the published values for
    # each visitor: hyperbolic excess speed and perihelion speed.
    cases = [
        (OUMUAMUA, 26.33, 87.7),
        (BORISOV, 32.3, 43.9),
        (ATLAS, 58.0, 68.3),
    ]
    for elements, v_inf_pub, v_peak_pub in cases:
        stats = _stats(elements)
        assert abs(stats["excess_speed_kms"] - v_inf_pub) < 0.35
        assert abs(stats["peak_speed_kms"] - v_peak_pub) < 0.45
        # The peak speed beats the escape speed at the same distance:
        # squared, it is the escape speed squared plus the excess
        # speed squared.
        assert stats["peak_speed_kms"] > stats["escape_speed_perihelion_kms"]
        lhs = stats["peak_speed_kms"] ** 2
        rhs = stats["escape_speed_perihelion_kms"] ** 2 + stats["excess_speed_kms"] ** 2
        assert abs(lhs - rhs) / lhs < 0.01


def test_perihelion_is_the_sampled_minimum() -> None:
    for elements in VISITORS:
        stats = _stats(elements)
        assert abs(stats["perihelion_au"] - elements["perihelion_au"]) < 0.002
        assert abs(stats["perihelion_time_days"]) < 0.5


def test_path_is_open_and_symmetric() -> None:
    for elements in VISITORS:
        half = window_half_days(elements["eccentricity"], elements["perihelion_au"], 7.0)
        dense = _dense(elements, half)
        r = dense["r_au"]
        # The distance is symmetric about perihelion and smallest there.
        mid = len(r) // 2
        assert r[mid] == np.min(r)
        np.testing.assert_allclose(r[:mid], r[:mid:-1], rtol=0, atol=1e-6)
        # At the window edge the speed has fallen close to the excess
        # speed it keeps forever: the path never closes.
        stats = hyperbolic_stats(dense, **elements)
        edge_speed = float(dense["speed_kms"][0])
        assert stats["excess_speed_kms"] < edge_speed
        assert edge_speed < stats["excess_speed_kms"] * 1.35


def test_days_inside_stated_distances() -> None:
    oum = _stats(OUMUAMUA)
    # 'Oumuamua crossed inside Earth's orbit for about two months.
    assert 50.0 < oum["days_inside_1au"] < 75.0
    bor = _stats(BORISOV)
    # Borisov never came inside 1 AU; it spent about 200 days inside 3 AU.
    assert bor["days_inside_1au"] == 0.0
    assert 185.0 < bor["days_inside_3au"] < 220.0
    atl = _stats(ATLAS)
    # ATLAS also stayed outside 1 AU; about 150 days inside 3 AU.
    assert atl["days_inside_1au"] == 0.0
    assert 130.0 < atl["days_inside_3au"] < 170.0


def test_sampled_states_conserve_energy_and_angular_momentum() -> None:
    rot = np.array(
        [[0.36, -0.48, 0.80], [0.80, 0.60, 0.0], [-0.48, 0.64, 0.60]]
    )
    for elements in VISITORS:
        half = window_half_days(elements["eccentricity"], elements["perihelion_au"], 7.0)
        dense = _dense(elements, half)
        ecl = dict(dense)
        ecl["pos_au"] = dense["pos_au"] @ rot.T
        ecl["vel_au_yr"] = dense["vel_au_yr"] @ rot.T
        stats = hyperbolic_stats(ecl, **elements)
        assert stats["energy_drift_max"] < 1e-9
        assert stats["angmom_drift_max"] < 1e-9


def test_elliptical_eccentricity_is_rejected() -> None:
    with pytest.raises(Exception):
        propagate_hyperbolic(eccentricity=0.9, perihelion_au=1.0, t_days=np.array([0.0]))
    with pytest.raises(Exception):
        HyperbolicVisitorSpec(
            name="Test",
            year=2020,
            eccentricity=0.9,
            perihelion_au=1.0,
            inclination_deg=10.0,
            node_deg=20.0,
            arg_peri_deg=30.0,
        )
