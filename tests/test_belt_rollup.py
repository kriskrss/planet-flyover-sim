"""Unit tests for the belt roll-up constants bake."""

from __future__ import annotations

import numpy as np
import pytest

from sim_core.belt_rollup import belt_rollup_table, member_windows
from sim_core.belt_rollup_math import (
    ball_radius_km,
    body_stats,
    shrink_after,
    smoothstep,
    window_u,
)
from sim_core.spec_schema import load_spec

SPEC_PATH = "films/every-asteroid-rolled-into-one/spec.yaml"


def test_percentages_from_published_values() -> None:
    spec = load_spec(SPEC_PATH)
    table = belt_rollup_table(spec)
    # The whole belt is a few percent of the Moon's mass.
    assert 100.0 * table["belt_share_of_moon"] == pytest.approx(4.09, abs=0.01)
    shares = {m["name"]: 100.0 * m["belt_share"] for m in table["members"]}
    # Ceres holds a large share of the belt on its own.
    assert shares["Ceres"] == pytest.approx(31.27, abs=0.01)
    assert shares["Vesta"] == pytest.approx(8.64, abs=0.01)
    assert shares["Pallas"] == pytest.approx(6.80, abs=0.01)
    assert shares["Hygiea"] == pytest.approx(2.77, abs=0.01)
    # The four biggest hold about half; the rest of the belt the rest.
    assert 100.0 * table["top_members_share"] == pytest.approx(49.48, abs=0.02)
    assert 100.0 * table["remainder_share"] == pytest.approx(50.52, abs=0.02)


def test_ball_from_belt_mass_at_ceres_density() -> None:
    spec = load_spec(SPEC_PATH)
    table = belt_rollup_table(spec)
    # Ceres's mean density from its published radius and mass.
    assert table["ball_density_kg_m3"] == pytest.approx(2161.0, abs=2.0)
    assert table["density_reference_name"] == "Ceres"
    # The rolled ball: 692 km in radius, well under half the Moon's width.
    assert table["ball_radius_km"] == pytest.approx(692.0, abs=1.0)
    assert table["ball_diameter_km"] == pytest.approx(1384.1, abs=2.0)
    assert table["ball_width_vs_moon"] == pytest.approx(0.398, abs=0.002)
    # Its gravity is about a quarter of the Moon's.
    assert table["ball_g_ms2"] == pytest.approx(0.418, abs=0.005)
    assert table["ball_v_esc_kms"] == pytest.approx(0.761, abs=0.005)
    moon_g = body_stats(1737.4, 7.342e22)["g_ms2"]
    assert table["ball_g_ms2"] / moon_g == pytest.approx(0.258, abs=0.005)


def test_ball_radius_formula_round_trip() -> None:
    # A sphere rolled at a body's own density returns that body.
    stats = body_stats(469.7, 9.38e20)
    r = ball_radius_km(9.38e20, stats["density_kg_m3"])
    assert r == pytest.approx(469.7, abs=0.5)
    # Doubling the mass at fixed density grows the radius by cbrt(2).
    r2 = ball_radius_km(2.0 * 9.38e20, stats["density_kg_m3"])
    assert r2 / r == pytest.approx(2.0 ** (1.0 / 3.0), abs=1e-6)


def test_drawn_sizes_keep_true_ratios() -> None:
    spec = load_spec(SPEC_PATH)
    table = belt_rollup_table(spec)
    k = float(spec.subjects.belt_rollup.display_units_per_km)
    assert table["moon_radius_units"] == pytest.approx(1737.4 * k)
    assert table["ball_radius_units"] / table["moon_radius_units"] == (
        pytest.approx(table["ball_width_vs_moon"], abs=1e-9)
    )
    ceres = next(m for m in table["members"] if m["name"] == "Ceres")
    assert ceres["radius_units"] == pytest.approx(469.7 * k)


def test_gather_windows_and_ramps() -> None:
    spec = load_spec(SPEC_PATH)
    cfg = spec.subjects.belt_rollup
    # Member windows sit inside the gather span and stagger in order.
    starts = []
    for i in range(len(cfg.members)):
        w0, w1 = member_windows(cfg, i)
        assert cfg.gather_start_sec <= w0 < w1 <= cfg.gather_end_sec
        starts.append(w0)
    assert starts == sorted(starts)
    # Smoothstep and window endpoints.
    t = np.array([0.0, 8.0, 12.75, 17.5, 30.0])
    u = window_u(t, 8.0, 17.5)
    assert u[0] == 0.0 and u[1] == 0.0
    assert u[2] == pytest.approx(0.5)
    assert u[3] == 1.0 and u[4] == 1.0
    assert np.all(np.diff(u) >= 0.0)
    assert smoothstep(-0.5) == 0.0 and smoothstep(1.5) == 1.0
    # Shrink holds at 1 until the start fraction, then reaches 0.
    s = shrink_after(np.array([0.0, 0.5, 0.75, 0.875, 1.0]), 0.75)
    assert s[0] == 1.0 and s[2] == 1.0
    assert s[3] == pytest.approx(0.5)
    assert s[4] == 0.0


def test_member_stats_match_published_derivations() -> None:
    spec = load_spec(SPEC_PATH)
    table = belt_rollup_table(spec)
    by_name = {m["name"]: m for m in table["members"]}
    assert by_name["Ceres"]["g_ms2"] == pytest.approx(0.284, abs=0.002)
    assert by_name["Ceres"]["v_esc_kms"] == pytest.approx(0.516, abs=0.002)
    assert by_name["Vesta"]["density_kg_m3"] == pytest.approx(3411.0, abs=8.0)
    assert by_name["Pallas"]["density_kg_m3"] == pytest.approx(2903.0, abs=8.0)
    assert by_name["Hygiea"]["density_kg_m3"] == pytest.approx(1943.0, abs=8.0)
