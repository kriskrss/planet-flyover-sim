"""Rig v8 Phase 6 (M1.2) tests: REBOUND C99 backend + 6 physics/bake fixes.

Covers every item in Carbon M1.2 (P2-1, P2-2, P2-3):
1. REBOUND C99 N-body backend: close-encounter energy drift |dE/E0| < 1e-11
   and >=20x bake speedup vs pure-Python Radau15.
2. kerr.py negative-spin consistency for omega_coord, omega_physical_rad_s,
   orbital_period_s, isco_period_s, time_compression_x (incl. extremal -1.0).
3. J2 quadrupole with arbitrary ICRF spin pole in integrators.py & nbody_group.
4. Ballistic TDE debris stream conserving orbital energy < 1e-4.
5. sky_dome epoch resolution on integrated_clock timelines (no 1970 fallback).
6. star_field_6d HYG background star origin centered on Sun (not GC).
7. Pre-roll parent composition for trajectory_bodies (incl. display_orbit_units)
   and backward N-body pre-roll for nbody_group.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import pytest
import yaml

from sim_core import kerr, orientation
from sim_core.bake import bake_film
from sim_core.constants import AU_TO_KM, G_AU_YR_MSUN
from sim_core.integrators import (
    PrimaryPhysics,
    dop853_nbody,
    generalized_energy,
    ias15_nbody,
    integrate_adaptive_at_times,
    rebound_available,
    rebound_nbody,
)
from sim_core.sky_dome import heliocentric_to_alt_az, jd_to_datetime_utc
from sim_core.tidal_disruption import (
    energy_spread,
    most_bound_return_time,
    parabolic_donor_velocity,
    propagate_tidal_stream,
    spawn_tidal_stream,
    tidal_radius,
)

REPO = Path(__file__).resolve().parents[1]


def _jupiter_close_encounter_ic():
    """Sun + Jupiter + Earth + asteroid diving deep inside Jupiter's Hill sphere."""
    m_sun = 1.0
    m_jup = 1.0 / 1047.348644
    m_earth = 3.00348959632e-6
    m_ast = 1e-15

    a_jup = 5.2044
    v_jup = math.sqrt(G_AU_YR_MSUN * (m_sun + m_jup) / a_jup)
    a_earth = 1.0
    v_earth = math.sqrt(G_AU_YR_MSUN * m_sun / a_earth)

    # Start Jupiter at +X moving +Y, and place an eccentric asteroid arriving
    # near Jupiter's Hill sphere (~0.025 AU miss distance) for a strong
    # gravitational deflection into the inner Solar System.
    r_jup = np.array([a_jup, 0.0, 0.0], dtype=np.float64)
    v_jup_vec = np.array([0.0, v_jup, 0.0], dtype=np.float64)

    # Place asteroid slightly ahead/outside Jupiter on an eccentric orbit
    # heading toward a deep close encounter within 0.02 AU of Jupiter.
    rel_pos = np.array([0.18, 0.22, 0.008], dtype=np.float64)
    # Relative velocity aimed toward impact parameter ~0.015 AU from Jupiter
    v_rel = np.array([-0.55, -0.78, -0.02], dtype=np.float64)
    r_ast = r_jup + rel_pos
    v_ast = v_jup_vec + v_rel

    pos0 = np.array(
        [
            [0.0, 0.0, 0.0],
            r_jup,
            [0.0, a_earth, 0.0],
            r_ast,
        ],
        dtype=np.float64,
    )
    vel0 = np.array(
        [
            [0.0, 0.0, 0.0],
            v_jup_vec,
            [-v_earth, 0.0, 0.0],
            v_ast,
        ],
        dtype=np.float64,
    )
    masses = np.array([m_sun, m_jup, m_earth, m_ast], dtype=np.float64)
    # Shift to barycentric frame
    pos0 -= np.sum(masses[:, None] * pos0, axis=0) / np.sum(masses)
    vel0 -= np.sum(masses[:, None] * vel0, axis=0) / np.sum(masses)
    return pos0, vel0, masses


# ------------------------------------------------------------------ 1. REBOUND


def test_rebound_close_encounter_energy_drift_and_20x_speedup():
    """REBOUND C99 IAS15 achieves |dE/E0| < 1e-11 and >= 20x speedup."""
    assert rebound_available()
    pos0, vel0, masses = _jupiter_close_encounter_ic()
    t_out = np.linspace(0.0, 3.0, 361)

    t0 = time.perf_counter()
    out_py = ias15_nbody(pos0, vel0, masses, t_out, rtol=1e-12, atol=1e-14, backend="python")
    t_py = time.perf_counter() - t0

    # Warm-up not required, run REBOUND directly and time cleanly.
    t0 = time.perf_counter()
    out_rb = ias15_nbody(pos0, vel0, masses, t_out, backend="rebound")
    t_rb = time.perf_counter() - t0

    # Verify a real close encounter with Jupiter occurred (< 0.15 AU, inside 0.35 AU Hill sphere).
    sep_jup_ast = np.linalg.norm(out_rb["pos"][:, 3] - out_rb["pos"][:, 1], axis=1)
    assert float(np.min(sep_jup_ast)) < 0.15

    # Acceptance: |dE/E0| < 1e-11 and >= 20x speedup.
    assert out_rb["backend"] == "rebound"
    assert out_rb["max_energy_drift"] < 1e-11, (
        f"REBOUND close-encounter energy drift {out_rb['max_energy_drift']:.3e} >= 1e-11"
    )
    speedup = t_py / max(t_rb, 1e-9)
    assert speedup >= 20.0, (
        f"REBOUND speedup {speedup:.1f}x < 20x (py={t_py*1000:.1f} ms, rb={t_rb*1000:.2f} ms)"
    )

    # Trajectory parity between C99 REBOUND and Python Radau15.
    max_pos_diff = float(np.max(np.linalg.norm(out_rb["pos"] - out_py["pos"], axis=-1)))
    assert max_pos_diff < 1e-7, f"REBOUND vs Python max pos diff {max_pos_diff:.3e} AU"


def test_rebound_integrators_and_backward_time():
    pos0, vel0, masses = _jupiter_close_encounter_ic()
    t_fwd = np.linspace(0.0, 0.5, 25)
    for method in ("rebound", "rebound_ias15", "mercurius"):
        res = integrate_adaptive_at_times(pos0, vel0, masses, t_fwd, method=method)
        assert res["backend"] == "rebound"
        assert res["max_energy_drift"] < 1e-10

    # Backward integration recovers t=0 state to machine precision.
    fwd = rebound_nbody(pos0, vel0, masses, np.array([0.0, 0.5]), integrator="ias15")
    bwd = rebound_nbody(
        fwd["pos"][-1], fwd["vel"][-1], masses, np.array([0.5, 0.0]), integrator="ias15"
    )
    assert np.max(np.abs(bwd["pos"][-1] - pos0)) < 1e-11
    assert np.max(np.abs(bwd["vel"][-1] - vel0)) < 1e-11


# ------------------------------------------------------------------ 2. Kerr negative spin


def test_kerr_negative_spin_omega_and_periods():
    """Negative a* flips the spin axis without breaking omega/period or extremal -1.0."""
    m = kerr.TON618_MASS_MSUN
    for a in (0.3, 0.6, 0.95, 1.0):
        r_pro = kerr.isco_rg(a, prograde=True)
        r_ret = kerr.isco_rg(a, prograde=False)
        assert kerr.isco_rg(-a, prograde=True) == pytest.approx(r_pro, rel=1e-12)
        assert kerr.isco_rg(-a, prograde=False) == pytest.approx(r_ret, rel=1e-12)

        # Prograde omega & periods must match +a magnitude and never raise at a*=-1.
        om_pos = kerr.omega_coord(r_pro, a, prograde=True)
        om_neg = kerr.omega_coord(r_pro, -a, prograde=True)
        assert om_neg > 0.0
        assert om_neg == pytest.approx(om_pos, rel=1e-12)

        # Retrograde omega & periods also match +a magnitude.
        om_r_pos = kerr.omega_coord(r_ret, a, prograde=False)
        om_r_neg = kerr.omega_coord(r_ret, -a, prograde=False)
        assert om_r_neg > 0.0
        assert om_r_neg == pytest.approx(om_r_pos, rel=1e-12)

        # Physical angular speed and period are consistent (T = 2 pi / omega).
        w_phys = kerr.omega_physical_rad_s(r_pro, -a, m)
        t_orb = kerr.orbital_period_s(r_pro, -a, m)
        assert t_orb == pytest.approx(2.0 * math.pi / w_phys, rel=1e-12)
        assert kerr.isco_period_s(m, -a) == pytest.approx(kerr.isco_period_s(m, a), rel=1e-12)
        assert kerr.time_compression_x(m, -a, 51.0) == pytest.approx(
            kerr.time_compression_x(m, a, 51.0), rel=1e-12
        )

    # Extremal prograde a*=-1.0 at r=1 r_g gives Omega = 1 / (1 + 1) = 0.5.
    assert kerr.omega_coord(1.0, -1.0, prograde=True) == pytest.approx(0.5, rel=1e-12)


# ------------------------------------------------------------------ 3. J2 ICRF pole


def test_j2_tilted_icrf_pole_precession_and_invariants():
    """J2 around a tilted ICRF pole (Uranus) precesses around that pole, not +Z."""
    pole = orientation.pole_vector("uranus", orientation.J2000_JD_TT)
    assert abs(float(pole[2])) < 0.4  # strongly tilted from ICRF +Z

    # Construct orthonormal basis (e1, e2, pole) around Uranus's ICRF pole.
    ref = np.array([0.0, 0.0, 1.0])
    e1 = np.cross(ref, pole)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(pole, e1)

    mu = G_AU_YR_MSUN * 1.0
    a_orb = 0.12
    incl = math.radians(30.0)
    j2, radius = 0.02, 0.025
    v_circ = math.sqrt(mu / a_orb)

    pos0 = np.array([[0.0, 0.0, 0.0], a_orb * e1], dtype=np.float64)
    vel0 = np.array(
        [[0.0, 0.0, 0.0], v_circ * (math.cos(incl) * e2 + math.sin(incl) * pole)],
        dtype=np.float64,
    )
    masses = np.array([1.0, 1e-6], dtype=np.float64)
    pos0 -= np.sum(masses[:, None] * pos0, axis=0) / np.sum(masses)
    vel0 -= np.sum(masses[:, None] * vel0, axis=0) / np.sum(masses)

    physics = {0: PrimaryPhysics(j2=j2, radius=radius, pole=tuple(float(v) for v in pole))}
    period = 2.0 * math.pi * math.sqrt(a_orb ** 3 / mu)
    n_orbits = 4
    t_out = np.linspace(0.0, n_orbits * period, 201)

    for runner in (
        lambda: rebound_nbody(pos0, vel0, masses, t_out, physics=physics),
        lambda: dop853_nbody(pos0, vel0, masses, t_out, physics=physics, rtol=1e-12, atol=1e-14),
    ):
        out = runner()
        assert out["max_energy_drift"] < 1e-10

        # Nodal angle measured in Uranus's equatorial plane (e1, e2) about `pole`.
        def node_about_pole(r_v: np.ndarray, v_v: np.ndarray) -> float:
            h = np.cross(r_v, v_v)
            n_vec = np.cross(pole, h)
            return math.atan2(float(n_vec @ e2), float(n_vec @ e1))

        om0 = node_about_pole(out["pos"][0, 1] - out["pos"][0, 0], out["vel"][0, 1] - out["vel"][0, 0])
        om1 = node_about_pole(out["pos"][-1, 1] - out["pos"][-1, 0], out["vel"][-1, 1] - out["vel"][-1, 0])
        domega = (om1 - om0 + math.pi) % (2.0 * math.pi) - math.pi
        n_mean = math.sqrt(mu / a_orb ** 3)
        expected = -1.5 * j2 * (radius / a_orb) ** 2 * n_mean * math.cos(incl) * n_orbits * period
        assert abs(domega - expected) / abs(expected) < 0.05

        # Axial angular momentum L . pole is conserved, while L_z varies due to tilted pole.
        l_tot = out["angular_momentum"]
        l_pole = l_tot @ pole
        l_pole_drift = float(np.max(np.abs(l_pole - l_pole[0])) / abs(float(l_pole[0])))
        assert l_pole_drift < 1e-10
        lz_var = float(np.max(np.abs(l_tot[:, 2] - l_tot[0, 2])) / np.linalg.norm(l_tot[0]))
        assert lz_var > 5e-4 and lz_var > 1e6 * max(l_pole_drift, 1e-16)


def test_nbody_group_bake_uses_iau_icrf_pole(tmp_path: Path):
    """Composable bake wires IAU ICRF pole for J2 primaries (Jupiter != +Z)."""
    spec_dict = {
        "schema_version": 2,
        "slug": "test-j2-icrf-pole",
        "template": "composable",
        "mode": "silent_sim",
        "duration_sec": 1.0,
        "fps": 24,
        "resolution": [540, 960],
        "timeline": {
            "kind": "integrated_clock",
            "start_yr": 0.0,
            "clock_schedule": [
                {"t_sec": 0.0, "rate_yr_per_sec": 0.05, "label": "SIM"},
                {"t_sec": 1.0, "rate_yr_per_sec": 0.05, "label": "SIM"},
            ],
        },
        "actors": [
            {
                "id": "nb",
                "kind": "nbody_group",
                "bodies": ["Sun", "Jupiter"],
                "kernel": "de421",
                "epoch_jd": 2451545.0,
                "method": "rebound_ias15",
                "primary_physics": {
                    "Jupiter": {"j2": 0.014736, "radius_au": 71492.0 / AU_TO_KM}
                },
                "extra_bodies": [
                    {
                        "name": "IoTest",
                        "catalogue": "satellite",
                        "query": "Io",
                        "parent": "Jupiter",
                    }
                ],
            }
        ],
        "scale_map": {"scheme": "solar_system_log_v1", "inner_scale": 4.0},
        "camera": {
            "rig": "continuous_orbit_pullback",
            "keyframes": [
                {"t_sec": 0.0, "dist": 12.0, "elev_deg": 40.0, "azim_deg": -90.0, "target": "Jupiter"},
                {"t_sec": 1.0, "dist": 12.0, "elev_deg": 40.0, "azim_deg": -90.0, "target": "Jupiter"},
            ],
        },
        "hud": {"mode": "minimal_readout"},
    }
    spec_path = tmp_path / "spec.yaml"
    spec_path.write_text(yaml.safe_dump(spec_dict), encoding="utf-8")
    summary = bake_film(spec_path, tmp_path / "out")
    assert summary["nbody_nb_backend"] == "rebound"
    assert summary["energy_drift_max"] < 1e-10


# ------------------------------------------------------------------ 4. Ballistic TDE


def test_ballistic_tde_stream_conserves_orbital_energy():
    """Ballistic TDE debris propagates on exact orbits with |dE/E| < 1e-4 (<<1e-10)."""
    bh_mass = 1e6
    donor_r_au = 695700.0 / AU_TO_KM
    r_t_au = tidal_radius(donor_r_au, bh_mass, 1.0)
    donor_pos = np.array([r_t_au, 0.0, 0.0], dtype=np.float64)
    donor_vel = parabolic_donor_velocity(
        donor_pos, np.array([0.0, 1.0, 0.0]), np.zeros(3), np.zeros(3), G_AU_YR_MSUN, bh_mass
    )
    rng = np.random.default_rng(1644)
    stream = spawn_tidal_stream(
        rng, 2000, donor_pos, donor_vel, np.zeros(3), np.zeros(3),
        G_AU_YR_MSUN, bh_mass, donor_r_au, r_t_au
    )
    delta_eps = energy_spread(G_AU_YR_MSUN, bh_mass, donor_r_au, r_t_au)
    t_fb_yr = most_bound_return_time(G_AU_YR_MSUN, bh_mass, delta_eps)
    # Propagate past 2x fallback period so bound debris orbits back while unbound escapes.
    times = np.linspace(-0.1 * t_fb_yr, 2.2 * t_fb_yr, 65)
    bh_pos = np.zeros((len(times), 3), dtype=np.float64)
    bh_vel = np.zeros((len(times), 3), dtype=np.float64)

    res = propagate_tidal_stream(
        stream,
        np.zeros(3),
        np.zeros(3),
        bh_pos,
        bh_vel,
        times,
        t_breach=0.0,
        g=G_AU_YR_MSUN,
        bh_mass=bh_mass,
        delta_eps_scale=delta_eps,
    )
    assert res["max_energy_drift"] < 1e-4, f"TDE drift {res['max_energy_drift']:.3e} >= 1e-4"
    assert res["max_energy_drift"] < 1e-9

    # Physical kinematics check: unbound debris expands monotonically far past r_t;
    # bound debris remains bound and stretches into an eccentric fallback stream.
    r_end = np.linalg.norm(res["pos"][-1], axis=1)
    assert float(np.median(r_end[~stream.bound])) > 10.0 * r_t_au
    assert float(np.max(r_end[stream.bound])) > 2.0 * r_t_au
    assert np.all(np.isfinite(res["pos"]))


def test_ballistic_tde_composable_bake_conserves_energy(tmp_path: Path):
    """Composable bake TDE swarm uses ballistic trajectories with drift < 1e-4."""
    spec_dict = {
        "schema_version": 2,
        "slug": "test-ballistic-tde",
        "template": "composable",
        "mode": "silent_sim",
        "duration_sec": 6.0,
        "fps": 24,
        "resolution": [540, 960],
        "timeline": {
            "kind": "integrated_clock",
            "start_yr": 0.0,
            "clock_schedule": [
                {"t_sec": 0.0, "rate_yr_per_sec": 0.08, "label": "FALLBACK"},
                {"t_sec": 6.0, "rate_yr_per_sec": 0.08, "label": "FALLBACK"},
            ],
        },
        "actors": [
            {
                "id": "donor",
                "kind": "kepler_bodies",
                "bodies": [
                    {
                        "name": "Donor star",
                        "semi_major_au": 2.0,
                        "eccentricity": 0.97,
                        "period_yr": 2.83,
                        "m0_deg": -10.0,
                        "orbit_ring": False,
                        "radius_units": 0.4,
                    },
                    {
                        "name": "Black hole",
                        "semi_major_au": 0.001,
                        "eccentricity": 0.0,
                        "period_yr": 1e6,
                        "orbit_ring": False,
                        "radius_units": 0.8,
                    },
                ],
            },
            {
                "id": "stream",
                "kind": "particle_swarm",
                "count": 800,
                "seed": 1644,
                "parent_body": "Donor star",
                "massive_bodies": ["Black hole"],
                "distribution": "tidal_envelope",
                "pos_dtype": "float32",
                "tidal_disruption": {
                    "donor_body": "Donor star",
                    "bh_body": "Black hole",
                    "bh_mass_msun": 1e6,
                    "donor_mass_msun": 1.0,
                    "donor_orbit": "near_parabolic",
                },
            },
        ],
        "scale_map": {"scheme": "solar_system_log_v1", "inner_scale": 3.0},
        "camera": {
            "rig": "continuous_orbit_pullback",
            "keyframes": [
                {"t_sec": 0.0, "dist": 12.0, "elev_deg": 35.0, "azim_deg": -60.0, "target": "Black hole"},
                {"t_sec": 6.0, "dist": 12.0, "elev_deg": 35.0, "azim_deg": -60.0, "target": "Black hole"},
            ],
        },
        "hud": {"mode": "minimal_readout"},
    }
    spec_path = tmp_path / "spec.yaml"
    spec_path.write_text(yaml.safe_dump(spec_dict), encoding="utf-8")
    out_dir = tmp_path / "out"
    summary = bake_film(spec_path, out_dir)
    assert summary["tidal_energy_drift_max"] < 1e-4
    assert 0.43 < summary["tidal_bound_fraction"] < 0.57
    with np.load(out_dir / "particles_stream.npz", allow_pickle=False) as pz:
        assert float(pz["max_energy_drift"]) < 1e-4
        assert "initial_specific_energy" in pz.files
        assert "final_specific_energy" in pz.files
        assert np.all(np.isfinite(pz["pos"]))
    pkg = json.loads((out_dir / "scene_package.json").read_text(encoding="utf-8"))
    stream_meta = next(a for a in pkg["actors"] if a["id"] == "stream")
    assert stream_meta["display_model"].startswith("ballistic_kepler_tde_v1")


# ------------------------------------------------------------------ 5. sky_dome epoch


def test_sky_dome_uses_actor_epoch_on_integrated_clock(tmp_path: Path):
    """sky_dome on integrated_clock uses the baked ephemeris epoch_jd, never 1970."""
    epoch_jd = 2460857.75  # 2025-07-01 06:00:00 UTC (GMST ~270 deg from 1970-01-01 00:00)
    spec_dict = {
        "schema_version": 2,
        "slug": "test-sky-epoch",
        "template": "composable",
        "mode": "silent_sim",
        "duration_sec": 1.0,
        "fps": 24,
        "resolution": [540, 960],
        "timeline": {
            "kind": "integrated_clock",
            "start_yr": 0.0,
            "clock_schedule": [
                {"t_sec": 0.0, "rate_yr_per_sec": 0.01, "label": "SKY"},
                {"t_sec": 1.0, "rate_yr_per_sec": 0.01, "label": "SKY"},
            ],
        },
        "actors": [
            {
                "id": "sol",
                "kind": "ephemeris_bodies",
                "bodies": ["Sun", "Earth", "Mars"],
                "kernel": "de421",
                "epoch_jd": epoch_jd,
            }
        ],
        "scale_map": {"scheme": "solar_system_log_v1", "inner_scale": 4.0},
        "camera": {
            "rig": "continuous_orbit_pullback",
            "keyframes": [
                {"t_sec": 0.0, "dist": 12.0, "elev_deg": 45.0, "azim_deg": -90.0, "target": "Earth"},
                {"t_sec": 1.0, "dist": 12.0, "elev_deg": 45.0, "azim_deg": -90.0, "target": "Earth"},
            ],
        },
        "hud": {"mode": "minimal_readout"},
        "sky_dome": {"target": "Mars", "lat_deg": 51.5, "lon_deg": 0.0},
    }
    spec_path = tmp_path / "spec.yaml"
    spec_path.write_text(yaml.safe_dump(spec_dict), encoding="utf-8")
    out_dir = tmp_path / "out"
    summary = bake_film(spec_path, out_dir)
    assert summary["sky_epoch_jd_first"] == pytest.approx(epoch_jd, abs=1e-9)

    with np.load(out_dir / "truth_frames.npz", allow_pickle=False) as tr:
        pos = tr["actor_sol_pos_au"]
        alt_baked = float(tr["sky_alt_deg"][0])
        az_baked = float(tr["sky_az_deg"][0])
        # Direct calculation at the true 2025-01-01 epoch matches exactly.
        expected = heliocentric_to_alt_az(
            pos[0, 2], pos[0, 1], 51.5, 0.0, jd_to_datetime_utc(epoch_jd),
            target_frame="equatorial", earth_frame="equatorial",
        )
        assert alt_baked == pytest.approx(expected["alt_deg"], abs=1e-6)
        assert az_baked == pytest.approx(expected["az_deg"], abs=1e-6)
        # Confirm it does NOT equal the bogus 1970-01-01 Unix epoch 0 result.
        bogus_1970 = heliocentric_to_alt_az(
            pos[0, 2], pos[0, 1], 51.5, 0.0, jd_to_datetime_utc(2440587.5),
            target_frame="equatorial", earth_frame="equatorial",
        )
        assert abs(alt_baked - bogus_1970["alt_deg"]) > 1.0


# ------------------------------------------------------------------ 6. star_field_6d origin


def test_star_field_6d_bg_stars_centered_on_sun_not_gc(tmp_path: Path):
    """HYG background stars map relative to Sun galactocentric state, not (0,0,0)."""
    spec_dict = {
        "schema_version": 2,
        "slug": "test-sf6d-origin",
        "template": "composable",
        "mode": "silent_sim",
        "duration_sec": 1.0,
        "fps": 24,
        "resolution": [540, 960],
        "timeline": {
            "kind": "integrated_clock",
            "start_yr": 0.0,
            "clock_schedule": [
                {"t_sec": 0.0, "rate_yr_per_sec": 1e5, "label": "GAL"},
                {"t_sec": 1.0, "rate_yr_per_sec": 1e5, "label": "GAL"},
            ],
        },
        "actors": [
            {
                "id": "gal",
                "kind": "star_field_6d",
                "tracked_stars": ["Sirius"],
                "max_bg_stars": 200,
                "r0_kpc": 8.122,
            }
        ],
        "scale_map": {
            "scheme": "galactic_neighborhood_v1",
            "galaxy_radius_units": 42.0,
            "galaxy_radius_kpc": 15.0,
            "local_bubble_exaggeration": 14.0,
            "local_bubble_radius_kpc": 0.5,
        },
        "camera": {
            "rig": "continuous_orbit_pullback",
            "keyframes": [
                {"t_sec": 0.0, "dist": 20.0, "elev_deg": 40.0, "azim_deg": -90.0, "target": "Sun"},
                {"t_sec": 1.0, "dist": 20.0, "elev_deg": 40.0, "azim_deg": -90.0, "target": "Sun"},
            ],
        },
        "hud": {"mode": "minimal_readout"},
    }
    spec_path = tmp_path / "spec.yaml"
    spec_path.write_text(yaml.safe_dump(spec_dict), encoding="utf-8")
    out_dir = tmp_path / "out"
    bake_film(spec_path, out_dir)

    with np.load(out_dir / "truth_frames.npz", allow_pickle=False) as tr:
        sun_scene0 = tr["actor_gal_sun_scene_xyz"][0]
    with np.load(out_dir / "bg_stars_hyg.npz", allow_pickle=False) as bg:
        bg_scene = bg["scene_xyz"].astype(np.float64)
        dist_ly = bg["dist_ly"].astype(np.float64)

    # Stars within 2000 ly (0.61 kpc) must surround the Sun in scene space,
    # receiving the local_bubble_exaggeration around sun_scene0 instead of
    # sitting unboosted as if 8.122 kpc away from sun_gc_kpc=(0,0,0).
    assert len(bg_scene) == 200
    assert float(np.max(dist_ly)) <= 2000.0
    centroid = np.mean(bg_scene, axis=0)
    offset_from_sun = float(np.linalg.norm(centroid - sun_scene0))
    # All 200 stars are within 2000 ly of the Sun, so their scene centroid
    # lies near sun_scene0 (~(-22.7, 0, 0)), NOT near the Galactic Centre (0,0,0).
    assert offset_from_sun < 5.0, (
        f"HYG background centroid {centroid} far from Sun {sun_scene0} "
        f"(offset={offset_from_sun:.2f} units)"
    )
    # With local_bubble_exaggeration=14 around the Sun, RMS spread of the
    # 0.6 kpc bubble is > 5 scene units (the old sun_gc_kpc=(0,0,0) bug gave
    # boost ~ 1.05 at r=8.1 kpc, crushing the RMS spread to < 1.5 scene units).
    rms_spread = float(np.sqrt(np.mean(np.sum((bg_scene - sun_scene0) ** 2, axis=1))))
    assert rms_spread > 5.0, (
        f"HYG background RMS spread {rms_spread:.2f} too small — local bubble not centered on Sun"
    )


# ------------------------------------------------------------------ 7. pre-roll parent


def test_preroll_parent_trajectory_bodies_and_display_orbit_units(tmp_path: Path):
    """Pre-roll composes parent offset + display_orbit_units so child trails join frame 0."""
    spec_dict = {
        "schema_version": 3,
        "slug": "test-preroll-parent",
        "template": "composable",
        "mode": "silent_sim",
        "duration_sec": 2.0,
        "fps": 24,
        "resolution": [540, 960],
        "hook_opening": {"mode": "payoff_frame_zero", "trail_preroll_sec": 1.0},
        "timeline": {
            "kind": "integrated_clock",
            "start_yr": 0.0,
            "clock_schedule": [
                {"t_sec": 0.0, "rate_yr_per_sec": 0.02, "label": "SATURN"},
                {"t_sec": 2.0, "rate_yr_per_sec": 0.02, "label": "SATURN"},
            ],
        },
        "actors": [
            {
                "id": "cassini_sys",
                "kind": "trajectory_bodies",
                "trails": True,
                "bodies": [
                    {
                        "name": "Saturn",
                        "semi_major_au": 9.537,
                        "eccentricity": 0.054,
                        "m0_deg": 40.0,
                        "radius_units": 0.5,
                    },
                    {
                        "name": "Cassini",
                        "parent": "Saturn",
                        "semi_major_au": 0.008,
                        "eccentricity": 0.2,
                        "mu_au3_yr2": 4.0 * math.pi ** 2 * 2.8588e-4,
                        "m0_deg": 15.0,
                        "display_orbit_units": 1.2,
                        "radius_units": 0.15,
                    },
                ],
            }
        ],
        "scale_map": {"scheme": "solar_system_log_v1", "inner_scale": 3.0},
        "camera": {
            "rig": "continuous_orbit_pullback",
            "keyframes": [
                {"t_sec": 0.0, "dist": 12.0, "elev_deg": 40.0, "azim_deg": -90.0, "target": "Saturn"},
                {"t_sec": 2.0, "dist": 12.0, "elev_deg": 40.0, "azim_deg": -90.0, "target": "Saturn"},
            ],
        },
        "hud": {"mode": "minimal_readout"},
    }
    spec_path = tmp_path / "spec.yaml"
    spec_path.write_text(yaml.safe_dump(spec_dict), encoding="utf-8")
    out_dir = tmp_path / "out"
    summary = bake_film(spec_path, out_dir)
    assert "parent_offset" in summary["trail_preroll"]["methods"]["cassini_sys"]

    with np.load(out_dir / "truth_frames.npz", allow_pickle=False) as tr:
        scene = tr["actor_cassini_sys_scene_xyz"]
        pre = tr["actor_cassini_sys_trail_preroll_scene_xyz"]

    # Every pre-roll point of Cassini sits at display_orbit_units=1.2 from Saturn's pre-roll pos.
    pre_dists = np.linalg.norm(pre[:, 1] - pre[:, 0], axis=1)
    assert np.allclose(pre_dists, 1.2, atol=1e-6)
    # Seamless join from last pre-roll frame to frame 0 (step matches frame-0->1 step).
    join_step = float(np.linalg.norm(scene[0, 1] - pre[-1, 1]))
    fwd_step = float(np.linalg.norm(scene[1, 1] - scene[0, 1]))
    assert join_step == pytest.approx(fwd_step, rel=0.15)
    assert join_step < 0.5  # old bug jumped ~7 scene units from the Sun!
