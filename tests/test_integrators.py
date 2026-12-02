"""Symplectic conservation and orbital period ratio tests for integrators."""

from __future__ import annotations

import math

import numpy as np

from sim_core.catalogues import JPLEphemeris, sun_galactocentric_state
from sim_core.constants import DAYS_PER_JULIAN_YR, G_AU_YR_MSUN, PLANET_MASSES_MSUN
from sim_core.integrators import (
    MilkyWayPotential,
    integrate_galactic_orbits,
    velocity_verlet_nbody,
    yoshida4_nbody,
)


def _swept_angle_rad(vecs: np.ndarray) -> float:
    """Compute total unsigned orbital angle swept across a sequence of 3D position vectors."""
    norms = np.linalg.norm(vecs, axis=-1, keepdims=True)
    u = vecs / norms
    dots = np.clip(np.sum(u[:-1] * u[1:], axis=-1), -1.0, 1.0)
    return float(np.sum(np.arccos(dots)))


def test_1000_orbit_kepler_verlet_and_yoshida4() -> None:
    """1,000-orbit Kepler two-body run keeps |dE/E0| < 1e-5 (Verlet) and < 1e-8 (Yoshida4)."""
    masses = np.array([1.0, PLANET_MASSES_MSUN["Earth"]], dtype=np.float64)
    mu = G_AU_YR_MSUN * float(np.sum(masses))
    a = 1.0
    e = 0.05
    r_p = a * (1.0 - e)
    v_p = math.sqrt(mu * (1.0 + e) / (a * (1.0 - e)))

    pos0 = np.array([[0.0, 0.0, 0.0], [r_p, 0.0, 0.0]], dtype=np.float64)
    vel0 = np.array([[0.0, 0.0, 0.0], [0.0, v_p, 0.0]], dtype=np.float64)
    com_pos = np.sum(masses[:, None] * pos0, axis=0) / np.sum(masses)
    com_vel = np.sum(masses[:, None] * vel0, axis=0) / np.sum(masses)
    pos0 -= com_pos
    vel0 -= com_vel

    # 1,000 orbits at 0.5-day step for Verlet and 0.01-yr step for Yoshida4
    dt_v = 0.5 / DAYS_PER_JULIAN_YR
    n_steps_v = int(round(1000.0 / dt_v))
    res_v = velocity_verlet_nbody(
        pos0, vel0, masses, dt=dt_v, n_steps=n_steps_v, record_every=730
    )
    assert res_v["max_energy_drift"] < 1e-5
    assert res_v["max_angmom_drift"] < 1e-10

    dt_y = 0.01
    res_y = yoshida4_nbody(pos0, vel0, masses, dt=dt_y, n_steps=100_000, record_every=100)
    assert res_y["max_energy_drift"] < 1e-8
    assert res_y["max_angmom_drift"] < 1e-10


def test_8_planet_solar_system_yoshida4_and_period_ratios() -> None:
    """8-planet Solar System integration holds |dE/E0| < 1e-4 and period ratios within 0.1%."""
    bodies = ["Sun", "Mercury", "Venus", "Earth", "Mars", "Jupiter", "Saturn", "Uranus", "Neptune"]
    jd0 = 2451545.0
    jpl = JPLEphemeris()
    try:
        pos0 = np.stack([jpl.state_ssb(b, jd=jd0)[0] for b in bodies], axis=0)
        vel0 = np.stack([jpl.state_ssb(b, jd=jd0)[1] for b in bodies], axis=0)

        masses = np.asarray([PLANET_MASSES_MSUN[b] for b in bodies], dtype=np.float64)
        # Include Moon mass with Earth for the 8-planet barycentric model
        masses[bodies.index("Earth")] += PLANET_MASSES_MSUN["Moon"]

        # 5 years at 0.5-day step (3,650 steps) with 4th-order Yoshida
        dt_days = 0.5
        dt_yr = dt_days / DAYS_PER_JULIAN_YR
        n_steps = 3650
        record_every = 10
        res = yoshida4_nbody(pos0, vel0, masses, dt=dt_yr, n_steps=n_steps, record_every=record_every)

        assert res["max_energy_drift"] < 1e-4
        assert res["max_angmom_drift"] < 1e-8

        # Sample JPL DE421 at matching recorded epochs
        n_rec = res["pos"].shape[0]
        jpl_pos = np.empty_like(res["pos"])
        for r_idx in range(n_rec):
            jd_t = jd0 + r_idx * record_every * dt_days
            for b_idx, body in enumerate(bodies):
                jpl_pos[r_idx, b_idx] = jpl.state_ssb(body, jd=jd_t)[0]
    finally:
        jpl.close()

    # Compare swept orbital angles and period ratios against JPL DE421 within 0.1%
    earth_idx = bodies.index("Earth")
    theta_earth_sim = _swept_angle_rad(res["pos"][:, earth_idx] - res["pos"][:, 0])
    theta_earth_jpl = _swept_angle_rad(jpl_pos[:, earth_idx] - jpl_pos[:, 0])

    for idx, name in enumerate(bodies[1:], start=1):
        # Inner planets referenced to Sun; outer planets referenced to Solar System Barycenter
        if idx <= 4:
            sim_vec = res["pos"][:, idx] - res["pos"][:, 0]
            jpl_vec = jpl_pos[:, idx] - jpl_pos[:, 0]
        else:
            sim_vec = res["pos"][:, idx]
            jpl_vec = jpl_pos[:, idx]

        theta_sim = _swept_angle_rad(sim_vec)
        theta_jpl = _swept_angle_rad(jpl_vec)

        angle_rel_err = abs(theta_sim - theta_jpl) / theta_jpl
        assert angle_rel_err < 0.001, (
            f"{name}: swept angle {theta_sim:.6f} rad vs DE421 {theta_jpl:.6f} rad"
        )

        ratio_sim = theta_sim / theta_earth_sim
        ratio_jpl = theta_jpl / theta_earth_jpl
        ratio_rel_err = abs(ratio_sim - ratio_jpl) / ratio_jpl
        assert ratio_rel_err < 0.001, (
            f"{name}: period ratio diff {ratio_rel_err:.6e} exceeds 0.1%"
        )


def test_100_myr_milky_way_axisymmetric_orbit() -> None:
    """100-Myr Milky Way orbit integration holds |dE/E0| < 1e-4 and |dLz/Lz0| < 1e-6."""
    pot = MilkyWayPotential()
    vc = pot.circular_speed_kms(8.178)
    assert 220.0 <= vc <= 245.0

    sun_p0, sun_v0, _ = sun_galactocentric_state()
    t_myr = np.linspace(0.0, 100.0, 501)
    sim = integrate_galactic_orbits(
        sun_p0[None, :],
        sun_v0[None, :],
        t_myr,
        potential=pot,
        max_dt_myr=0.02,
        method="verlet",
    )
    assert sim["max_energy_drift"] < 1e-4
    assert sim["max_lz_drift"] < 1e-6
