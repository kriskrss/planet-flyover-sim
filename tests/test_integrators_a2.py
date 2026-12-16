"""Phase 3 A2 tests: adaptive integrators, J2 and 1PN physics."""

from __future__ import annotations

import math

import numpy as np

from sim_core.constants import G_AU_YR_MSUN
from sim_core.integrators import (
    PrimaryPhysics,
    _radau_step,
    _radau_tableaux,
    _state_rhs,
    dop853_nbody,
    extended_accelerations,
    generalized_energy,
    ias15_nbody,
    nbody_accelerations,
    nbody_energy,
    orbital_elements,
)
from verify.verify_truth import verify_adaptive_convergence, verify_generalized_energy

MU_SUN = G_AU_YR_MSUN  # mu for a 1 Msun primary, AU^3 / yr^2
YR_SEC = 365.25 * 86400.0


def _eccentric_start(a: float, e: float, mu: float, at_peri: bool):
    """State vectors (2 bodies: primary at origin, test body) at an apsis."""
    if at_peri:
        r = a * (1.0 - e)
    else:
        r = a * (1.0 + e)
    v = math.sqrt(mu * (2.0 / r - 1.0 / a))
    pos = np.array([[0.0, 0.0, 0.0], [r, 0.0, 0.0]])
    vel = np.array([[0.0, 0.0, 0.0], [0.0, v, 0.0]])
    masses = np.array([1.0, 1e-9])  # nonzero so total energy is measurable
    return pos, vel, masses


def test_radau_tableaux_sanity():
    nodes, A = _radau_tableaux()
    assert len(nodes) == 8
    assert np.all(nodes > 0.0) and np.all(nodes <= 1.0)
    assert nodes[-1] == 1.0
    # Row sums of A equal the nodes (integral of the full Lagrange basis).
    assert np.allclose(A.sum(axis=1), nodes, atol=1e-15)
    # 8-stage Radau IIA achieves exact quadrature (<= 1e-15) through degree 14 (k=1..15).
    for k in range(1, 16):
        err = abs(float(np.dot(A[-1], nodes ** (k - 1))) - 1.0 / k)
        assert err <= 1e-15, f"Quadrature error at k={k} too large: {err:.3e}"
    # Degree 15 (k=16) is the first non-exact degree (Order 15 = 2*8 - 1).
    err16 = abs(float(np.dot(A[-1], nodes**15)) - 1.0 / 16.0)
    assert err16 > 1e-10

    # Empirical step-refinement order on an e=0.5 Kepler arc from periastron.
    pos, vel, masses = _eccentric_start(1.0, 0.5, MU_SUN, at_peri=True)
    period = 2.0 * math.pi * math.sqrt(1.0 / MU_SUN)
    t_arc = 0.25 * period
    y0 = np.concatenate([pos.ravel(), vel.ravel()])
    rhs = lambda yy: _state_rhs(yy, 2, masses, MU_SUN, 0.0, None, 63241.07708426628)

    def _run_fixed(n_steps: int) -> np.ndarray:
        y = y0.copy()
        h = t_arc / n_steps
        for _ in range(n_steps):
            y = _radau_step(rhs, y, h, nodes, A, iter_tol=1e-15)
            assert y is not None
        return y

    y_ref = _run_fixed(24)
    err3 = float(np.linalg.norm(_run_fixed(3) - y_ref))
    err6 = float(np.linalg.norm(_run_fixed(6) - y_ref))
    order = math.log2(err3 / max(err6, 1e-16))
    assert order >= 13.5, f"Measured Radau IIA order {order:.2f} < 13.5"


def test_hd20782b_adaptive_acceptance():
    """Extreme-eccentricity orbit: dense periastron steps, no energy drift."""
    a, e = 1.3804, 0.956  # HD 20782 b: apastron 2.70 AU, periastron 0.06 AU
    pos, vel, masses = _eccentric_start(a, e, MU_SUN, at_peri=False)
    period = 2.0 * math.pi * math.sqrt(a**3 / MU_SUN)
    t_out = np.linspace(0.0, 2.0 * period, 201)
    out = ias15_nbody(pos, vel, masses, t_out, rtol=1e-12, atol=1e-14)
    assert out["max_energy_drift"] < 1e-9
    # True Order-15 periastron step (~1.01 d) without artificial clipping slivers.
    assert out["min_step"] * 365.25 < 1.5
    assert out["max_step"] / out["min_step"] > 4.0
    # Unconstrained free-stepping across 2 orbits demonstrates full dynamic range.
    out_free = ias15_nbody(pos, vel, masses, np.array([0.0, 2.0 * period]), rtol=1e-12, atol=1e-14)
    assert out_free["max_energy_drift"] < 1e-9
    assert out_free["max_step"] / out_free["min_step"] > 100.0
    # Geometry + DOP853 true internal step statistics (not np.diff(t_out)).
    t_dense = np.linspace(0.0, period, 20001)
    dense = dop853_nbody(pos, vel, masses, t_dense, rtol=1e-12, atol=1e-14)
    assert dense["n_steps"] != len(t_dense) - 1
    assert dense["max_step"] / dense["min_step"] > 100.0
    r = np.linalg.norm(dense["pos"][:, 1], axis=-1)
    r_peri_true = a * (1.0 - e)
    assert abs(float(np.min(r)) - r_peri_true) / r_peri_true < 0.02


def test_sungrazer_steps_reach_seconds_scale():
    a, e = 2.0, 0.998  # periastron 0.004 AU
    pos, vel, masses = _eccentric_start(a, e, MU_SUN, at_peri=False)
    period = 2.0 * math.pi * math.sqrt(a**3 / MU_SUN)
    t_out = np.linspace(0.0, period, 101)
    out = ias15_nbody(pos, vel, masses, t_out, rtol=1e-13, atol=1e-15)
    assert out["max_energy_drift"] < 1e-8
    assert out["min_step"] * YR_SEC < 1500.0
    assert out["max_step"] / out["min_step"] > 500.0
    # DOP853 reports true internal adaptive steps down to ~88 s on the same orbit.
    out_dop = dop853_nbody(pos, vel, masses, t_out, rtol=1e-12, atol=1e-14)
    assert out_dop["n_steps"] != len(t_out) - 1
    assert out_dop["min_step"] * YR_SEC < 120.0
    # Deeper sungrazer (q=0.001 AU) drives true Order-15 IAS15 steps to ~140 s.
    pos_d, vel_d, masses_d = _eccentric_start(2.0, 0.9995, MU_SUN, at_peri=False)
    out_deep = ias15_nbody(pos_d, vel_d, masses_d, np.array([0.0, period]), rtol=1e-13, atol=1e-15)
    assert out_deep["max_energy_drift"] < 1e-8
    assert out_deep["min_step"] * YR_SEC < 200.0


def test_j2_nodal_precession_matches_theory():
    mu = MU_SUN * 1.0
    a_orb, incl = 0.1, math.radians(30.0)
    j2, radius = 0.02, 0.02
    # Circular inclined orbit.
    pos = np.array([[0.0, 0.0, 0.0], [a_orb, 0.0, 0.0]])
    v_circ = math.sqrt(mu / a_orb)
    vel = np.array(
        [[0.0, 0.0, 0.0], [0.0, v_circ * math.cos(incl), v_circ * math.sin(incl)]]
    )
    masses = np.array([1.0, 1e-9])
    physics = {0: PrimaryPhysics(j2=j2, radius=radius)}
    period = 2.0 * math.pi * math.sqrt(a_orb**3 / mu)
    n_orbits = 5
    t_out = np.linspace(0.0, n_orbits * period, 501)
    out = dop853_nbody(
        pos, vel, masses, t_out, physics=physics, rtol=1e-12, atol=1e-14
    )

    def node_angle(state_pos, state_vel):
        h = np.cross(state_pos, state_vel)
        n_vec = np.cross(np.array([0.0, 0.0, 1.0]), h)
        return math.atan2(n_vec[1], n_vec[0])

    om0 = node_angle(out["pos"][0, 1], out["vel"][0, 1])
    om1 = node_angle(out["pos"][-1, 1], out["vel"][-1, 1])
    domega = (om1 - om0 + math.pi) % (2.0 * math.pi) - math.pi
    n_mean = math.sqrt(mu / a_orb**3)
    rate = -1.5 * j2 * (radius / a_orb) ** 2 * n_mean * math.cos(incl)
    expected = rate * n_orbits * period
    assert abs(domega - expected) / abs(expected) < 0.05
    # The generalized energy (with the J2 potential) is the conserved one.
    e_gen = [
        generalized_energy(out["pos"][i], out["vel"][i], masses, physics=physics)
        for i in range(len(t_out))
    ]
    e_newt = [
        nbody_energy(out["pos"][i], out["vel"][i], masses) for i in range(len(t_out))
    ]
    drift_gen = max(abs(np.array(e_gen) - e_gen[0])) / abs(e_gen[0])
    drift_newt = max(abs(np.array(e_newt) - e_newt[0])) / abs(e_newt[0])
    assert drift_gen < 1e-9
    assert drift_newt > 10.0 * drift_gen


def test_pn1_perihelion_precession_matches_theory():
    m_primary = 10.0
    mu = G_AU_YR_MSUN * m_primary
    a_orb, e = 0.5, 0.3
    c_test = 2000.0  # exaggerated 1/c^2 so precession is measurable
    pos, vel, _ = _eccentric_start(a_orb, e, mu, at_peri=True)
    masses = np.array([m_primary, 1e-9])
    physics = {0: PrimaryPhysics(pn1=True)}
    period = 2.0 * math.pi * math.sqrt(a_orb**3 / mu)
    n_orbits = 20
    ks = np.arange(0, n_orbits + 1)
    t_out = ks * period
    out = dop853_nbody(
        pos, vel, masses, t_out, physics=physics, rtol=1e-12, atol=1e-14, c=c_test
    )
    angles = []
    for i in range(len(t_out)):
        el = orbital_elements(out["pos"][i, 1], out["vel"][i, 1], mu)
        ev = el["e_vec"]
        angles.append(math.atan2(ev[1], ev[0]))
    angles = np.unwrap(np.array(angles))
    measured = float(angles[-1] - angles[0])
    per_orbit = 6.0 * math.pi * mu / (c_test**2 * a_orb * (1.0 - e * e))
    expected = per_orbit * n_orbits
    assert measured > 0.0  # prograde
    assert abs(measured - expected) / expected < 0.15
    # Newtonian control run: no precession.
    out_n = dop853_nbody(pos, vel, masses, t_out, rtol=1e-12, atol=1e-14, c=c_test)
    el = orbital_elements(out_n["pos"][-1, 1], out_n["vel"][-1, 1], mu)
    ev = el["e_vec"]
    ang_n = math.atan2(ev[1], ev[0])
    assert abs(ang_n) < 0.05 * abs(measured)


def test_extended_accelerations_reduce_to_newtonian():
    rng = np.random.default_rng(7)
    pos = rng.normal(size=(4, 3))
    vel = rng.normal(size=(4, 3))
    masses = np.array([1.0, 0.5, 0.25, 0.1])
    a_plain = nbody_accelerations(pos, masses)
    a_ext = extended_accelerations(pos, vel, masses, physics=None)
    assert np.allclose(a_plain, a_ext)
    a_ext2 = extended_accelerations(pos, vel, masses, physics={0: PrimaryPhysics()})
    assert np.allclose(a_plain, a_ext2)


def test_dop853_circular_orbit_closure():
    pos, vel, masses = _eccentric_start(1.0, 0.0, MU_SUN, at_peri=True)
    period = 2.0 * math.pi * math.sqrt(1.0 / MU_SUN)
    t_out = np.linspace(0.0, period, 51)
    out = dop853_nbody(pos, vel, masses, t_out, rtol=1e-12, atol=1e-14)
    assert np.linalg.norm(out["pos"][-1, 1] - pos[1]) < 1e-7
    assert out["max_energy_drift"] < 1e-10


def test_gate_b1_generalized_energy_j2_and_pn1():
    # Finite-mass satellite with J2: Newton's 3rd law reaction conserves
    # total linear momentum and generalized energy.
    mu_tot = MU_SUN * (1.0 + 0.05)
    a_orb, incl = 0.15, math.radians(25.0)
    v_circ = math.sqrt(mu_tot / a_orb)
    pos = np.array([[0.0, 0.0, 0.0], [a_orb, 0.0, 0.0]])
    vel = np.array([[0.0, 0.0, 0.0], [0.0, v_circ * math.cos(incl), v_circ * math.sin(incl)]])
    masses = np.array([1.0, 0.05])
    # Shift to barycentric frame.
    p_cm = np.sum(masses[:, None] * pos, axis=0) / np.sum(masses)
    v_cm = np.sum(masses[:, None] * vel, axis=0) / np.sum(masses)
    pos -= p_cm
    vel -= v_cm
    phys_j2 = {0: PrimaryPhysics(j2=0.02, radius=0.03)}
    period = 2.0 * math.pi * math.sqrt(a_orb**3 / mu_tot)
    t_out = np.linspace(0.0, 2.0 * period, 101)
    out_j2 = ias15_nbody(pos, vel, masses, t_out, physics=phys_j2, rtol=1e-12, atol=1e-14)
    res_j2 = verify_generalized_energy(
        out_j2["pos"], out_j2["vel"], masses, physics=phys_j2, max_drift=1e-9
    )
    assert res_j2.passed, res_j2.errors
    mom = np.einsum("n,tnk->tk", masses, out_j2["vel"])
    assert float(np.max(np.linalg.norm(mom - mom[0], axis=-1))) < 1e-11

    # 1PN energy invariant holds to the O(v^6 / c^4) 2PN floor (~2e-6) even
    # when plain Newtonian energy oscillates by ~2e-3.
    m_primary = 10.0
    mu = G_AU_YR_MSUN * m_primary
    c_test = 2000.0
    pos_pn, vel_pn, _ = _eccentric_start(0.5, 0.3, mu, at_peri=True)
    masses_pn = np.array([m_primary, 1e-9])
    phys_pn = {0: PrimaryPhysics(pn1=True)}
    p_pn = 2.0 * math.pi * math.sqrt(0.5**3 / mu)
    t_pn = np.linspace(0.0, 3.0 * p_pn, 151)
    out_pn = ias15_nbody(pos_pn, vel_pn, masses_pn, t_pn, physics=phys_pn, rtol=1e-12, atol=1e-14, c=c_test)
    res_pn = verify_generalized_energy(
        out_pn["pos"], out_pn["vel"], masses_pn, physics=phys_pn, max_drift=1e-5, c=c_test
    )
    assert res_pn.passed, res_pn.errors
    assert out_pn["max_energy_drift"] < 1e-5


def test_gate_b1_adaptive_convergence_sungrazer():
    a, e = 2.0, 0.998
    pos, vel, masses = _eccentric_start(a, e, MU_SUN, at_peri=False)
    period = 2.0 * math.pi * math.sqrt(a**3 / MU_SUN)
    t_out = np.linspace(0.0, period, 101)
    res = verify_adaptive_convergence(
        pos, vel, masses, t_out, rtol=1e-11, max_final_sep=1e-6
    )
    assert res.passed, res.errors
    assert res.metrics["adaptive_final_separation"] < 1e-6


def test_nbody_group_composable_bake_adaptive_and_physics(tmp_path):
    import json
    import yaml
    from sim_core.bake import bake_film

    a, e = 1.3804, 0.956
    period = 2.0 * math.pi * math.sqrt(a**3 / MU_SUN)
    for method in ("ias15", "dop853"):
        spec_dict = {
            "schema_version": 2,
            "slug": f"test-a2-{method}",
            "template": "composable",
            "mode": "silent_sim",
            "duration_sec": 2.0,
            "fps": 24,
            "resolution": [540, 960],
            "timeline": {
                "kind": "integrated_clock",
                "start_yr": 0.0,
                "clock_schedule": [
                    {"t_sec": 0.0, "rate_yr_per_sec": period / 2.0, "label": "ORBIT CLOCK"},
                    {"t_sec": 2.0, "rate_yr_per_sec": period / 2.0, "label": "ORBIT CLOCK"},
                ],
            },
            "actors": [
                {
                    "id": "nb",
                    "kind": "nbody_group",
                    "bodies": ["Sun"],
                    "kernel": "de421",
                    "method": method,
                    "rtol": 1e-12,
                    "atol": 1e-14,
                    "primary_physics": {
                        "Sun": {"j2": 2.0e-7, "radius_au": 0.00465, "pn1": True}
                    },
                    "extra_bodies": [
                        {
                            "name": "HD20782b",
                            "semi_major_au": a,
                            "eccentricity": e,
                            "period_yr": period,
                            "m0_deg": 180.0,
                            "mass_msun": 1e-3,
                        }
                    ],
                }
            ],
            "scale_map": {"scheme": "solar_system_log_v1", "inner_scale": 4.0, "log_base": 1.0},
            "camera": {
                "rig": "continuous_orbit_pullback",
                "keyframes": [
                    {"t_sec": 0.0, "dist": 12.0, "elev_deg": 45.0, "azim_deg": -90.0, "target": "Sun"},
                    {"t_sec": 2.0, "dist": 12.0, "elev_deg": 45.0, "azim_deg": -90.0, "target": "Sun"},
                ],
            },
            "hud": {"mode": "minimal_readout"},
        }
        sub = tmp_path / method
        sub.mkdir()
        spec_path = sub / "spec.yaml"
        spec_path.write_text(yaml.safe_dump(spec_dict), encoding="utf-8")
        out_dir = sub / "out"
        summary = bake_film(spec_path, out_dir)
        assert summary["energy_drift_max"] < 1e-7
        assert summary["nbody_nb_n_steps"] > 0.0
        with np.load(out_dir / "truth_frames.npz", allow_pickle=False) as tr:
            pos_au = tr["actor_nb_pos_au"][:, 1, :]
            assert np.all(np.isfinite(pos_au))
            r_min = float(np.min(np.linalg.norm(pos_au, axis=1)))
            assert r_min < 0.08  # crosses near HD 20782 b periastron (0.0607 AU)
        pkg = json.loads((out_dir / "scene_package.json").read_text(encoding="utf-8"))
        assert pkg["actors"][0]["method"] == method
