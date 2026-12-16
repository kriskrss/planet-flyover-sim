"""Massless test-particle engine (Phase 3 A3).

Decouples the few massive bodies (float64, integrated with the A2
adaptive integrators) from 10^4-10^5 massless tracer particles stepped
with vectorized NumPy leapfrog kernels, O(M x N_test) per substep.
Particles are always crisp discrete points (decision-table Option 1B):
no smoke or fluid shading anywhere in this module, and every sampler
takes an explicit seed so a film's spec can declare `seed: <int>` and
its SCRIPT.md can carry the seed-ensemble disclosure line.

Units follow the house convention: AU, years, solar masses, with
G = G_AU_YR_MSUN unless the caller passes another G.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from sim_core.constants import G_AU_YR_MSUN
from sim_core.integrators import C_AU_PER_YR, PrimaryPhysics, dop853_nbody, ias15_nbody

DISCLOSURE_LINE = (
    "Particle ensembles in this film are seeded simulations "
    "(seed declared in the film's spec); individual particle paths are "
    "not observations."
)


# ---------------------------------------------------------------------------
# Kepler helpers
# ---------------------------------------------------------------------------


def elements_to_state(
    a: np.ndarray,
    e: np.ndarray,
    inc: np.ndarray,
    Om: np.ndarray,
    w: np.ndarray,
    nu: np.ndarray,
    mu: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Keplerian elements (arrays) to inertial state vectors.

    Angles in radians. Returns (pos, vel) each of shape (..., 3).
    """
    a = np.asarray(a, dtype=np.float64)
    e = np.asarray(e, dtype=np.float64)
    p = a * (1.0 - e * e)
    r = p / (1.0 + e * np.cos(nu))
    pos_pf = np.stack(
        [r * np.cos(nu), r * np.sin(nu), np.zeros_like(r)], axis=-1
    )
    sq = math.sqrt(mu) if np.ndim(mu) == 0 else np.sqrt(mu)
    vel_pf = np.stack(
        [
            -sq / np.sqrt(p) * np.sin(nu),
            sq / np.sqrt(p) * (e + np.cos(nu)),
            np.zeros_like(r),
        ],
        axis=-1,
    )

    def rot(v: np.ndarray, ang: np.ndarray, axis: int) -> np.ndarray:
        c, s = np.cos(ang), np.sin(ang)
        out = np.array(v, dtype=np.float64, copy=True)
        if axis == 2:  # z
            out[..., 0] = c * v[..., 0] - s * v[..., 1]
            out[..., 1] = s * v[..., 0] + c * v[..., 1]
        else:  # x
            out[..., 1] = c * v[..., 1] - s * v[..., 2]
            out[..., 2] = s * v[..., 1] + c * v[..., 2]
        return out

    def apply_all(v: np.ndarray) -> np.ndarray:
        v = rot(v, w, 2)
        v = rot(v, inc, 0)
        v = rot(v, Om, 2)
        return v

    return apply_all(pos_pf), apply_all(vel_pf)


def _solve_kepler(M: np.ndarray, e: np.ndarray) -> np.ndarray:
    """Vectorized Kepler equation solve (Newton, good to 1e-12)."""
    M = np.mod(M, 2.0 * math.pi)
    E = M + e * np.sin(M)
    for _ in range(50):
        dE = (E - e * np.sin(E) - M) / (1.0 - e * np.cos(E))
        E = E - dE
        if float(np.max(np.abs(dE))) < 1e-13:
            break
    return E


# ---------------------------------------------------------------------------
# Seeded samplers. Every sampler returns (pos, vel) of shape (N, 3).
# ---------------------------------------------------------------------------


def roche_lobe_radius(separation: float, m_secondary: float, m_primary: float) -> float:
    """Eggleton (1983) Roche-lobe radius of the secondary."""
    q = m_secondary / m_primary
    q23 = q ** (2.0 / 3.0)
    return separation * 0.49 * q23 / (0.6 * q23 + math.log1p(q ** (1.0 / 3.0)))


def sample_roche_rubble(
    rng: np.random.Generator,
    n: int,
    primary_pos: np.ndarray,
    secondary_pos: np.ndarray,
    secondary_vel: np.ndarray,
    m_primary: float,
    m_secondary: float,
    dispersion: float = 0.02,
) -> tuple[np.ndarray, np.ndarray]:
    """Rubble ellipsoid filling the secondary's Roche lobe.

    Positions are uniform in an ellipsoid with semi-axes
    (r_L, 0.8 r_L, 0.6 r_L) centred on the secondary, the long axis
    pointing at the primary. Velocities are the secondary's velocity
    plus a Gaussian dispersion scaled by `dispersion` times the
    secondary's orbital speed about the primary.
    """
    primary_pos = np.asarray(primary_pos, dtype=np.float64)
    secondary_pos = np.asarray(secondary_pos, dtype=np.float64)
    secondary_vel = np.asarray(secondary_vel, dtype=np.float64)
    sep_vec = secondary_pos - primary_pos
    sep = float(np.linalg.norm(sep_vec))
    r_l = roche_lobe_radius(sep, m_secondary, m_primary)
    x_axis = sep_vec / sep
    z_tmp = np.array([0.0, 0.0, 1.0])
    if abs(float(np.dot(x_axis, z_tmp))) > 0.9:
        z_tmp = np.array([0.0, 1.0, 0.0])
    y_axis = np.cross(z_tmp, x_axis)
    y_axis /= np.linalg.norm(y_axis)
    z_axis = np.cross(x_axis, y_axis)
    basis = np.stack([x_axis, y_axis, z_axis], axis=1)  # columns are axes
    # Uniform points in a unit ball, then scaled by the semi-axes.
    dirs = rng.normal(size=(n, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    radii = rng.random(n) ** (1.0 / 3.0)
    local = dirs * radii[:, None] * np.array([r_l, 0.8 * r_l, 0.6 * r_l])[None, :]
    pos = secondary_pos[None, :] + local @ basis.T
    v_scale = dispersion * float(np.linalg.norm(secondary_vel))
    vel = secondary_vel[None, :] + rng.normal(scale=max(v_scale, 1e-12), size=(n, 3))
    return pos, vel


def sample_tidal_envelope(
    rng: np.random.Generator,
    n: int,
    star_pos: np.ndarray,
    star_vel: np.ndarray,
    radius: float,
    stretch: float = 6.0,
    dispersion: float = 0.03,
) -> tuple[np.ndarray, np.ndarray]:
    """A star's envelope about to be tidally stretched.

    Gaussian ball of the given radius, elongated by `stretch` along the
    star's velocity direction (the leading-order shape of a tidal
    stream's seed). Velocities follow the star plus a small dispersion.
    """
    star_pos = np.asarray(star_pos, dtype=np.float64)
    star_vel = np.asarray(star_vel, dtype=np.float64)
    speed = float(np.linalg.norm(star_vel))
    along = star_vel / max(speed, 1e-30)
    raw = rng.normal(size=(n, 3))
    along_comp = (raw @ along)[:, None] * along[None, :]
    perp = raw - along_comp
    local = perp * radius + along_comp * (radius * stretch)
    pos = star_pos[None, :] + local
    vel = star_vel[None, :] + rng.normal(
        scale=max(dispersion * speed, 1e-12), size=(n, 3)
    )
    return pos, vel


def sample_resonant_belt(
    rng: np.random.Generator,
    n: int,
    mu: float,
    a_center: float,
    a_rel_width: float = 0.05,
    e_max: float = 0.15,
    incl_max_deg: float = 8.0,
) -> tuple[np.ndarray, np.ndarray]:
    """A belt of Keplerian orbits around a point mass mu.

    Semi-major axes uniform in a_center * (1 +/- a_rel_width),
    eccentricities uniform to e_max, inclinations uniform to
    incl_max_deg, all angles uniform. Mean anomalies uniform, so the
    belt is phase-mixed.
    """
    a = a_center * (1.0 + rng.uniform(-a_rel_width, a_rel_width, size=n))
    e = rng.uniform(0.0, e_max, size=n)
    inc = np.radians(rng.uniform(0.0, incl_max_deg, size=n))
    Om = rng.uniform(0.0, 2.0 * math.pi, size=n)
    w = rng.uniform(0.0, 2.0 * math.pi, size=n)
    M = rng.uniform(0.0, 2.0 * math.pi, size=n)
    E = _solve_kepler(M, e)
    nu = 2.0 * np.arctan2(
        np.sqrt(1.0 + e) * np.sin(E / 2.0), np.sqrt(1.0 - e) * np.cos(E / 2.0)
    )
    return elements_to_state(a, e, inc, Om, w, nu, mu)


def sample_lagrange_cloud(
    rng: np.random.Generator,
    n: int,
    primary_pos: np.ndarray,
    primary_vel: np.ndarray,
    secondary_pos: np.ndarray,
    secondary_vel: np.ndarray,
    side: int = 1,
    spread_frac: float = 0.03,
) -> tuple[np.ndarray, np.ndarray]:
    """A Trojan-style cloud around the L4 (side=+1) or L5 (side=-1) point.

    Particles share the secondary's semi-major axis with small
    eccentricities and sit at true longitude +/-60 degrees from it, so
    the cloud librates around the point. Assumes a near-circular
    secondary; the gravitational parameter about the primary is
    recovered from the secondary's state vectors.
    """
    primary_pos = np.asarray(primary_pos, dtype=np.float64)
    primary_vel = np.asarray(primary_vel, dtype=np.float64)
    secondary_pos = np.asarray(secondary_pos, dtype=np.float64)
    r_vec = secondary_pos - primary_pos
    v_vec = np.asarray(secondary_vel, dtype=np.float64) - primary_vel
    sep = float(np.linalg.norm(r_vec))
    h_vec = np.cross(r_vec, v_vec)
    axis = h_vec / float(np.linalg.norm(h_vec))
    u = r_vec / sep
    v_axis = np.cross(axis, u)
    # True Trojan start: every particle shares the secondary's
    # semi-major axis (so its period matches the pair's and there is no
    # secular shear), carries a small eccentricity, and sits at true
    # longitude +/-60 degrees from the secondary. Earlier starts failed
    # exactly here: a cloud placed geometrically at L4 on circular
    # orbits at assorted radii has assorted periods and shears along
    # the orbit within a few revolutions.
    # mu about the primary is recovered from the secondary's state
    # (exact for a circular secondary): mu = |v_sec|^2 * sep.
    mu = float(np.dot(v_vec, v_vec)) * sep
    theta = side * math.pi / 3.0 + rng.normal(scale=spread_frac, size=n)
    a_p = sep * (1.0 + rng.normal(scale=1e-4, size=n))
    e_p = np.abs(rng.normal(scale=0.015, size=n))
    varpi = rng.uniform(0.0, 2.0 * math.pi, size=n)
    nu = theta - varpi
    inc = np.abs(rng.normal(scale=math.radians(0.3), size=n))
    pos_l, vel_l = elements_to_state(
        a_p, e_p, inc, np.zeros(n), varpi, nu, mu
    )
    basis = np.stack([u, v_axis, axis], axis=1)  # columns: local x, y, z
    pos = primary_pos[None, :] + pos_l @ basis.T
    vel = primary_vel[None, :] + vel_l @ basis.T
    return pos, vel


def sample_comet_shell(
    rng: np.random.Generator,
    n: int,
    mu: float,
    q_min: float,
    q_max: float,
    e_min: float = 0.9,
    e_max: float = 0.999,
) -> tuple[np.ndarray, np.ndarray]:
    """An isotropic shell of near-parabolic comet orbits at perihelion.

    Perihelia uniform in [q_min, q_max], eccentricities uniform in
    [e_min, e_max], orbital orientations isotropic. Every comet starts
    at its perihelion point.
    """
    q = rng.uniform(q_min, q_max, size=n)
    e = rng.uniform(e_min, e_max, size=n)
    a = q / (1.0 - e)
    cos_i = rng.uniform(-1.0, 1.0, size=n)
    inc = np.arccos(cos_i)
    Om = rng.uniform(0.0, 2.0 * math.pi, size=n)
    w = rng.uniform(0.0, 2.0 * math.pi, size=n)
    nu = np.zeros(n)
    return elements_to_state(a, e, inc, Om, w, nu, mu)


# ---------------------------------------------------------------------------
# Integration
# ---------------------------------------------------------------------------


def _particle_accelerations(
    ppos: np.ndarray,
    mpos: np.ndarray,
    masses: np.ndarray,
    G: float,
    softening: float = 0.0,
    pvel: np.ndarray | None = None,
    mvel: np.ndarray | None = None,
    physics: dict[int, PrimaryPhysics] | None = None,
    c: float = C_AU_PER_YR,
) -> np.ndarray:
    """Accelerations of particles (N,3) from massive bodies (M,3)."""
    diff = mpos[None, :, :] - ppos[:, None, :]  # (N, M, 3)
    dist2 = np.sum(diff * diff, axis=-1)
    if softening > 0.0:
        dist2 = dist2 + softening * softening
    inv_dist3 = np.where(dist2 > 0.0, dist2 ** (-1.5), 0.0)
    acc = G * np.einsum("nm,nmk->nk", inv_dist3 * masses[None, :], diff)
    if not physics:
        return acc
    eps2 = softening * softening
    for p_idx, phys in physics.items():
        if phys.j2 == 0.0 and not phys.pn1:
            continue
        mu = G * float(masses[p_idx])
        rel = ppos - mpos[p_idx]
        r2 = np.sum(rel * rel, axis=-1) + eps2
        r2_safe = np.maximum(r2, 1e-30)
        r = np.sqrt(r2_safe)
        if phys.j2 != 0.0:
            if phys.radius <= 0.0:
                raise ValueError("PrimaryPhysics.radius must be > 0 when j2 != 0")
            z2_over_r2 = (rel[:, 2] * rel[:, 2]) / r2_safe
            fac = -1.5 * phys.j2 * (phys.radius * phys.radius) * mu / (r2_safe * r2_safe * r)
            acc[:, 0] += fac * (1.0 - 5.0 * z2_over_r2) * rel[:, 0]
            acc[:, 1] += fac * (1.0 - 5.0 * z2_over_r2) * rel[:, 1]
            acc[:, 2] += fac * (3.0 - 5.0 * z2_over_r2) * rel[:, 2]
        if phys.pn1:
            pv = pvel if pvel is not None else np.zeros_like(ppos)
            mv = mvel[p_idx] if mvel is not None else np.zeros(3, dtype=np.float64)
            vrel = pv - mv
            v2 = np.sum(vrel * vrel, axis=-1)
            rdotv = np.sum(rel * vrel, axis=-1)
            coef_pn = mu / (c * c * r2_safe * r)
            acc += coef_pn[:, None] * (
                (4.0 * mu / r - v2)[:, None] * rel + 4.0 * rdotv[:, None] * vrel
            )
    return acc


def _hermite_massive_subgrid(
    p0: np.ndarray,
    v0: np.ndarray,
    p1: np.ndarray,
    v1: np.ndarray,
    dt: float,
    n_sub: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Cubic Hermite interpolation of massive-body pos and vel across n_sub substeps."""
    s = np.linspace(0.0, 1.0, n_sub + 1, dtype=np.float64)[:, None, None]
    s2 = s * s
    s3 = s2 * s
    pos_sub = (
        (2.0 * s3 - 3.0 * s2 + 1.0) * p0[None, :, :]
        + (s3 - 2.0 * s2 + s) * (dt * v0[None, :, :])
        + (-2.0 * s3 + 3.0 * s2) * p1[None, :, :]
        + (s3 - s2) * (dt * v1[None, :, :])
    )
    inv_dt = 1.0 / dt
    vel_sub = (
        (6.0 * s2 - 6.0 * s) * inv_dt * (p0[None, :, :] - p1[None, :, :])
        + (3.0 * s2 - 4.0 * s + 1.0) * v0[None, :, :]
        + (3.0 * s2 - 2.0 * s) * v1[None, :, :]
    )
    return pos_sub, vel_sub


def integrate_test_particles(
    pos_m: np.ndarray,
    vel_m: np.ndarray,
    masses: np.ndarray,
    pos_p: np.ndarray,
    vel_p: np.ndarray,
    t_out: np.ndarray,
    G: float = G_AU_YR_MSUN,
    method: str = "ias15",
    rtol: float = 1e-11,
    atol: float = 1e-13,
    substeps_per_interval: int = 8,
    chunk: int = 20000,
    softening: float = 0.0,
    physics: dict[int, PrimaryPhysics] | None = None,
    c: float = C_AU_PER_YR,
    eta: float = 0.05,
    max_substeps: int = 512,
) -> dict[str, np.ndarray | float | int]:
    """Integrate massive bodies adaptively and tracers by symplectic leapfrog.

    Massive-body states at substep times are interpolated via cubic Hermite
    splines using both pos and vel from the adaptive integrator. Per-interval
    substeps refine automatically when dt_span / n_sub exceeds eta times the
    minimum tracer-massive-body dynamical timescale sqrt((r^2 + eps^2)^1.5 / mu).
    Particles are stepped with kick-drift-kick leapfrog, chunked so a
    10^5-particle cloud stays within ordinary memory.
    """
    pos_m = np.asarray(pos_m, dtype=np.float64)
    vel_m = np.asarray(vel_m, dtype=np.float64)
    masses = np.asarray(masses, dtype=np.float64)
    if len(masses) > 16:
        raise ValueError(f"integrate_test_particles supports at most 16 massive bodies, got {len(masses)}")
    ppos = np.asarray(pos_p, dtype=np.float64).copy()
    pvel = np.asarray(vel_p, dtype=np.float64).copy()
    t_arr = np.asarray(t_out, dtype=np.float64)
    n_times = len(t_arr)
    n_part = ppos.shape[0]
    soft = float(softening)
    eps2 = soft * soft
    has_pn1 = bool(physics and any(phys.pn1 for phys in physics.values()))

    if method == "ias15":
        massive = ias15_nbody(
            pos_m, vel_m, masses, t_arr, G=G, softening=soft, physics=physics,
            rtol=rtol, atol=atol, c=c,
        )
    elif method == "dop853":
        massive = dop853_nbody(
            pos_m, vel_m, masses, t_arr, G=G, softening=soft, physics=physics,
            rtol=rtol, atol=atol, c=c,
        )
    else:
        raise ValueError(f"Unknown massive-body method '{method}'")
    mpos_series = massive["pos"]
    mvel_series = massive["vel"]

    pos_series = np.empty((n_times, n_part, 3), dtype=np.float64)
    pos_series[0] = ppos
    max_substeps_used = max(1, int(substeps_per_interval))
    gm_arr = np.maximum(G * masses, 1e-30)

    for idx in range(n_times - 1):
        dt_span = float(t_arr[idx + 1] - t_arr[idx])
        if dt_span == 0.0:
            pos_series[idx + 1] = ppos
            continue
        p0, p1 = mpos_series[idx], mpos_series[idx + 1]
        v0, v1 = mvel_series[idx], mvel_series[idx + 1]
        n_sub = max(1, int(substeps_per_interval))
        if n_part > 0:
            p_mid = 0.5 * (p0 + p1) + 0.125 * dt_span * (v0 - v1)
            min_tdyn = math.inf
            for lo in range(0, n_part, chunk):
                hi = min(n_part, lo + chunk)
                pp_c = ppos[lo:hi]
                pv_c = pvel[lo:hi]
                for mp, pp_est in (
                    (p0, pp_c),
                    (p_mid, pp_c + (0.5 * dt_span) * pv_c),
                    (p1, pp_c + dt_span * pv_c),
                ):
                    diff = mp[None, :, :] - pp_est[:, None, :]
                    r2_min = np.min(np.sum(diff * diff, axis=-1) + eps2, axis=0)
                    td_m = np.sqrt((np.maximum(r2_min, 1e-30) ** 1.5) / gm_arr)
                    min_tdyn = min(min_tdyn, float(np.min(td_m)))
            if math.isfinite(min_tdyn) and min_tdyn > 0.0:
                req_sub = int(math.ceil(abs(dt_span) / max(float(eta) * min_tdyn, 1e-15)))
                n_sub = min(int(max_substeps), max(n_sub, req_sub))
        max_substeps_used = max(max_substeps_used, n_sub)
        h = dt_span / n_sub
        m_pos_sub, m_vel_sub = _hermite_massive_subgrid(p0, v0, p1, v1, dt_span, n_sub)

        for lo in range(0, n_part, chunk):
            hi = min(n_part, lo + chunk)
            pp_c = ppos[lo:hi]
            pv_c = pvel[lo:hi]
            acc_cached = (
                None
                if has_pn1
                else _particle_accelerations(
                    pp_c, m_pos_sub[0], masses, G, softening=soft,
                    pvel=pv_c, mvel=m_vel_sub[0], physics=physics, c=c,
                )
            )
            for sub in range(n_sub):
                acc_a = (
                    _particle_accelerations(
                        pp_c, m_pos_sub[sub], masses, G, softening=soft,
                        pvel=pv_c, mvel=m_vel_sub[sub], physics=physics, c=c,
                    )
                    if acc_cached is None
                    else acc_cached
                )
                pv_c += (0.5 * h) * acc_a
                pp_c += h * pv_c
                acc_b = _particle_accelerations(
                    pp_c, m_pos_sub[sub + 1], masses, G, softening=soft,
                    pvel=pv_c, mvel=m_vel_sub[sub + 1], physics=physics, c=c,
                )
                pv_c += (0.5 * h) * acc_b
                if not has_pn1:
                    acc_cached = acc_b
        pos_series[idx + 1] = ppos

    return {
        "t": t_arr,
        "massive_pos": mpos_series,
        "massive_vel": mvel_series,
        "pos": pos_series,
        "vel_final": pvel,
        "max_energy_drift": massive["max_energy_drift"],
        "max_substeps_used": max_substeps_used,
    }


def export_particles_npz(
    path: Path | str,
    pos_series: np.ndarray,
    vel_series: np.ndarray | None = None,
    ages: np.ndarray | None = None,
    pos_dtype: str = "float32",
) -> Path:
    """Write particles_scene.npz: compressed scene positions + attributes.

    pos is stored as float32 by default (float16 on request), velocity
    as float32 when given, age as float32 (zeros when not supplied).
    """
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    pos = np.asarray(pos_series)
    n_times, n_part = pos.shape[0], pos.shape[1]
    payload: dict[str, np.ndarray] = {
        "pos": pos.astype(np.float16 if pos_dtype == "float16" else np.float32),
    }
    if vel_series is not None:
        payload["vel"] = np.asarray(vel_series, dtype=np.float32)
    payload["age"] = (
        np.asarray(ages, dtype=np.float32)
        if ages is not None
        else np.zeros(n_part, dtype=np.float32)
    )
    payload["n_frames"] = np.array([n_times], dtype=np.int64)
    np.savez_compressed(out, **payload)
    return out
