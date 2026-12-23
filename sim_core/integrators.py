"""Symplectic N-body and 3D Milky Way potential integrators."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from sim_core.constants import G_AU_YR_MSUN, G_KPC_MYR_MSUN, KMS_TO_KPC_PER_MYR

# 4th-order symplectic Yoshida integrator weights
_CBRT2 = 2.0 ** (1.0 / 3.0)
_W1 = 1.0 / (2.0 - _CBRT2)
_W0 = -_CBRT2 * _W1
_YOSHIDA_C = (_W1 / 2.0, (_W0 + _W1) / 2.0, (_W0 + _W1) / 2.0, _W1 / 2.0)
_YOSHIDA_D = (_W1, _W0, _W1)


def nbody_accelerations(
    pos: np.ndarray,
    masses: np.ndarray,
    G: float = G_AU_YR_MSUN,
    softening: float = 0.0,
) -> np.ndarray:
    """Compute Newtonian gravitational accelerations for N bodies of shape (N, 3)."""
    diff = pos[None, :, :] - pos[:, None, :]  # diff[i, j] = r_j - r_i
    dist2 = np.sum(diff * diff, axis=-1) + softening * softening
    np.fill_diagonal(dist2, np.inf)
    inv_dist3 = dist2 ** (-1.5)
    np.fill_diagonal(inv_dist3, 0.0)
    # a_i = G * sum_j m_j * (r_j - r_i) / |r_j - r_i|^3
    return G * np.einsum("ij,ijk->ik", inv_dist3 * masses[None, :], diff)


def nbody_energy(
    pos: np.ndarray,
    vel: np.ndarray,
    masses: np.ndarray,
    G: float = G_AU_YR_MSUN,
    softening: float = 0.0,
) -> float:
    """Compute total mechanical energy (kinetic plus potential) of an N-body system."""
    ke = 0.5 * float(np.sum(masses[:, None] * (vel * vel)))
    diff = pos[None, :, :] - pos[:, None, :]
    dist = np.sqrt(np.sum(diff * diff, axis=-1) + softening * softening)
    iu = np.triu_indices(len(masses), k=1)
    pair_masses = masses[iu[0]] * masses[iu[1]]
    pe = -G * float(np.sum(pair_masses / dist[iu]))
    return ke + pe


def nbody_angular_momentum(
    pos: np.ndarray,
    vel: np.ndarray,
    masses: np.ndarray,
) -> np.ndarray:
    """Compute total 3D angular momentum vector sum_i m_i (r_i x v_i)."""
    return np.sum(masses[:, None] * np.cross(pos, vel), axis=0)


def _run_nbody_symplectic(
    pos0: np.ndarray,
    vel0: np.ndarray,
    masses: np.ndarray,
    dt: float,
    n_steps: int,
    method: str,
    G: float,
    softening: float,
    record_every: int,
) -> dict[str, np.ndarray | float]:
    pos = np.asarray(pos0, dtype=np.float64).copy()
    vel = np.asarray(vel0, dtype=np.float64).copy()
    m = np.asarray(masses, dtype=np.float64)

    n_rec = (n_steps // record_every) + 1
    n_bodies = pos.shape[0]

    t_out = np.empty(n_rec, dtype=np.float64)
    pos_out = np.empty((n_rec, n_bodies, 3), dtype=np.float64)
    vel_out = np.empty((n_rec, n_bodies, 3), dtype=np.float64)
    e_out = np.empty(n_rec, dtype=np.float64)
    l_out = np.empty((n_rec, 3), dtype=np.float64)

    t_out[0] = 0.0
    pos_out[0] = pos
    vel_out[0] = vel
    e_out[0] = nbody_energy(pos, vel, m, G=G, softening=softening)
    l_out[0] = nbody_angular_momentum(pos, vel, m)

    acc = nbody_accelerations(pos, m, G=G, softening=softening) if method == "verlet" else None

    rec_idx = 1
    for step in range(1, n_steps + 1):
        if method == "verlet":
            vel += (0.5 * dt) * acc
            pos += dt * vel
            acc = nbody_accelerations(pos, m, G=G, softening=softening)
            vel += (0.5 * dt) * acc
        elif method == "yoshida4":
            pos += (_YOSHIDA_C[0] * dt) * vel
            vel += (_YOSHIDA_D[0] * dt) * nbody_accelerations(pos, m, G=G, softening=softening)
            pos += (_YOSHIDA_C[1] * dt) * vel
            vel += (_YOSHIDA_D[1] * dt) * nbody_accelerations(pos, m, G=G, softening=softening)
            pos += (_YOSHIDA_C[2] * dt) * vel
            vel += (_YOSHIDA_D[2] * dt) * nbody_accelerations(pos, m, G=G, softening=softening)
            pos += (_YOSHIDA_C[3] * dt) * vel
        else:
            raise ValueError(f"Unknown symplectic method '{method}'")

        if step % record_every == 0:
            t_out[rec_idx] = step * dt
            pos_out[rec_idx] = pos
            vel_out[rec_idx] = vel
            e_out[rec_idx] = nbody_energy(pos, vel, m, G=G, softening=softening)
            l_out[rec_idx] = nbody_angular_momentum(pos, vel, m)
            rec_idx += 1

    e0 = e_out[0]
    max_e_drift = float(np.max(np.abs(e_out - e0)) / max(abs(e0), 1e-30))
    l0_norm = float(np.linalg.norm(l_out[0]))
    max_l_drift = float(np.max(np.linalg.norm(l_out - l_out[0], axis=-1)) / max(l0_norm, 1e-30))

    return {
        "t": t_out,
        "pos": pos_out,
        "vel": vel_out,
        "energy": e_out,
        "angular_momentum": l_out,
        "max_energy_drift": max_e_drift,
        "max_angmom_drift": max_l_drift,
    }


def velocity_verlet_nbody(
    pos0: np.ndarray,
    vel0: np.ndarray,
    masses: np.ndarray,
    dt: float,
    n_steps: int,
    G: float = G_AU_YR_MSUN,
    softening: float = 0.0,
    record_every: int = 1,
) -> dict[str, np.ndarray | float]:
    """Integrate an N-body system with 2nd-order symplectic Velocity-Verlet."""
    return _run_nbody_symplectic(
        pos0, vel0, masses, dt, n_steps, "verlet", G, softening, record_every
    )


def yoshida4_nbody(
    pos0: np.ndarray,
    vel0: np.ndarray,
    masses: np.ndarray,
    dt: float,
    n_steps: int,
    G: float = G_AU_YR_MSUN,
    softening: float = 0.0,
    record_every: int = 1,
) -> dict[str, np.ndarray | float]:
    """Integrate an N-body system with 4th-order symplectic Yoshida."""
    return _run_nbody_symplectic(
        pos0, vel0, masses, dt, n_steps, "yoshida4", G, softening, record_every
    )


def integrate_nbody_at_times(
    pos0: np.ndarray,
    vel0: np.ndarray,
    masses: np.ndarray,
    t_yr: np.ndarray,
    max_dt_yr: float = 1.0 / 365.25,
    method: str = "yoshida4",
    G: float = G_AU_YR_MSUN,
    softening: float = 0.0,
) -> dict[str, np.ndarray | float]:
    """Integrate an N-body system across an arbitrary monotonic t_yr schedule."""
    t_arr = np.asarray(t_yr, dtype=np.float64)
    pos = np.asarray(pos0, dtype=np.float64).copy()
    vel = np.asarray(vel0, dtype=np.float64).copy()
    m = np.asarray(masses, dtype=np.float64)

    n_times = len(t_arr)
    n_bodies = pos.shape[0]
    pos_out = np.empty((n_times, n_bodies, 3), dtype=np.float64)
    vel_out = np.empty((n_times, n_bodies, 3), dtype=np.float64)
    e_out = np.empty(n_times, dtype=np.float64)
    l_out = np.empty((n_times, 3), dtype=np.float64)

    pos_out[0] = pos
    vel_out[0] = vel
    e_out[0] = nbody_energy(pos, vel, m, G=G, softening=softening)
    l_out[0] = nbody_angular_momentum(pos, vel, m)

    for idx in range(n_times - 1):
        dt_span = float(t_arr[idx + 1] - t_arr[idx])
        if dt_span != 0.0:
            n_sub = max(1, int(math.ceil(abs(dt_span) / max_dt_yr)))
            dt = dt_span / n_sub
            if method == "verlet":
                acc = nbody_accelerations(pos, m, G=G, softening=softening)
                for _ in range(n_sub):
                    vel += (0.5 * dt) * acc
                    pos += dt * vel
                    acc = nbody_accelerations(pos, m, G=G, softening=softening)
                    vel += (0.5 * dt) * acc
            elif method == "yoshida4":
                for _ in range(n_sub):
                    pos += (_YOSHIDA_C[0] * dt) * vel
                    vel += (_YOSHIDA_D[0] * dt) * nbody_accelerations(
                        pos, m, G=G, softening=softening
                    )
                    pos += (_YOSHIDA_C[1] * dt) * vel
                    vel += (_YOSHIDA_D[1] * dt) * nbody_accelerations(
                        pos, m, G=G, softening=softening
                    )
                    pos += (_YOSHIDA_C[2] * dt) * vel
                    vel += (_YOSHIDA_D[2] * dt) * nbody_accelerations(
                        pos, m, G=G, softening=softening
                    )
                    pos += (_YOSHIDA_C[3] * dt) * vel
            else:
                raise ValueError(f"Unknown symplectic method '{method}'")

        pos_out[idx + 1] = pos
        vel_out[idx + 1] = vel
        e_out[idx + 1] = nbody_energy(pos, vel, m, G=G, softening=softening)
        l_out[idx + 1] = nbody_angular_momentum(pos, vel, m)

    e0 = e_out[0]
    max_e_drift = float(np.max(np.abs(e_out - e0)) / max(abs(e0), 1e-30))
    l0_norm = float(np.linalg.norm(l_out[0]))
    max_l_drift = float(np.max(np.linalg.norm(l_out - l_out[0], axis=-1)) / max(l0_norm, 1e-30))

    return {
        "t": t_arr,
        "pos": pos_out,
        "vel": vel_out,
        "energy": e_out,
        "angular_momentum": l_out,
        "max_energy_drift": max_e_drift,
        "max_angmom_drift": max_l_drift,
    }


@dataclass(frozen=True)
class MilkyWayPotential:
    """Three-component axisymmetric Milky Way gravitational potential (kpc, Myr, Msun)."""

    # Hernquist bulge
    bulge_mass_msun: float = 5.0e9
    bulge_scale_kpc: float = 0.6
    # Miyamoto-Nagai disk
    disk_mass_msun: float = 6.8e10
    disk_a_kpc: float = 3.0
    disk_b_kpc: float = 0.28
    # NFW dark matter halo
    halo_mass_msun: float = 5.4e11
    halo_scale_kpc: float = 15.62

    def potential_and_acceleration(self, pos_kpc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (potential_kpc2_myr2, acceleration_kpc_myr2) for positions of shape (..., 3)."""
        pos = np.asarray(pos_kpc, dtype=np.float64)
        x = pos[..., 0]
        y = pos[..., 1]
        z = pos[..., 2]
        r2_cyl = x * x + y * y
        r2 = r2_cyl + z * z
        r = np.sqrt(np.maximum(r2, 1e-24))

        # Hernquist bulge
        r_ab = r + self.bulge_scale_kpc
        phi_b = -G_KPC_MYR_MSUN * self.bulge_mass_msun / r_ab
        dphi_dr_b = G_KPC_MYR_MSUN * self.bulge_mass_msun / (r_ab * r_ab)
        acc_b = -(dphi_dr_b / r)[..., None] * pos

        # Miyamoto-Nagai disk
        zb = np.sqrt(z * z + self.disk_b_kpc * self.disk_b_kpc)
        az = self.disk_a_kpc + zb
        d2 = r2_cyl + az * az
        d = np.sqrt(d2)
        phi_d = -G_KPC_MYR_MSUN * self.disk_mass_msun / d
        fac_d = -G_KPC_MYR_MSUN * self.disk_mass_msun / (d2 * d)
        acc_d = np.stack(
            [fac_d * x, fac_d * y, fac_d * z * (az / zb)],
            axis=-1,
        )

        # NFW halo
        ln1u = np.log1p(r / self.halo_scale_kpc)
        phi_h = -G_KPC_MYR_MSUN * self.halo_mass_msun * ln1u / r
        dphi_dr_h = G_KPC_MYR_MSUN * self.halo_mass_msun * (
            ln1u / r2 - 1.0 / (r * (r + self.halo_scale_kpc))
        )
        acc_h = -(dphi_dr_h / r)[..., None] * pos

        return phi_b + phi_d + phi_h, acc_b + acc_d + acc_h

    def potential(self, pos_kpc: np.ndarray) -> np.ndarray:
        """Return gravitational potential in kpc^2 / Myr^2."""
        phi, _ = self.potential_and_acceleration(pos_kpc)
        return phi

    def acceleration(self, pos_kpc: np.ndarray) -> np.ndarray:
        """Return gravitational acceleration in kpc / Myr^2."""
        _, acc = self.potential_and_acceleration(pos_kpc)
        return acc

    def specific_energy(self, pos_kpc: np.ndarray, vel_kpc_myr: np.ndarray) -> np.ndarray:
        """Return specific mechanical energy (kpc^2 / Myr^2) per body."""
        ke = 0.5 * np.sum(vel_kpc_myr * vel_kpc_myr, axis=-1)
        return ke + self.potential(pos_kpc)

    @staticmethod
    def z_angular_momentum(pos_kpc: np.ndarray, vel_kpc_myr: np.ndarray) -> np.ndarray:
        """Return specific z-component angular momentum Lz = x*vy - y*vx (axisymmetric invariant)."""
        return pos_kpc[..., 0] * vel_kpc_myr[..., 1] - pos_kpc[..., 1] * vel_kpc_myr[..., 0]

    def circular_speed_kms(self, r_kpc: float) -> float:
        """Return midplane circular orbital speed (km/s) at galactocentric radius r_kpc."""
        acc = self.acceleration(np.array([r_kpc, 0.0, 0.0], dtype=np.float64))
        v_kpc_myr = math.sqrt(r_kpc * abs(float(acc[0])))
        return v_kpc_myr / KMS_TO_KPC_PER_MYR


def _step_galactic(
    pos: np.ndarray,
    vel: np.ndarray,
    dt: float,
    n_sub: int,
    pot: MilkyWayPotential,
    method: str,
) -> tuple[np.ndarray, np.ndarray]:
    if method == "verlet":
        acc = pot.acceleration(pos)
        for _ in range(n_sub):
            vel += (0.5 * dt) * acc
            pos += dt * vel
            acc = pot.acceleration(pos)
            vel += (0.5 * dt) * acc
    elif method == "yoshida4":
        for _ in range(n_sub):
            pos += (_YOSHIDA_C[0] * dt) * vel
            vel += (_YOSHIDA_D[0] * dt) * pot.acceleration(pos)
            pos += (_YOSHIDA_C[1] * dt) * vel
            vel += (_YOSHIDA_D[1] * dt) * pot.acceleration(pos)
            pos += (_YOSHIDA_C[2] * dt) * vel
            vel += (_YOSHIDA_D[2] * dt) * pot.acceleration(pos)
            pos += (_YOSHIDA_C[3] * dt) * vel
    else:
        raise ValueError(f"Unknown galactic integration method '{method}'")
    return pos, vel


def galactic_substep_myr(
    dt_frame_myr: float,
    max_dt_myr: float = 0.02,
    min_dt_myr: float = 1e-6,
    frame_fraction: float = 0.05,
) -> float:
    """Adaptive Galactic substep for one output-frame interval.

    Rig v7 Phase 3: ``min(max_dt, max(min_dt, 0.05 * dt_frame))``.
    A log-time film starts with frame intervals of years, so early
    stellar encounters resolve at year-scale steps; late frames span
    megayears and the 0.02 Myr cap keeps the four-orbit Galactic
    shear accurate without a billion fixed steps. The floor stops a
    near-zero first interval from demanding an unbounded step count.
    """
    return float(min(float(max_dt_myr),
                     max(float(min_dt_myr),
                         float(frame_fraction) * abs(float(dt_frame_myr)))))


def integrate_galactic_orbits(
    pos0_kpc: np.ndarray,
    vel0_kpc_myr: np.ndarray,
    t_myr: np.ndarray,
    potential: MilkyWayPotential | None = None,
    max_dt_myr: float = 0.02,
    method: str = "verlet",
    adaptive: bool = False,
    min_dt_myr: float = 1e-6,
) -> dict[str, np.ndarray | float]:
    """Symplectically integrate galactocentric orbits over output times (Myr).

    With ``adaptive=True`` each frame interval substeps at
    :func:`galactic_substep_myr` instead of the fixed cap, so a
    log-time schedule resolves 40 kyr stellar flybys and still
    crosses 1 Gyr in seconds. The result reports the substep count
    and step range either way, so a bake can state what it ran.
    """
    pot = potential if potential is not None else MilkyWayPotential()
    t_arr = np.asarray(t_myr, dtype=np.float64)
    pos = np.asarray(pos0_kpc, dtype=np.float64).copy()
    vel = np.asarray(vel0_kpc_myr, dtype=np.float64).copy()

    if pos.ndim == 1:
        pos = pos[None, :]
        vel = vel[None, :]

    n_times = len(t_arr)
    n_bodies = pos.shape[0]
    pos_out = np.empty((n_times, n_bodies, 3), dtype=np.float64)
    vel_out = np.empty((n_times, n_bodies, 3), dtype=np.float64)
    e_out = np.empty((n_times, n_bodies), dtype=np.float64)
    lz_out = np.empty((n_times, n_bodies), dtype=np.float64)

    pos_out[0] = pos
    vel_out[0] = vel
    e_out[0] = pot.specific_energy(pos, vel)
    lz_out[0] = pot.z_angular_momentum(pos, vel)

    total_substeps = 0
    min_step = math.inf
    max_step = 0.0
    for idx in range(n_times - 1):
        dt_span = float(t_arr[idx + 1] - t_arr[idx])
        if dt_span != 0.0:
            cap = (galactic_substep_myr(dt_span, max_dt_myr, min_dt_myr)
                   if adaptive else float(max_dt_myr))
            n_sub = max(1, int(math.ceil(abs(dt_span) / cap)))
            dt = dt_span / n_sub
            total_substeps += n_sub
            min_step = min(min_step, abs(dt))
            max_step = max(max_step, abs(dt))
            pos, vel = _step_galactic(pos, vel, dt, n_sub, pot, method)

        pos_out[idx + 1] = pos
        vel_out[idx + 1] = vel
        e_out[idx + 1] = pot.specific_energy(pos, vel)
        lz_out[idx + 1] = pot.z_angular_momentum(pos, vel)

    e_rel = np.abs(e_out - e_out[0:1]) / np.maximum(np.abs(e_out[0:1]), 1e-30)
    lz_rel = np.abs(lz_out - lz_out[0:1]) / np.maximum(np.abs(lz_out[0:1]), 1e-30)

    return {
        "t_myr": t_arr,
        "pos_kpc": pos_out,
        "vel_kpc_myr": vel_out,
        "energy": e_out,
        "lz": lz_out,
        "max_energy_drift": float(np.max(e_rel)),
        "max_lz_drift": float(np.max(lz_rel)),
        "substeps": int(total_substeps),
        "min_step_myr": float(min_step if math.isfinite(min_step) else 0.0),
        "max_step_myr": float(max_step),
        "adaptive": bool(adaptive),
    }






# ---------------------------------------------------------------------------
# Phase 3 A2: adaptive high-order integrators with 1PN and J2 physics.
#
# Two adaptive engines share the state layout y = (pos.ravel(), vel.ravel())
# and the same result-dict shape as the symplectic integrators above:
#   dop853_nbody  - scipy DOP853 (8th order) with dense output.
#   ias15_nbody   - 8-stage Gauss-Radau collocation (order 15, the IAS15
#                   method family) with step-doubling error control.
# Optional per-primary physics (PrimaryPhysics) adds a J2 quadrupole term
# and a test-particle 1PN correction around flagged primaries. The 1PN
# term is applied to each orbiting body in the primary's rest frame; the
# primary's own 1PN back-reaction is neglected (documented limit, the
# standard test-particle form used for perihelion-precession work).
# ---------------------------------------------------------------------------

C_AU_PER_YR = 63241.07708426628  # speed of light, AU / yr


@dataclass(frozen=True)
class PrimaryPhysics:
    """Optional extra physics for one primary body, keyed by body index.

    j2:     dimensionless quadrupole moment (0 disables the J2 term).
    radius: equatorial radius in the position units of the integration;
            required when j2 != 0.
    pn1:    apply the 1PN correction to bodies orbiting this primary.
    pole:   unit spin-axis pole vector in the integration frame (e.g. IAU
            ICRF pole from ``sim_core.orientation.pole_vector``). Defaults
            to ``(0, 0, 1)`` for axis-aligned unit tests.
    """

    j2: float = 0.0
    radius: float = 0.0
    pn1: bool = False
    pole: tuple[float, float, float] = (0.0, 0.0, 1.0)


def _unit_pole(pole: tuple[float, float, float] | np.ndarray) -> np.ndarray:
    """Validate and normalize a 3D spin pole vector."""
    p = np.asarray(pole, dtype=np.float64)
    if p.shape != (3,) or not np.all(np.isfinite(p)):
        raise ValueError(f"PrimaryPhysics.pole must be a finite 3-vector, got {pole!r}")
    norm = float(np.linalg.norm(p))
    if norm <= 0.0:
        raise ValueError("PrimaryPhysics.pole must be non-zero")
    return p / norm


def _extra_physics_accelerations(
    pos: np.ndarray,
    vel: np.ndarray,
    masses: np.ndarray,
    G: float = G_AU_YR_MSUN,
    physics: dict[int, PrimaryPhysics] | None = None,
    c: float = C_AU_PER_YR,
) -> np.ndarray:
    """Non-Newtonian (J2 quadrupole with general pole + test-particle 1PN) accelerations."""
    pos = np.asarray(pos, dtype=np.float64)
    vel = np.asarray(vel, dtype=np.float64)
    m = np.asarray(masses, dtype=np.float64)
    acc = np.zeros_like(pos, dtype=np.float64)
    if not physics:
        return acc
    for p_idx, phys in physics.items():
        if phys.j2 == 0.0 and not phys.pn1:
            continue
        mu = G * float(m[p_idx])
        rel = pos - pos[p_idx]  # rel[i] = r_i - r_p
        r2 = np.sum(rel * rel, axis=-1)
        # The primary's own row has r = 0; use a safe denominator there
        # and zero its correction row explicitly before adding.
        r2_safe = np.where(r2 > 0.0, r2, 1.0)
        r = np.sqrt(r2_safe)
        if phys.j2 != 0.0:
            if phys.radius <= 0.0:
                raise ValueError("PrimaryPhysics.radius must be > 0 when j2 != 0")
            p_hat = _unit_pole(phys.pole)
            u = rel @ p_hat  # projection along the primary's ICRF spin pole
            u2_over_r2 = (u * u) / r2_safe
            fac = -1.5 * phys.j2 * (phys.radius * phys.radius) * mu / (r2_safe * r2_safe * r)
            # Exact -grad Phi_J2 for arbitrary spin pole p_hat:
            # a_J2 = fac * ((1 - 5 (r.p_hat)^2 / r^2) * r + 2 (r.p_hat) * p_hat)
            j2_corr = fac[:, None] * (
                (1.0 - 5.0 * u2_over_r2)[:, None] * rel
                + (2.0 * u)[:, None] * p_hat[None, :]
            )
            j2_corr[p_idx] = 0.0
            if float(m[p_idx]) > 0.0:
                j2_corr[p_idx] = -np.sum(m[:, None] * j2_corr, axis=0) / float(m[p_idx])
            acc = acc + j2_corr
        if phys.pn1:
            vrel = vel - vel[p_idx]
            v2 = np.sum(vrel * vrel, axis=-1)
            rdotv = np.sum(rel * vrel, axis=-1)
            coef_pn = mu / (c * c * r2_safe * r)  # mu / (c^2 r^3)
            pn1_corr = coef_pn[:, None] * (
                (4.0 * mu / r - v2)[:, None] * rel + 4.0 * rdotv[:, None] * vrel
            )
            pn1_corr[p_idx] = 0.0
            acc = acc + pn1_corr
    return acc


def extended_accelerations(
    pos: np.ndarray,
    vel: np.ndarray,
    masses: np.ndarray,
    G: float = G_AU_YR_MSUN,
    softening: float = 0.0,
    physics: dict[int, PrimaryPhysics] | None = None,
    c: float = C_AU_PER_YR,
) -> np.ndarray:
    """Newtonian accelerations plus J2 (arbitrary ICRF pole) and 1PN terms."""
    pos = np.asarray(pos, dtype=np.float64)
    vel = np.asarray(vel, dtype=np.float64)
    m = np.asarray(masses, dtype=np.float64)
    acc = nbody_accelerations(pos, m, G=G, softening=softening)
    if not physics:
        return acc
    return acc + _extra_physics_accelerations(pos, vel, m, G=G, physics=physics, c=c)


def generalized_energy(
    pos: np.ndarray,
    vel: np.ndarray,
    masses: np.ndarray,
    G: float = G_AU_YR_MSUN,
    softening: float = 0.0,
    physics: dict[int, PrimaryPhysics] | None = None,
    c: float = C_AU_PER_YR,
) -> float:
    """Generalized Hamiltonian energy including J2 and test-particle 1PN terms.

    Includes the Newtonian mechanical energy, the J2 quadrupole potential of
    flagged primaries along each primary's declared spin pole, and the
    harmonic-Schwarzschild test-particle 1PN energy correction
    sum_{i != p} (m_i / c^2) * (3/8 v_rel^4 + 3 mu/(2 r) v_rel^2 +
    mu^2 / (2 r^2)) for primaries with pn1=True.
    """
    e = nbody_energy(pos, vel, masses, G=G, softening=softening)
    if not physics:
        return e
    pos = np.asarray(pos, dtype=np.float64)
    vel = np.asarray(vel, dtype=np.float64)
    m = np.asarray(masses, dtype=np.float64)
    for p_idx, phys in physics.items():
        if phys.j2 == 0.0 and not phys.pn1:
            continue
        mu = G * float(m[p_idx])
        rel = pos - pos[p_idx]
        r2 = np.sum(rel * rel, axis=-1)
        r2_safe = np.where(r2 > 0.0, r2, 1.0)
        r = np.sqrt(r2_safe)
        if phys.j2 != 0.0:
            p_hat = _unit_pole(phys.pole)
            u = rel @ p_hat
            p2 = 0.5 * (3.0 * (u * u) / r2_safe - 1.0)
            phi_j2 = mu * phys.j2 * phys.radius * phys.radius * p2 / (r2_safe * r)
            phi_j2[p_idx] = 0.0
            e += float(np.sum(m * phi_j2))
        if phys.pn1:
            vrel = vel - vel[p_idx]
            v2 = np.sum(vrel * vrel, axis=-1)
            e_pn1 = (
                (3.0 / 8.0) * (v2 * v2)
                + (1.5 * mu / r) * v2
                + 0.5 * (mu * mu) / r2_safe
            ) / (c * c)
            e_pn1[p_idx] = 0.0
            e += float(np.sum(m * e_pn1))
    return e


def orbital_elements(
    rel_pos: np.ndarray, rel_vel: np.ndarray, mu: float
) -> dict[str, float]:
    """Keplerian elements of one body relative to a primary (mu = G*M)."""
    r_vec = np.asarray(rel_pos, dtype=np.float64)
    v_vec = np.asarray(rel_vel, dtype=np.float64)
    r = float(np.linalg.norm(r_vec))
    v2 = float(np.dot(v_vec, v_vec))
    energy = 0.5 * v2 - mu / r
    h_vec = np.cross(r_vec, v_vec)
    e_vec = np.cross(v_vec, h_vec) / mu - r_vec / r
    e = float(np.linalg.norm(e_vec))
    a = -mu / (2.0 * energy) if energy != 0.0 else math.inf
    period = 2.0 * math.pi * math.sqrt(abs(a) ** 3 / mu) if a > 0 else math.inf
    return {
        "a": float(a),
        "e": e,
        "energy": float(energy),
        "period": float(period),
        "r_peri": float(a * (1.0 - e)) if a > 0 else r,
        "r_ap": float(a * (1.0 + e)) if a > 0 else r,
        "h": h_vec,
        "e_vec": e_vec,
    }


def _state_rhs(
    y: np.ndarray,
    n_bodies: int,
    masses: np.ndarray,
    G: float,
    softening: float,
    physics: dict[int, PrimaryPhysics] | None,
    c: float,
) -> np.ndarray:
    pos = y[: 3 * n_bodies].reshape(n_bodies, 3)
    vel = y[3 * n_bodies :].reshape(n_bodies, 3)
    acc = extended_accelerations(
        pos, vel, masses, G=G, softening=softening, physics=physics, c=c
    )
    return np.concatenate([vel.ravel(), acc.ravel()])


def _pack_result(
    t_out: np.ndarray,
    y_out: np.ndarray,
    n_bodies: int,
    masses: np.ndarray,
    G: float,
    softening: float,
    physics: dict[int, PrimaryPhysics] | None,
    extra: dict[str, float],
    c: float = C_AU_PER_YR,
) -> dict[str, np.ndarray | float]:
    pos_out = y_out[:, : 3 * n_bodies].reshape(-1, n_bodies, 3)
    vel_out = y_out[:, 3 * n_bodies :].reshape(-1, n_bodies, 3)
    e_out = np.array(
        [
            generalized_energy(
                pos_out[i], vel_out[i], masses, G=G, softening=softening, physics=physics, c=c
            )
            for i in range(len(t_out))
        ]
    )
    l_out = np.array(
        [nbody_angular_momentum(pos_out[i], vel_out[i], masses) for i in range(len(t_out))]
    )
    e0 = e_out[0]
    max_e_drift = float(np.max(np.abs(e_out - e0)) / max(abs(e0), 1e-30))
    l0_norm = float(np.linalg.norm(l_out[0]))
    max_l_drift = float(np.max(np.linalg.norm(l_out - l_out[0], axis=-1)) / max(l0_norm, 1e-30))
    out: dict[str, np.ndarray | float] = {
        "t": t_out,
        "pos": pos_out,
        "vel": vel_out,
        "energy": e_out,
        "angular_momentum": l_out,
        "max_energy_drift": max_e_drift,
        "max_angmom_drift": max_l_drift,
    }
    out.update(extra)
    return out


def dop853_nbody(
    pos0: np.ndarray,
    vel0: np.ndarray,
    masses: np.ndarray,
    t_out: np.ndarray,
    G: float = G_AU_YR_MSUN,
    softening: float = 0.0,
    physics: dict[int, PrimaryPhysics] | None = None,
    rtol: float = 1e-12,
    atol: float = 1e-14,
    c: float = C_AU_PER_YR,
) -> dict[str, np.ndarray | float]:
    """Adaptive DOP853 integration sampled at the requested output times."""
    from scipy.integrate import solve_ivp

    pos = np.asarray(pos0, dtype=np.float64)
    vel = np.asarray(vel0, dtype=np.float64)
    m = np.asarray(masses, dtype=np.float64)
    n_bodies = pos.shape[0]
    t_arr = np.asarray(t_out, dtype=np.float64)
    y0 = np.concatenate([pos.ravel(), vel.ravel()])

    def fun(_t: float, y: np.ndarray) -> np.ndarray:
        return _state_rhs(y, n_bodies, m, G, softening, physics, c)

    if len(t_arr) <= 1 or float(t_arr[-1]) == float(t_arr[0]):
        y_out = np.tile(y0, (len(t_arr), 1))
        extra = {"n_steps": 0.0, "min_step": 0.0, "max_step": 0.0}
        return _pack_result(t_arr, y_out, n_bodies, m, G, softening, physics, extra, c=c)

    sol = solve_ivp(
        fun,
        (float(t_arr[0]), float(t_arr[-1])),
        y0,
        method="DOP853",
        dense_output=True,
        rtol=rtol,
        atol=atol,
    )
    if not sol.success:
        raise RuntimeError(f"DOP853 integration failed: {sol.message}")
    y_out = sol.sol(t_arr).T
    steps = np.diff(sol.t)
    extra = {
        "n_steps": float(len(steps)),
        "min_step": float(np.min(steps)) if len(steps) else 0.0,
        "max_step": float(np.max(steps)) if len(steps) else 0.0,
    }
    return _pack_result(t_arr, y_out, n_bodies, m, G, softening, physics, extra, c=c)


_RADAU_CACHE: dict[str, np.ndarray] = {}


def _radau_tableaux() -> tuple[np.ndarray, np.ndarray]:
    """8-stage Radau IIA nodes on [0, 1] and the collocation A matrix.

    Nodes are the roots of P_8(x) - P_7(x) mapped from [-1, 1] to [0, 1]
    (the 8th root is exactly 1). A_ij = integral_0^{c_i} l_j(s) ds with
    l_j the Lagrange basis on the nodes, evaluated via 16-point
    Gauss-Legendre quadrature (exact to machine precision for degree <= 31,
    avoiding monomial-basis conditioning loss). Order of the method is
    2*8 - 1 = 15.
    """
    if "A" in _RADAU_CACHE:
        return _RADAU_CACHE["c"], _RADAU_CACHE["A"]
    from numpy.polynomial import legendre as leg

    s = 8
    coef = np.zeros(s + 1)
    coef[s - 1] = -1.0
    coef[s] = 1.0
    roots_c = leg.legroots(coef)
    if float(np.max(np.abs(np.imag(roots_c)))) > 1e-12:
        raise RuntimeError("Radau nodes are not real")
    roots = np.real(roots_c)
    nodes = np.sort((roots + 1.0) / 2.0)
    nodes[-1] = 1.0
    gl_x, gl_w = leg.leggauss(16)
    A = np.empty((s, s), dtype=np.float64)
    for i in range(s):
        pts = 0.5 * nodes[i] * (gl_x + 1.0)
        w_scaled = 0.5 * nodes[i] * gl_w
        for j in range(s):
            others = np.delete(nodes, j)
            denom = float(np.prod(nodes[j] - others))
            vals = np.prod(pts[:, None] - others[None, :], axis=1) / denom
            A[i, j] = float(np.dot(w_scaled, vals))
    _RADAU_CACHE["c"] = nodes
    _RADAU_CACHE["A"] = A
    return nodes, A


def _radau_step(
    rhs,
    y0: np.ndarray,
    h: float,
    nodes: np.ndarray,
    A: np.ndarray,
    iter_tol: float = 1e-14,
    max_iter: int = 100,
) -> np.ndarray | None:
    """One Gauss-Radau collocation step; None if the iteration stalls."""
    s = len(nodes)
    f0 = rhs(y0)
    Y = y0[None, :] + (h * nodes)[:, None] * f0[None, :]
    for _ in range(max_iter):
        F = np.array([rhs(Y[i]) for i in range(s)])
        Y_new = y0[None, :] + h * (A @ F)
        corr = float(np.max(np.abs(Y_new - Y)))
        Y = Y_new
        if corr < iter_tol * (1.0 + float(np.max(np.abs(Y_new)))):
            break
    else:
        return None
    return Y[-1]


def rebound_available() -> bool:
    """Return True when the C99 REBOUND backend is importable."""
    try:
        import rebound  # noqa: F401
        return True
    except ImportError:
        return False


def rebound_nbody(
    pos0: np.ndarray,
    vel0: np.ndarray,
    masses: np.ndarray,
    t_out: np.ndarray,
    integrator: str = "ias15",
    G: float = G_AU_YR_MSUN,
    softening: float = 0.0,
    physics: dict[int, PrimaryPhysics] | None = None,
    c: float = C_AU_PER_YR,
    dt_init: float | None = None,
    record_steps: bool = True,
) -> dict[str, np.ndarray | float | str]:
    """C99 REBOUND N-body integration (IAS15 / WHFast / Mercurius).

    Runs the C99 REBOUND kernel at machine precision (``|dE/E0| < 1e-11`` on
    close encounters) with optional J2 (arbitrary ICRF spin pole) and 1PN
    corrections wired through ``sim.additional_forces``. Supports both forward
    and backward (e.g. trail pre-roll) monotonic ``t_out`` grids.
    """
    import rebound

    integ = str(integrator).strip().lower()
    if integ in ("rebound", "rebound_ias15"):
        integ = "ias15"
    if integ not in ("ias15", "whfast", "mercurius"):
        raise ValueError(
            f"Unknown REBOUND integrator {integrator!r}; expected ias15, whfast, or mercurius"
        )

    pos = np.asarray(pos0, dtype=np.float64)
    vel = np.asarray(vel0, dtype=np.float64)
    m = np.asarray(masses, dtype=np.float64)
    t_arr = np.asarray(t_out, dtype=np.float64)
    n_bodies = pos.shape[0]
    n_times = len(t_arr)

    if n_times <= 1 or float(t_arr[-1]) == float(t_arr[0]):
        y0 = np.concatenate([pos.ravel(), vel.ravel()])
        y_out = np.tile(y0, (n_times, 1))
        extra: dict[str, Any] = {
            "n_steps": 0.0,
            "min_step": 0.0,
            "max_step": 0.0,
            "step_sizes": np.array([0.0], dtype=np.float64),
            "backend": "rebound",
            "integrator": integ,
        }
        return _pack_result(t_arr, y_out, n_bodies, m, G, softening, physics, extra, c=c)

    # Validate active physics up front before launching the C99 loop.
    active_physics: dict[int, PrimaryPhysics] | None = None
    if physics:
        active_physics = {
            idx: phys
            for idx, phys in physics.items()
            if phys.j2 != 0.0 or phys.pn1
        }
        for phys in active_physics.values():
            if phys.j2 != 0.0:
                if phys.radius <= 0.0:
                    raise ValueError("PrimaryPhysics.radius must be > 0 when j2 != 0")
                _unit_pole(phys.pole)
        if not active_physics:
            active_physics = None

    sim = rebound.Simulation()
    sim.G = float(G)
    sim.softening = float(softening)
    sim.integrator = integ
    sim.t = float(t_arr[0])

    direction = 1.0 if float(t_arr[-1]) >= float(t_arr[0]) else -1.0
    if dt_init is not None:
        sim.dt = direction * abs(float(dt_init))
    else:
        span = abs(float(t_arr[-1] - t_arr[0]))
        sim.dt = direction * max(min(span / 100.0, 1e-3), 1e-9)

    for i in range(n_bodies):
        sim.add(
            m=float(m[i]),
            x=float(pos[i, 0]),
            y=float(pos[i, 1]),
            z=float(pos[i, 2]),
            vx=float(vel[i, 0]),
            vy=float(vel[i, 1]),
            vz=float(vel[i, 2]),
        )

    if active_physics is not None:
        has_pn1 = any(phys.pn1 for phys in active_physics.values())
        sim.force_is_velocity_dependent = 1 if has_pn1 else 0
        pos_buf = np.empty((n_bodies, 3), dtype=np.float64)
        vel_buf = np.empty((n_bodies, 3), dtype=np.float64)

        def _additional_forces(sim_ptr) -> None:
            s = sim_ptr.contents
            ps = s.particles
            for i in range(n_bodies):
                p = ps[i]
                pos_buf[i, 0] = p.x
                pos_buf[i, 1] = p.y
                pos_buf[i, 2] = p.z
                if has_pn1:
                    vel_buf[i, 0] = p.vx
                    vel_buf[i, 1] = p.vy
                    vel_buf[i, 2] = p.vz
            acc_extra = _extra_physics_accelerations(
                pos_buf, vel_buf, m, G=G, physics=active_physics, c=c
            )
            for i in range(n_bodies):
                p = ps[i]
                p.ax += float(acc_extra[i, 0])
                p.ay += float(acc_extra[i, 1])
                p.az += float(acc_extra[i, 2])

        sim.additional_forces = _additional_forces

    step_sizes: list[float] = []
    all_step_sizes: list[float] = []
    target_box = [float(t_arr[0])]
    if record_steps:
        def _heartbeat(sim_ptr) -> None:
            s = sim_ptr.contents
            dt_done = abs(float(s.dt_last_done))
            if dt_done > 0.0:
                all_step_sizes.append(dt_done)
                # Exclude exact-finish-time boundary slivers from min/max stats
                # so internal adaptive dynamic range reflects true step physics.
                tgt = target_box[0]
                if abs(float(s.t) - tgt) > 1e-12 * max(1.0, abs(tgt)):
                    step_sizes.append(dt_done)

        sim.heartbeat = _heartbeat

    pos_out = np.empty((n_times, n_bodies, 3), dtype=np.float64)
    vel_out = np.empty((n_times, n_bodies, 3), dtype=np.float64)
    pos_out[0] = pos
    vel_out[0] = vel

    exact_finish = 1 if integ != "whfast" else 0
    for k in range(1, n_times):
        target = float(t_arr[k])
        target_box[0] = target
        if target != float(sim.t):
            sim.integrate(target, exact_finish_time=exact_finish)
        ps = sim.particles
        for i in range(n_bodies):
            p = ps[i]
            pos_out[k, i, 0] = p.x
            pos_out[k, i, 1] = p.y
            pos_out[k, i, 2] = p.z
            vel_out[k, i, 0] = p.vx
            vel_out[k, i, 1] = p.vy
            vel_out[k, i, 2] = p.vz

    y_out = np.concatenate(
        [pos_out.reshape(n_times, 3 * n_bodies), vel_out.reshape(n_times, 3 * n_bodies)],
        axis=1,
    )
    steps_arr = np.array(
        step_sizes if step_sizes else (all_step_sizes if all_step_sizes else [0.0]),
        dtype=np.float64,
    )
    extra = {
        "n_steps": float(sim.steps_done),
        "min_step": float(np.min(steps_arr)),
        "max_step": float(np.max(steps_arr)),
        "step_sizes": steps_arr,
        "backend": "rebound",
        "integrator": integ,
    }
    return _pack_result(t_arr, y_out, n_bodies, m, G, softening, active_physics, extra, c=c)


def _ias15_nbody_python(
    pos0: np.ndarray,
    vel0: np.ndarray,
    masses: np.ndarray,
    t_out: np.ndarray,
    G: float = G_AU_YR_MSUN,
    softening: float = 0.0,
    physics: dict[int, PrimaryPhysics] | None = None,
    rtol: float = 1e-12,
    atol: float = 1e-14,
    c: float = C_AU_PER_YR,
    h_init: float | None = None,
) -> dict[str, np.ndarray | float]:
    """Pure-Python Order-15 Gauss-Radau (IAS15-family) reference implementation."""
    pos = np.asarray(pos0, dtype=np.float64)
    vel = np.asarray(vel0, dtype=np.float64)
    m = np.asarray(masses, dtype=np.float64)
    n_bodies = pos.shape[0]
    t_arr = np.asarray(t_out, dtype=np.float64)
    nodes, A = _radau_tableaux()

    def rhs(y: np.ndarray) -> np.ndarray:
        return _state_rhs(y, n_bodies, m, G, softening, physics, c)

    y = np.concatenate([pos.ravel(), vel.ravel()])
    y_rows = [y.copy()]
    step_sizes: list[float] = []
    all_step_sizes: list[float] = []
    t_cur = float(t_arr[0])
    h = float(h_init) if h_init else max(abs(float(t_arr[-1] - t_arr[0])) / 64.0, 1e-12)

    for target in t_arr[1:]:
        t_prev = t_cur
        target = float(target)
        while t_cur < target - 1e-15:
            rem = target - t_cur
            clipped = h > rem + 1e-15
            h_step = rem if clipped else h
            is_sliver = clipped and (t_cur > t_prev + 1e-15)
            y_full = _radau_step(rhs, y, h_step, nodes, A)
            y_half = None
            if y_full is not None:
                y_mid = _radau_step(rhs, y, h_step / 2.0, nodes, A)
                if y_mid is not None:
                    y_half = _radau_step(rhs, y_mid, h_step / 2.0, nodes, A)
            if y_full is None or y_half is None:
                h = h_step * 0.5
                if h < 1e-15:
                    raise RuntimeError("IAS15 step size underflow")
                continue
            scale = atol + rtol * np.maximum(np.abs(y), np.abs(y_half))
            err = float(np.max(np.abs(y_half - y_full) / scale)) / (2.0**15 - 1.0)
            if err <= 1.0:
                y = y_half + (y_half - y_full) / (2.0**15 - 1.0)
                t_cur += h_step
                all_step_sizes.append(h_step)
                if not is_sliver:
                    step_sizes.append(h_step)
            factor = 0.9 * (1.0 / max(err, 1e-16)) ** (1.0 / 16.0)
            if err <= 1.0 and clipped:
                # Preserve the unclipped proposal so frame boundaries do not crush h.
                h = max(h, h_step * float(min(5.0, max(0.2, factor))))
            else:
                h = h_step * float(min(5.0, max(0.2, factor)))
            if h < 1e-15:
                raise RuntimeError("IAS15 step size underflow")
        y_rows.append(y.copy())

    steps = np.array(
        step_sizes if step_sizes else (all_step_sizes if all_step_sizes else [0.0])
    )
    extra: dict[str, Any] = {
        "n_steps": float(len(all_step_sizes)),
        "min_step": float(np.min(steps)),
        "max_step": float(np.max(steps)),
        "step_sizes": steps,
        "backend": "python",
        "integrator": "radau15_python",
    }
    return _pack_result(
        t_arr, np.array(y_rows), n_bodies, m, G, softening, physics, extra, c=c
    )


def ias15_nbody(
    pos0: np.ndarray,
    vel0: np.ndarray,
    masses: np.ndarray,
    t_out: np.ndarray,
    G: float = G_AU_YR_MSUN,
    softening: float = 0.0,
    physics: dict[int, PrimaryPhysics] | None = None,
    rtol: float = 1e-12,
    atol: float = 1e-14,
    c: float = C_AU_PER_YR,
    h_init: float | None = None,
    backend: str = "rebound",
) -> dict[str, np.ndarray | float]:
    """Order-15 Gauss-Radau (IAS15) adaptive N-body integration.

    Defaults to the C99 REBOUND IAS15 backend (``backend="rebound"``) for
    machine-precision close-encounter conservation (``|dE/E0| < 1e-11``) and
    >=20x bake speedup. Pass ``backend="python"`` to run the pure-Python
    8-stage Radau IIA reference implementation.
    """
    if backend == "rebound":
        return rebound_nbody(
            pos0,
            vel0,
            masses,
            t_out,
            integrator="ias15",
            G=G,
            softening=softening,
            physics=physics,
            c=c,
            dt_init=h_init,
        )
    if backend == "python":
        return _ias15_nbody_python(
            pos0,
            vel0,
            masses,
            t_out,
            G=G,
            softening=softening,
            physics=physics,
            rtol=rtol,
            atol=atol,
            c=c,
            h_init=h_init,
        )
    raise ValueError(f"Unknown IAS15 backend {backend!r}; expected 'rebound' or 'python'")


def integrate_adaptive_at_times(
    pos0: np.ndarray,
    vel0: np.ndarray,
    masses: np.ndarray,
    t_yr: np.ndarray,
    method: str = "ias15",
    G: float = G_AU_YR_MSUN,
    softening: float = 0.0,
    physics: dict[int, PrimaryPhysics] | None = None,
    rtol: float = 1e-12,
    atol: float = 1e-14,
    c: float = C_AU_PER_YR,
    backend: str = "rebound",
) -> dict[str, np.ndarray | float]:
    """Adaptive N-body integration (ias15, rebound/rebound_ias15/mercurius/whfast, dop853)."""
    if method == "ias15":
        return ias15_nbody(
            pos0, vel0, masses, t_yr, G=G, softening=softening,
            physics=physics, rtol=rtol, atol=atol, c=c, backend=backend,
        )
    if method in ("rebound", "rebound_ias15", "mercurius", "whfast"):
        return rebound_nbody(
            pos0, vel0, masses, t_yr, integrator=method, G=G,
            softening=softening, physics=physics, c=c,
        )
    if method == "dop853":
        return dop853_nbody(
            pos0, vel0, masses, t_yr, G=G, softening=softening,
            physics=physics, rtol=rtol, atol=atol, c=c,
        )
    raise ValueError(f"Unknown adaptive method '{method}'")
