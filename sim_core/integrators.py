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


def integrate_galactic_orbits(
    pos0_kpc: np.ndarray,
    vel0_kpc_myr: np.ndarray,
    t_myr: np.ndarray,
    potential: MilkyWayPotential | None = None,
    max_dt_myr: float = 0.02,
    method: str = "verlet",
) -> dict[str, np.ndarray | float]:
    """Symplectically integrate galactocentric orbits over an array of output times (Myr)."""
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

    for idx in range(n_times - 1):
        dt_span = float(t_arr[idx + 1] - t_arr[idx])
        if dt_span != 0.0:
            n_sub = max(1, int(math.ceil(abs(dt_span) / max_dt_myr)))
            dt = dt_span / n_sub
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
    }
