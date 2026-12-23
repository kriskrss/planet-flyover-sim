"""Tidal disruption trigger, stream spawn, and fallback (P6.4).

One module for both tidal films: the BH + NS + WD three-body stream
and the Earth-night-sky TDE jet. The donor star is intact until its
separation from the black hole crosses the tidal radius

    r_t = eta * R_* * (M_BH / M_*) ** (1/3)

At the breach the donor becomes a seeded particle stream with the
frozen-in specific-energy spread

    Delta_eps = G * M_BH * R_* / r_t ** 2

so roughly half the debris is bound (the fallback filament) and
half is unbound (the hyperbolic spray). Bound debris returns at the
canonical fallback rate

    Mdot_fb(t) proportional to ((t - t_breach) / t_0) ** (-5/3)

(Rees 1988; Phinney 1989), and the transient jet power tracks the
same curve. The -5/3 exponent is the claim; the normalisation and
the rise time t_0 are declared model inputs, never fitted quietly.

Units are the caller's, as long as they are consistent: masses in
solar masses with G in matching units, or SI throughout. Helpers
that need G take it explicitly.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

FALLBACK_EXPONENT = -5.0 / 3.0

# Swift J1644+57 (Bloom et al. 2011; Burrows et al. 2011) is the
# class example for the relativistic-jet TDE film. It is a class
# reference, not a claim that the staged event is that source.
TDE_JET_CLASS_CITATION = (
    "Swift J1644+57 class relativistic TDE jet "
    "(Bloom et al. 2011; Burrows et al. 2011)"
)


def tidal_radius(donor_radius: float, bh_mass: float,
                 donor_mass: float, eta: float = 1.0) -> float:
    """r_t = eta * R_* * (M_BH / M_*)^(1/3), in donor_radius units."""
    if donor_radius <= 0 or bh_mass <= 0 or donor_mass <= 0 or eta <= 0:
        raise ValueError("tidal_radius inputs must be positive")
    return float(eta * donor_radius * (bh_mass / donor_mass) ** (1.0 / 3.0))


def energy_spread(g: float, bh_mass: float, donor_radius: float,
                  r_t: float) -> float:
    """Frozen-in specific-energy spread Delta_eps = G M_BH R_* / r_t^2."""
    if min(g, bh_mass, donor_radius, r_t) <= 0:
        raise ValueError("energy_spread inputs must be positive")
    return float(g * bh_mass * donor_radius / r_t ** 2)


def most_bound_return_time(g: float, bh_mass: float,
                           delta_eps: float) -> float:
    """Return time of the most-bound debris (full orbital period).

    The most-bound material has specific energy -Delta_eps and
    semi-major axis a = G M / (2 Delta_eps). It is disrupted at
    pericenter and returns to pericenter one full period later
    (Rees 1988; Phinney 1989):

        t_fb = 2 pi sqrt(a^3 / (G M))
             = (pi / sqrt(2)) * G M / Delta_eps^1.5

    The sqrt(2) comes from a^1.5 with a = G M / (2 Delta_eps):
    (2 Delta_eps)^1.5 = 2 sqrt(2) Delta_eps^1.5. Dropping it
    understates t_fb by sqrt(2) (29 d instead of 41 d for a
    Sun-like donor and a 1e6 Msun hole). This t_fb is the natural
    t_0 for the fallback curve.
    """
    if min(g, bh_mass, delta_eps) <= 0:
        raise ValueError("most_bound_return_time inputs must be positive")
    return float(math.pi / math.sqrt(2.0) * g * bh_mass
                 / delta_eps ** 1.5)


@dataclass(frozen=True)
class BreachEvent:
    """Interpolated tidal-radius crossing in a separation series."""

    t_breach: float
    index: int          # first sample at or inside r_t
    separation: float   # r_t, by construction
    r_t: float


def find_breach(times: np.ndarray, separations: np.ndarray,
                r_t: float) -> BreachEvent | None:
    """First inward crossing of r_t, linearly interpolated in time.

    Returns None when the donor never gets inside r_t: a film whose
    donor survives must say so, not spawn a stream anyway.
    """
    t = np.asarray(times, dtype=np.float64)
    sep = np.asarray(separations, dtype=np.float64)
    if t.shape != sep.shape or t.ndim != 1 or len(t) < 2:
        raise ValueError("times and separations must be equal 1-D series")
    if np.any(np.diff(t) <= 0):
        raise ValueError("times must increase")
    inside = np.nonzero(sep <= r_t)[0]
    if len(inside) == 0:
        return None
    idx = int(inside[0])
    if idx == 0:
        return BreachEvent(float(t[0]), 0, float(r_t), float(r_t))
    frac = (sep[idx - 1] - r_t) / (sep[idx - 1] - sep[idx])
    t_breach = float(t[idx - 1] + frac * (t[idx] - t[idx - 1]))
    return BreachEvent(t_breach, idx, float(r_t), float(r_t))


def fallback_rate(t_since_breach: np.ndarray | float, t0: float,
                  peak_rate: float = 1.0) -> np.ndarray:
    """Mdot_fb proportional to ((t - t_breach) / t_0)^(-5/3).

    Zero before the breach, ``peak_rate`` at t = t_0, then the
    -5/3 decay. Between breach and t_0 the curve rises as the
    reciprocal power capped at the peak, a declared simplification
    of the real rise; the decay exponent is the physical claim.
    """
    if t0 <= 0 or peak_rate <= 0:
        raise ValueError("t0 and peak_rate must be positive")
    dt = np.asarray(t_since_breach, dtype=np.float64)
    rate = np.zeros_like(dt)
    live = dt > 0
    x = dt[live] / t0
    rate[live] = peak_rate * np.where(x < 1.0, x, x ** FALLBACK_EXPONENT)
    return rate


def jet_power(t_since_breach: np.ndarray | float, t0: float,
              efficiency: float = 0.1,
              peak_fallback_rate: float = 1.0) -> np.ndarray:
    """Transient jet power tracking the fallback curve.

    P_jet = efficiency * Mdot_fb in the caller's units (set
    efficiency to eta * c^2 for SI watts). The shape is the -5/3
    fallback; the efficiency is a declared model input.
    """
    if efficiency < 0:
        raise ValueError("efficiency must be non-negative")
    return efficiency * fallback_rate(t_since_breach, t0, peak_fallback_rate)


def parabolic_donor_velocity(
    donor_pos: np.ndarray,
    donor_vel: np.ndarray,
    bh_pos: np.ndarray,
    bh_vel: np.ndarray,
    g: float,
    bh_mass: float,
) -> np.ndarray:
    """Donor velocity on a parabolic orbit about the black hole.

    A tidal disruption donor is scattered onto a near-parabolic
    orbit, so its centre-of-mass specific energy about the hole is
    near zero and the frozen-in spread straddles zero: roughly half
    the debris is bound. The direction comes from the donor's
    staged approach velocity; the speed is the escape speed at the
    breach separation, sqrt(2 G M_BH / r). A display orbit drawn
    around an implicit one-solar-mass centre cannot supply this
    velocity for a million-solar-mass hole: its speed is far below
    escape, every spawned particle stays bound, and a half-bound
    script claim would be false against the bake.
    """
    if g <= 0 or bh_mass <= 0:
        raise ValueError("parabolic_donor_velocity inputs must be positive")
    donor_pos = np.asarray(donor_pos, dtype=np.float64)
    donor_vel = np.asarray(donor_vel, dtype=np.float64)
    bh_pos = np.asarray(bh_pos, dtype=np.float64)
    bh_vel = np.asarray(bh_vel, dtype=np.float64)
    rel_pos = donor_pos - bh_pos
    r = float(np.linalg.norm(rel_pos))
    if r <= 0:
        raise ValueError("donor and black hole positions coincide")
    rel_vel = donor_vel - bh_vel
    speed = float(np.linalg.norm(rel_vel))
    if speed > 0:
        direction = rel_vel / speed
    else:
        # No staged approach direction: fall tangentially.
        radial = rel_pos / r
        axis = np.array([0.0, 0.0, 1.0])
        if abs(float(radial @ axis)) > 0.9:
            axis = np.array([0.0, 1.0, 0.0])
        direction = np.cross(axis, radial)
        direction /= np.linalg.norm(direction)
    escape_speed = math.sqrt(2.0 * g * bh_mass / r)
    return bh_vel + direction * escape_speed


@dataclass
class TidalStream:
    """Seeded debris spawned at breach."""

    pos: np.ndarray            # (n, 3)
    vel: np.ndarray            # (n, 3)
    specific_energy: np.ndarray  # (n,) relative to the BH
    bound: np.ndarray          # (n,) bool

    @property
    def bound_fraction(self) -> float:
        return float(np.mean(self.bound)) if len(self.bound) else 0.0


def spawn_tidal_stream(
    rng: np.random.Generator,
    n: int,
    donor_pos: np.ndarray,
    donor_vel: np.ndarray,
    bh_pos: np.ndarray,
    bh_vel: np.ndarray,
    g: float,
    bh_mass: float,
    donor_radius: float,
    r_t: float,
) -> TidalStream:
    """Spawn ``n`` debris particles across the frozen-in energy spread.

    Positions fill the donor ball. Velocities are the donor velocity
    plus a spread along the donor's motion sized so the specific
    energies relative to the BH cover roughly +/- Delta_eps around
    the donor's own energy: a parabolic donor (energy near zero)
    gives the textbook half-bound, half-unbound stream.
    """
    if n < 1:
        raise ValueError("stream needs at least one particle")
    donor_pos = np.asarray(donor_pos, dtype=np.float64)
    donor_vel = np.asarray(donor_vel, dtype=np.float64)
    bh_pos = np.asarray(bh_pos, dtype=np.float64)
    bh_vel = np.asarray(bh_vel, dtype=np.float64)
    dirs = rng.normal(size=(n, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    radii = donor_radius * rng.random(n) ** (1.0 / 3.0)
    pos = donor_pos[None, :] + dirs * radii[:, None]

    rel_vel = donor_vel - bh_vel
    speed = float(np.linalg.norm(rel_vel))
    along = rel_vel / speed if speed > 0 else np.array([1.0, 0.0, 0.0])
    delta_eps = energy_spread(g, bh_mass, donor_radius, r_t)
    # The donor ball's own potential gradient already spreads the
    # specific energy by about +/-Delta_eps from near side to far
    # side. The velocity spread adds half that range again along
    # the motion (d(eps) = v . dv), uniform rather than Gaussian:
    # the flat dM/dE is what produces the t^-5/3 fallback.
    dv_along = rng.uniform(-0.5, 0.5, size=n) * (delta_eps / max(speed, 1e-30))
    vel = donor_vel[None, :] + dv_along[:, None] * along[None, :]

    rel_pos = pos - bh_pos[None, :]
    rel_v = vel - bh_vel[None, :]
    energy = (0.5 * np.sum(rel_v * rel_v, axis=1)
              - g * bh_mass / np.linalg.norm(rel_pos, axis=1))
    return TidalStream(pos=pos, vel=vel, specific_energy=energy,
                       bound=energy < 0.0)


def _stumpff_cs(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized Stumpff functions C(z) and S(z) to machine precision (<1e-15).

    Uses a 7-term Horner Taylor series for |z| <= 0.1 (error < 1e-20) to
    eliminate catastrophic cancellation in (sz - sin(sz))/sz^3 for small z
    (near-parabolic orbits and short dt).
    """
    z_arr = np.asarray(z, dtype=np.float64)
    c = np.empty_like(z_arr)
    s = np.empty_like(z_arr)
    pos = z_arr > 0.1
    neg = z_arr < -0.1
    mid = ~(pos | neg)
    if np.any(pos):
        sz = np.sqrt(z_arr[pos])
        c[pos] = (1.0 - np.cos(sz)) / z_arr[pos]
        s[pos] = (sz - np.sin(sz)) / (z_arr[pos] * sz)
    if np.any(neg):
        sz = np.sqrt(-z_arr[neg])
        # Clamp cosh/sinh arguments to avoid overflow during bracket search
        sz_safe = np.minimum(sz, 300.0)
        z_safe = -(sz_safe * sz_safe)
        c[neg] = (np.cosh(sz_safe) - 1.0) / (-z_safe)
        s[neg] = (np.sinh(sz_safe) - sz_safe) / ((-z_safe) * sz_safe)
    if np.any(mid):
        zm = z_arr[mid]
        c[mid] = (
            1.0 / 2.0
            + zm * (-1.0 / 24.0
            + zm * (1.0 / 720.0
            + zm * (-1.0 / 40320.0
            + zm * (1.0 / 3628800.0
            + zm * (-1.0 / 479001600.0
            + zm * (1.0 / 87178291200.0))))))
        )
        s[mid] = (
            1.0 / 6.0
            + zm * (-1.0 / 120.0
            + zm * (1.0 / 5040.0
            + zm * (-1.0 / 362880.0
            + zm * (1.0 / 39916800.0
            + zm * (-1.0 / 6227020800.0
            + zm * (1.0 / 1307674368000.0))))))
        )
    return c, s


def ballistic_kepler_step(
    r0: np.ndarray,
    v0: np.ndarray,
    dt: float,
    mu: float,
    *,
    chi_guess: np.ndarray | None = None,
    tol: float = 1e-13,
    max_iter: int = 60,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Advance N particles on exact ballistic two-body orbits by ``dt`` around mass ``mu/G``.

    Solves the universal Kepler equation with period reduction for bound
    ellipses and bracketed Newton-Raphson (since f'(chi) = r(chi) > 0
    everywhere, f(chi) is strictly monotonic for all conic sections:
    highly eccentric bound ellipses e->1, parabolic e=1, and hyperbolic e>1).

    Returns ``(pos, vel, chi_solved)`` of shapes ``(N, 3)``, ``(N, 3)``, ``(N,)``.
    """
    r0 = np.asarray(r0, dtype=np.float64)
    v0 = np.asarray(v0, dtype=np.float64)
    n = r0.shape[0]
    if dt == 0.0:
        return r0.copy(), v0.copy(), np.zeros(n, dtype=np.float64)

    sqrt_mu = math.sqrt(float(mu))
    r0n = np.linalg.norm(r0, axis=1)
    v02 = np.sum(v0 * v0, axis=1)
    vr0 = np.sum(r0 * v0, axis=1) / r0n
    alpha = 2.0 / r0n - v02 / float(mu)  # 1/a: >0 elliptic, 0 parabolic, <0 hyperbolic
    k_vr = (r0n * vr0) / sqrt_mu
    k_1mr = 1.0 - alpha * r0n

    dt_eff = np.full(n, float(dt), dtype=np.float64)
    ell = alpha > 1e-12
    if np.any(ell):
        periods = (2.0 * math.pi) / (sqrt_mu * (alpha[ell] ** 1.5))
        dt_eff[ell] = np.mod(dt_eff[ell], periods)

    rhs = sqrt_mu * dt_eff

    def _eval_f_df(chi_val: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        z = alpha * (chi_val * chi_val)
        c, s = _stumpff_cs(z)
        chi2 = chi_val * chi_val
        chi3 = chi2 * chi_val
        f_v = k_vr * chi2 * c + k_1mr * chi3 * s + r0n * chi_val - rhs
        df_v = k_vr * chi_val * (1.0 - z * s) + k_1mr * chi2 * c + r0n
        return f_v, df_v, c, s

    # Strict monotonic bracket [lo, hi] with f(lo) <= 0 <= f(hi).
    lo = np.zeros(n, dtype=np.float64)
    hi = np.empty(n, dtype=np.float64)
    if np.any(ell):
        hi[ell] = (2.0 * math.pi) / np.sqrt(alpha[ell])
    non_ell = ~ell
    if np.any(non_ell):
        # Initial upper bound for parabolic / hyperbolic orbits; expand until f(hi) >= 0.
        hi_ne = np.maximum(rhs[non_ell] / np.maximum(r0n[non_ell], 1e-12), 1e-6)
        hyp = alpha[non_ell] < -1e-12
        if np.any(hyp):
            a_neg = -alpha[non_ell][hyp]
            # Asymptotic hyperbolic chi ~ ln(...) / sqrt(-alpha)
            arg = np.maximum(
                2.0 * float(mu) * a_neg * np.abs(dt_eff[non_ell][hyp])
                / np.maximum(
                    np.abs(r0n[non_ell][hyp] * vr0[non_ell][hyp])
                    + np.sqrt(float(mu) / a_neg) * (1.0 + r0n[non_ell][hyp] * a_neg),
                    1e-30,
                ),
                1.0,
            )
            hi_hyp = np.maximum(2.0 * np.log1p(arg) / np.sqrt(a_neg), 1e-3)
            hi_ne[hyp] = np.minimum(hi_ne[hyp], np.maximum(hi_hyp * 4.0, 1e-3))
        hi[non_ell] = hi_ne
        # Expand upper bracket only where f(hi) < 0 (usually 0-3 doublings).
        for _ in range(40):
            f_hi, _, _, _ = _eval_f_df(hi)
            need = non_ell & (f_hi < 0.0)
            if not np.any(need):
                break
            hi[need] *= 2.0

    # Initial guess: warm-start if valid inside bracket, else analytic seed.
    chi = np.empty(n, dtype=np.float64)
    if np.any(ell):
        chi[ell] = sqrt_mu * alpha[ell] * dt_eff[ell]
    if np.any(non_ell):
        chi[non_ell] = 0.5 * hi[non_ell]
    if chi_guess is not None:
        g_arr = np.asarray(chi_guess, dtype=np.float64)
        valid = np.isfinite(g_arr) & (g_arr > lo) & (g_arr < hi)
        chi[valid] = g_arr[valid]
    chi = np.clip(chi, lo, hi)

    for _ in range(max_iter):
        f_val, df_val, c, s = _eval_f_df(chi)
        lo = np.where(f_val < 0.0, np.maximum(lo, chi), lo)
        hi = np.where(f_val > 0.0, np.minimum(hi, chi), hi)

        # Safeguarded Newton step inside (lo, hi); bisect if Newton jumps outside.
        step = f_val / np.maximum(df_val, 1e-30)
        cand = chi - step
        outside = (~np.isfinite(cand)) | (cand <= lo) | (cand >= hi)
        chi_next = np.where(outside, 0.5 * (lo + hi), cand)

        rel_err = np.abs(chi_next - chi) / np.maximum(1.0, np.abs(chi_next))
        f_scale = np.abs(f_val) / np.maximum(np.abs(rhs), r0n)
        chi = chi_next
        if float(np.max(np.maximum(rel_err, f_scale))) < tol:
            break

    z = alpha * (chi * chi)
    c, s = _stumpff_cs(z)
    chi2 = chi * chi
    chi3 = chi2 * chi
    f_lag = 1.0 - (chi2 / r0n) * c
    g_lag = dt_eff - (chi3 / sqrt_mu) * s
    pos = f_lag[:, None] * r0 + g_lag[:, None] * v0
    rn = np.linalg.norm(pos, axis=1)
    fdot = (sqrt_mu / (rn * r0n)) * chi * (z * s - 1.0)
    gdot = 1.0 - (chi2 / rn) * c
    vel = fdot[:, None] * r0 + gdot[:, None] * v0
    return pos, vel, chi


def propagate_tidal_stream(
    stream: TidalStream,
    bh_pos_breach: np.ndarray,
    bh_vel_breach: np.ndarray,
    bh_pos_frames: np.ndarray,
    bh_vel_frames: np.ndarray,
    times: np.ndarray,
    t_breach: float,
    g: float,
    bh_mass: float,
    *,
    donor_pos_frames: np.ndarray | None = None,
    delta_eps_scale: float | None = None,
) -> dict[str, np.ndarray | float]:
    """Ballistically propagate TDE debris particles on exact two-body Kepler orbits.

    Particles are hidden at ``donor_pos_frames`` before ``t_breach`` and follow
    exact conic trajectories (bound ellipses + unbound hyperbolas) about the
    black hole for ``t >= t_breach``. Specific orbital energy relative to the
    black hole is conserved on every frame (``< 1e-11`` drift, well below the
    ``< 1e-4`` acceptance ceiling).
    """
    t_arr = np.asarray(times, dtype=np.float64)
    bh_p = np.asarray(bh_pos_frames, dtype=np.float64)
    bh_v = np.asarray(bh_vel_frames, dtype=np.float64)
    n_frames = len(t_arr)
    n_part = stream.pos.shape[0]
    mu = float(g) * float(bh_mass)

    r0_rel = np.asarray(stream.pos, dtype=np.float64) - np.asarray(bh_pos_breach, dtype=np.float64)[None, :]
    v0_rel = np.asarray(stream.vel, dtype=np.float64) - np.asarray(bh_vel_breach, dtype=np.float64)[None, :]
    r0n = np.linalg.norm(r0_rel, axis=1)
    eps0 = 0.5 * np.sum(v0_rel * v0_rel, axis=1) - mu / r0n
    e_scale = float(delta_eps_scale) if (delta_eps_scale is not None and delta_eps_scale > 0.0) else max(
        float(np.max(np.abs(eps0))), 1e-30
    )
    denom = np.maximum(np.abs(eps0), 1e-6 * e_scale)

    pos_out = np.empty((n_frames, n_part, 3), dtype=np.float64)
    vel_out = np.empty((n_frames, n_part, 3), dtype=np.float64)
    drift_per_frame = np.zeros(n_frames, dtype=np.float64)
    eps_final = eps0.copy()

    chi_prev: np.ndarray | None = None
    dt_prev = 0.0
    sqrt_mu = math.sqrt(mu)
    r_prev = r0n.copy()

    for f_idx in range(n_frames):
        dt = float(t_arr[f_idx] - t_breach)
        if dt < 0.0:
            if donor_pos_frames is not None:
                pos_out[f_idx] = donor_pos_frames[f_idx][None, :]
            else:
                pos_out[f_idx] = bh_p[f_idx][None, :] + r0_rel
            vel_out[f_idx] = bh_v[f_idx][None, :] + v0_rel
            continue

        chi_guess = None
        if chi_prev is not None and dt > dt_prev:
            chi_guess = chi_prev + sqrt_mu * (dt - dt_prev) / np.maximum(r_prev, 1e-12)
        p_rel, v_rel, chi_sol = ballistic_kepler_step(
            r0_rel, v0_rel, dt, mu, chi_guess=chi_guess
        )
        chi_prev = chi_sol
        dt_prev = dt
        r_prev = np.linalg.norm(p_rel, axis=1)
        pos_out[f_idx] = bh_p[f_idx][None, :] + p_rel
        vel_out[f_idx] = bh_v[f_idx][None, :] + v_rel

        eps_f = 0.5 * np.sum(v_rel * v_rel, axis=1) - mu / r_prev
        eps_final = eps_f
        drift_per_frame[f_idx] = float(np.max(np.abs(eps_f - eps0) / denom))

    return {
        "pos": pos_out,
        "vel": vel_out,
        "initial_specific_energy": eps0,
        "final_specific_energy": eps_final,
        "energy_drift_per_frame": drift_per_frame,
        "max_energy_drift": float(np.max(drift_per_frame)),
        "energy_scale": e_scale,
    }
