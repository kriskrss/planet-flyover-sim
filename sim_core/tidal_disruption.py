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
