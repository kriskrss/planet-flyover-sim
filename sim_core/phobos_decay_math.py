"""Pure-NumPy math for the Phobos decay film.

DEPRECATED FOR NEW V2 FILMS (Phase 2 A1): New simulations should use
spec.yaml v2 (`actors` + `scene_package.json` + `blender_kit/scene_runner.py`)
instead of Blender-side *_math.py shims. Kept intact for Brief 45 v1 parity.

No astropy and no package-level imports beyond NumPy, so the
Blender template can load this file directly (the gravity_sheet
pattern): inside Blender the system python has no astropy, and
sim_core's __init__ imports it. The bake module
(sim_core/phobos_decay.py) imports these same functions, so the
numbers the tests check are the numbers the film draws.

The decay model is the standard tidal model for a satellite inside
the synchronous orbit. The tide the satellite raises on the planet
lags behind it, and the drag shrinks the orbit at a rate that
steepens as the orbit shrinks:

    da/dt = -v0 * (a / a0) ** (-11/2)

with v0 the measured present drift. Integrated, a(t) follows

    a(t) = a0 * (1 - (13/2) * (v0 / a0) * t) ** (2/13)

and the time to fall from a0 to a target radius a1 is

    t = (a0 / ((13/2) * v0)) * (1 - (a1 / a0) ** (13/2)).

The Roche limit drawn in the film is the rigid-body limit,
d = 1.26 * R * (rho_planet / rho_moon) ** (1/3), computed from the
two published densities; the fluid limit (factor 2.44 in place of
1.26) is computed alongside it for the record.
"""

from __future__ import annotations

import math

import numpy as np

# Exact SI gravitational constant (CODATA 2018 value, as used by
# astropy.constants).
G_SI = 6.67430e-11  # m^3 kg^-1 s^-2


def mu_km3_s2(mass_kg: float) -> float:
    """Gravitational parameter in km^3/s^2 from a mass in kg."""
    return G_SI * float(mass_kg) / 1.0e9


def period_sec(a_km: float, mu: float) -> float:
    """Kepler period in seconds for a circular orbit of radius a_km."""
    a = float(a_km)
    return 2.0 * math.pi * math.sqrt(a**3 / float(mu))


def orbital_speed_kms(a_km: float, mu: float) -> float:
    """Circular-orbit speed in km/s at radius a_km."""
    return math.sqrt(float(mu) / float(a_km))


def synchronous_orbit_km(mu: float, rotation_period_sec: float) -> float:
    """Orbit radius whose period equals the planet's rotation period."""
    n = 2.0 * math.pi / float(rotation_period_sec)
    return (float(mu) / (n * n)) ** (1.0 / 3.0)


def roche_limit_km(
    planet_radius_km: float,
    planet_density: float,
    moon_density: float,
    factor: float,
) -> float:
    """Roche limit from the centre: factor * R * (rho_p / rho_m)^(1/3).

    factor 1.26 gives the rigid-body limit and 2.44 the fluid
    limit, the two standard textbook factors.
    """
    return (
        float(factor)
        * float(planet_radius_km)
        * (float(planet_density) / float(moon_density)) ** (1.0 / 3.0)
    )


def drift_kms_per_yr(drift_m_per_century: float) -> float:
    """Present inward drift in km/yr from metres per century."""
    return float(drift_m_per_century) / 100.0 / 1000.0


def radius_at_time_km(
    t_yr: np.ndarray | float,
    a0_km: float,
    v0_km_yr: float,
) -> np.ndarray:
    """Orbit radius under the tidal model at times t_yr (years).

    a(t) = a0 * (1 - 6.5 * v0 * t / a0) ** (2/13). The bracket is
    clipped at zero, where the model has carried the moon to the
    centre; callers clip the radius at the radius they stop at.
    """
    t = np.asarray(t_yr, dtype=np.float64)
    bracket = np.clip(1.0 - 6.5 * float(v0_km_yr) * t / float(a0_km), 0.0, None)
    return float(a0_km) * bracket ** (2.0 / 13.0)


def crossing_time_yr(a0_km: float, v0_km_yr: float, a1_km: float) -> float:
    """Years for the model to carry the orbit from a0_km to a1_km."""
    a0 = float(a0_km)
    return (a0 / (6.5 * float(v0_km_yr))) * (1.0 - (float(a1_km) / a0) ** 6.5)


def smoothstep(u: np.ndarray | float) -> np.ndarray:
    """Cubic smoothstep: 0 at u <= 0, 1 at u >= 1, flat ends."""
    u_arr = np.clip(np.asarray(u, dtype=np.float64), 0.0, 1.0)
    return u_arr * u_arr * (3.0 - 2.0 * u_arr)


def window_u(t_sec: np.ndarray, start_sec: float, end_sec: float) -> np.ndarray:
    """Smoothstep progress of t_sec through a [start, end] window."""
    t = np.asarray(t_sec, dtype=np.float64)
    return smoothstep((t - float(start_sec)) / (float(end_sec) - float(start_sec)))
