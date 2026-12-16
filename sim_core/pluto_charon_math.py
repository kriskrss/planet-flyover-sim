"""Pure-NumPy math for the Pluto and Charon shared saddle film.

DEPRECATED FOR NEW V2 FILMS (Phase 2 A1): New simulations should use
spec.yaml v2 (`actors` + `scene_package.json` + `blender_kit/scene_runner.py`)
instead of Blender-side *_math.py shims. Kept intact for Brief 45 v1 parity.

No astropy and no package-level imports beyond NumPy, so the
Blender template can load this file directly (the gravity_sheet
pattern): inside Blender the system python has no astropy, and
sim_core's __init__ imports it. The bake module
(sim_core/pluto_charon.py) imports these same functions, so the
numbers the tests check are the numbers the film draws.

The system is a two-body problem. Pluto and Charon circle their
shared barycenter on a near-circular orbit (the published
eccentricity is about 0.0002, carried as zero here and stated in
SCRIPT.md). With separation a and total mass M, Kepler's third
law gives the shared period, and the barycenter splits the
separation in the inverse mass ratio:

    d_pluto  = a * m_charon / (m_pluto + m_charon)
    d_charon = a * m_pluto  / (m_pluto + m_charon)

Each body moves on its own circle around the barycenter at the
shared angular rate, on opposite sides of it, so the two bodies
keep the same faces toward each other, as they do in truth.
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


def period_sec(a_km: float, mu_total: float) -> float:
    """Kepler period in seconds for a circular orbit of radius a_km."""
    a = float(a_km)
    return 2.0 * math.pi * math.sqrt(a**3 / float(mu_total))


def barycentric_distances_km(
    a_km: float, m_pluto_kg: float, m_charon_kg: float
) -> tuple[float, float]:
    """Each body's distance from the barycenter, (pluto, charon)."""
    total = float(m_pluto_kg) + float(m_charon_kg)
    d_pluto = float(a_km) * float(m_charon_kg) / total
    d_charon = float(a_km) * float(m_pluto_kg) / total
    return d_pluto, d_charon


def circular_speed_kms(radius_km: float, period_s: float) -> float:
    """Speed on a circle of the given radius at the given period."""
    return 2.0 * math.pi * float(radius_km) / float(period_s)


def mean_density_kg_m3(mass_kg: float, radius_km: float) -> float:
    """Mean density of a sphere from its mass and radius."""
    r_m = float(radius_km) * 1000.0
    volume = (4.0 / 3.0) * math.pi * r_m**3
    return float(mass_kg) / volume


def two_body_positions(
    phase_rad: np.ndarray,
    d_pluto_km: float,
    d_charon_km: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Barycentric xy positions (km) of Pluto and Charon.

    Charon sits at angle phase on its circle; Pluto sits on the
    opposite side of the barycenter at the same moment, so the
    line through the two bodies always passes through the
    barycenter and the separation stays constant.
    """
    phase = np.asarray(phase_rad, dtype=np.float64)
    cos_p = np.cos(phase)
    sin_p = np.sin(phase)
    zeros = np.zeros_like(phase)
    charon = np.stack(
        [float(d_charon_km) * cos_p, float(d_charon_km) * sin_p, zeros], axis=1
    )
    pluto = np.stack(
        [-float(d_pluto_km) * cos_p, -float(d_pluto_km) * sin_p, zeros], axis=1
    )
    return pluto, charon
