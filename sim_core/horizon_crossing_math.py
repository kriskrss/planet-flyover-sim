"""Pure-NumPy math for the horizon crossing film.

DEPRECATED FOR NEW V2 FILMS (Phase 2 A1): New simulations should use
spec.yaml v2 (`actors` + `scene_package.json` + `blender_kit/scene_runner.py`)
instead of Blender-side *_math.py shims. Kept intact for Brief 45 v1 parity.

No astropy and no package-level imports beyond NumPy, so a
Blender template can load this file directly (the gravity_sheet
pattern): inside Blender the system python has no astropy, and
sim_core's __init__ imports it. The bake module
(sim_core/horizon_crossing.py) imports these same functions, so
the numbers the tests check are the numbers the film draws.

Two radii decide the film. The Schwarzschild radius of a black
hole of mass M,

    r_s = 2 G M / c^2,

is the radius of its event horizon. The tidal disruption radius
for a star of radius R_star and mass m,

    r_t = R_star * (M / m) ** (1/3),

is where the hole's tides across the star match the star's own
gravity (the standard form, Rees 1988). If r_t sits outside
r_s the star comes apart in the open. If r_t sits inside r_s
the star crosses the horizon whole. The ratio r_t / r_s is the
film's verdict number for each hole.

The drawn tidal stretch of the star follows the tide's own
scaling: the tidal pull across a body grows as 1 / r^3, so the
stretch factor is drawn as 1 + 1.4 * (r_t / r)^3, which reaches
2.4 at the disruption radius and fades to 1 far away. For M87*
the same formula gives about 1.0004 at its horizon, which is
the honest drawn outcome there: no visible stretch.
"""

from __future__ import annotations

import numpy as np

# Exact SI gravitational constant (CODATA 2018 value, as used by
# astropy.constants), and the exact SI speed of light.
G_SI = 6.67430e-11  # m^3 kg^-1 s^-2
C_SI = 299792458.0  # m s^-1

STRETCH_GAIN = 1.4
STRETCH_CAP = 3.0


def schwarzschild_radius_km(mass_kg: float) -> float:
    """Schwarzschild radius in km for a mass in kg: 2 G M / c^2."""
    return 2.0 * G_SI * float(mass_kg) / (C_SI * C_SI) / 1000.0


def tidal_radius_km(
    star_radius_km: float, bh_mass_kg: float, star_mass_kg: float
) -> float:
    """Tidal disruption radius in km: R_star * (M / m) ** (1/3)."""
    ratio = float(bh_mass_kg) / float(star_mass_kg)
    return float(star_radius_km) * ratio ** (1.0 / 3.0)


def tidal_stretch(distance_km: float, disruption_km: float) -> float:
    """Drawn stretch factor of the star at a distance from the centre.

    1 + STRETCH_GAIN * (r_t / r)^3, capped at STRETCH_CAP. At the
    disruption radius the factor is 1 + STRETCH_GAIN = 2.4.
    """
    r = max(float(distance_km), 1.0e-9)
    raw = 1.0 + STRETCH_GAIN * (float(disruption_km) / r) ** 3
    return min(raw, STRETCH_CAP)


def smoothstep(u: np.ndarray | float) -> np.ndarray:
    """Cubic smoothstep: 0 at u <= 0, 1 at u >= 1, flat ends."""
    u_arr = np.clip(np.asarray(u, dtype=np.float64), 0.0, 1.0)
    return u_arr * u_arr * (3.0 - 2.0 * u_arr)


def window_u(t_sec: np.ndarray, start_sec: float, end_sec: float) -> np.ndarray:
    """Smoothstep progress of t_sec through a [start, end] window."""
    t = np.asarray(t_sec, dtype=np.float64)
    return smoothstep((t - float(start_sec)) / (float(end_sec) - float(start_sec)))


def circle_points(radius_units: float, plane: str, n: int = 257) -> np.ndarray:
    """Closed circle of points in one of the three axis planes."""
    ang = np.linspace(0.0, 2.0 * np.pi, int(n))
    zeros = np.zeros_like(ang)
    c = float(radius_units) * np.cos(ang)
    s = float(radius_units) * np.sin(ang)
    if plane == "xy":
        return np.stack([c, s, zeros], axis=1)
    if plane == "xz":
        return np.stack([c, zeros, s], axis=1)
    if plane == "yz":
        return np.stack([zeros, c, s], axis=1)
    raise ValueError(f"Unknown circle plane '{plane}'")
