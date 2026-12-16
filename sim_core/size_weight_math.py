"""Pure-NumPy math for the size-and-weight comparison films.

DEPRECATED FOR NEW V2 FILMS (Phase 2 A1): New simulations should use
spec.yaml v2 (`actors` + `scene_package.json` + `blender_kit/scene_runner.py`)
instead of Blender-side *_math.py shims. Kept intact for Brief 45 v1 parity.

No astropy and no package-level imports beyond NumPy, so the
Blender template can load this file directly (the gravity_sheet
pattern): inside Blender the system python has no astropy, and
sim_core's __init__ imports it. The bake module
(sim_core/size_weight.py) imports these same functions, so the
numbers the tests check are the numbers the film draws.
"""

from __future__ import annotations

import math

import numpy as np

# Exact SI gravitational constant (CODATA 2018 value, as used by
# astropy.constants).
G_SI = 6.67430e-11  # m^3 kg^-1 s^-2


def body_stats(radius_km: float, mass_kg: float) -> dict[str, float]:
    """Density, surface gravity and escape speed from radius and mass."""
    r_m = float(radius_km) * 1000.0
    mass = float(mass_kg)
    volume_m3 = (4.0 / 3.0) * math.pi * r_m**3
    density = mass / volume_m3
    g = G_SI * mass / r_m**2
    v_esc = math.sqrt(2.0 * G_SI * mass / r_m)
    return {
        "density_kg_m3": density,
        "g_ms2": g,
        "v_esc_kms": v_esc / 1000.0,
    }


def well_ramp(t_sec: np.ndarray, start_sec: float, end_sec: float) -> np.ndarray:
    """Smoothstep well growth: 0 before start, 1 after end."""
    t = np.asarray(t_sec, dtype=np.float64)
    u = np.clip((t - float(start_sec)) / (float(end_sec) - float(start_sec)), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def _quintic_taper(u: np.ndarray) -> np.ndarray:
    """1 at u <= 0, falling smoothly to 0 at u = 1 (zero end slopes)."""
    u = np.clip(u, 0.0, 1.0)
    return 1.0 - u * u * u * (10.0 + u * (-15.0 + 6.0 * u))


def funnel_z(
    r: np.ndarray | float,
    depth: float,
    eps: float,
    rim: float,
    taper_start_frac: float = 0.62,
) -> np.ndarray:
    """Funnel surface height at radius r (Plummer profile, rim taper).

    z = -depth x eps / sqrt(r^2 + eps^2), so the lowest point is
    -depth on the axis; past taper_start_frac of the rim the surface
    blends back to the flat sheet, reaching 0 at the rim.
    """
    r_arr = np.asarray(r, dtype=np.float64)
    z = -float(depth) * float(eps) / np.sqrt(r_arr**2 + float(eps) ** 2)
    taper = _quintic_taper(
        (r_arr - taper_start_frac * float(rim)) / (float(rim) * (1.0 - taper_start_frac))
    )
    return z * taper
