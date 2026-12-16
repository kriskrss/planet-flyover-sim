"""Pure-NumPy math for the belt roll-up film.

DEPRECATED FOR NEW V2 FILMS (Phase 2 A1): New simulations should use
spec.yaml v2 (`actors` + `scene_package.json` + `blender_kit/scene_runner.py`)
instead of Blender-side *_math.py shims. Kept intact for Brief 45 v1 parity.

No astropy and no package-level imports beyond NumPy, so the
Blender template can load this file directly (the gravity_sheet
pattern): inside Blender the system python has no astropy, and
sim_core's __init__ imports it. The bake module
(sim_core/belt_rollup.py) imports these same functions, so the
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


def ball_radius_km(mass_kg: float, density_kg_m3: float) -> float:
    """Radius of a sphere holding mass_kg at the given mean density."""
    volume_m3 = float(mass_kg) / float(density_kg_m3)
    r_m = (3.0 * volume_m3 / (4.0 * math.pi)) ** (1.0 / 3.0)
    return r_m / 1000.0


def smoothstep(u: np.ndarray | float) -> np.ndarray:
    """Cubic smoothstep: 0 at u <= 0, 1 at u >= 1, flat ends."""
    u_arr = np.clip(np.asarray(u, dtype=np.float64), 0.0, 1.0)
    return u_arr * u_arr * (3.0 - 2.0 * u_arr)


def window_u(t_sec: np.ndarray, start_sec: float, end_sec: float) -> np.ndarray:
    """Smoothstep progress of t_sec through a [start, end] window."""
    t = np.asarray(t_sec, dtype=np.float64)
    return smoothstep((t - float(start_sec)) / (float(end_sec) - float(start_sec)))


def shrink_after(u: np.ndarray, start_frac: float) -> np.ndarray:
    """Scale factor: 1 until u reaches start_frac, then to 0 at u = 1."""
    u_arr = np.asarray(u, dtype=np.float64)
    return 1.0 - smoothstep((u_arr - float(start_frac)) / (1.0 - float(start_frac)))
