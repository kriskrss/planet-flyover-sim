"""Pure-NumPy math for the Uranus-against-Earth well comparison film.

No astropy and no package-level imports beyond NumPy and the
standard library, so a Blender template can load this file
directly (the gravity_sheet pattern): inside Blender the system
python has no astropy, and sim_core's __init__ imports it. The
bake module (sim_core/well_comparison.py) imports these same
functions, so the numbers the tests check are the numbers the
film draws.

Well depth follows the well ladder scale, the gravity sheet
line's declared depth measure (sim_core/gravity_sheet.py,
Dec 3, 2026): a log map on surface potential,

    depth = cap * log10(1 + (v_esc / v_ref)^2)
                  / log10(1 + (c / v_ref)^2),

with the cap at 17 units, reached at v_esc = c (a black hole),
and v_ref the Moon's escape speed, which lands the Moon's well
at about 0.5 units. ladder_depth below is that same map, kept
here so the template and the tests can use it without the
package; a test checks it against the gravity sheet module's
own ladder_display_depth.

Each well is a funnel of Plummer profile, z = -depth x eps /
sqrt(r^2 + eps^2), with eps set to 1.5 times the body's drawn
radius, tapered to the flat sheet at the rim (the size_weight
profile). The body rests with its lower pole at the funnel's
lowest point, so the funnel curves under the body and ends at
it.

The tangent slope line at a body's 1-bar surface is the tangent
to the funnel profile at the body's drawn radius, in the
radial-vertical plane through the body: it touches the funnel
where the surface meets the wall and lifts away from it, so it
reads as the slope of the wall at the surface. Earths narrower
throat pitches steeper than Uranus's wide, spread-out wall
because the slope at the surface runs as depth over radius, and
Uranus is four times wider for a well only about 1.4 times
deeper.
"""

from __future__ import annotations

import math

import numpy as np

# Exact SI gravitational constant (CODATA 2018 value, as used by
# astropy.constants).
G_SI = 6.67430e-11  # m^3 kg^-1 s^-2
C_KM_S = 299792.458  # speed of light, km/s

# The well ladder scale's cap: a black hole, whose escape speed
# at its horizon is the speed of light, lands exactly on it.
LADDER_DEPTH_CAP = 17.0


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


def ladder_depth(
    v_esc_km_s: float, v_ref_km_s: float, cap: float = LADDER_DEPTH_CAP
) -> float:
    """Well depth on the well ladder scale from an escape speed.

    The same log map on surface potential as
    sim_core.gravity_sheet.ladder_display_depth with the floor
    at 0: the reference body (the Moon) lands at about 0.5 units
    and a black hole (v_esc = c) lands on the cap.
    """
    num = math.log10(1.0 + (float(v_esc_km_s) / float(v_ref_km_s)) ** 2)
    den = math.log10(1.0 + (C_KM_S / float(v_ref_km_s)) ** 2)
    return float(cap * num / den)


def _quintic_taper(u: np.ndarray) -> np.ndarray:
    """1 at u <= 0, falling smoothly to 0 at u = 1 (zero end slopes)."""
    u = np.clip(u, 0.0, 1.0)
    return 1.0 - u * u * u * (10.0 + u * (-15.0 + 6.0 * u))


def _taper_and_slope(
    r: np.ndarray | float, rim: float, taper_start_frac: float = 0.62
) -> tuple[np.ndarray, np.ndarray]:
    """Quintic rim taper value and its derivative dT/dr at radius r."""
    r_arr = np.asarray(r, dtype=np.float64)
    u = (r_arr - taper_start_frac * float(rim)) / (
        float(rim) * (1.0 - taper_start_frac)
    )
    u_c = np.clip(u, 0.0, 1.0)
    taper = 1.0 - u_c**3 * (10.0 + u_c * (-15.0 + 6.0 * u_c))
    # dT/du = -30 u^2 (1 - u)^2, zero outside (0, 1).
    dt_du = -30.0 * u_c**2 * (1.0 - u_c) ** 2
    dt_du = np.where((u > 0.0) & (u < 1.0), dt_du, 0.0)
    dt_dr = dt_du / (float(rim) * (1.0 - taper_start_frac))
    return taper, dt_dr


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

    depth and eps may be per-frame arrays (a stages film's morph):
    they broadcast against r exactly as scalars do.
    """
    r_arr = np.asarray(r, dtype=np.float64)
    depth_arr = np.asarray(depth, dtype=np.float64)
    eps_arr = np.asarray(eps, dtype=np.float64)
    taper, _ = _taper_and_slope(r_arr, rim, taper_start_frac)
    z = -depth_arr * eps_arr / np.sqrt(r_arr**2 + eps_arr**2)
    return z * taper


def funnel_slope(
    r: np.ndarray | float,
    depth: float,
    eps: float,
    rim: float,
    taper_start_frac: float = 0.62,
) -> np.ndarray:
    """Slope dz/dr of the funnel profile at radius r (always >= 0).

    depth and eps may be per-frame arrays (a stages film's morph):
    they broadcast against r exactly as scalars do.
    """
    r_arr = np.asarray(r, dtype=np.float64)
    depth_arr = np.asarray(depth, dtype=np.float64)
    eps_arr = np.asarray(eps, dtype=np.float64)
    taper, dt_dr = _taper_and_slope(r_arr, rim, taper_start_frac)
    base = -depth_arr * eps_arr / np.sqrt(r_arr**2 + eps_arr**2)
    d_base = (
        depth_arr
        * eps_arr
        * r_arr
        / (r_arr**2 + eps_arr**2) ** 1.5
    )
    return d_base * taper + base * dt_dr


def tangent_line(
    r_surface: float,
    depth: float,
    eps: float,
    rim: float,
    half_len: float,
    taper_start_frac: float = 0.62,
) -> dict[str, float]:
    """Tangent line to the funnel at the body's drawn radius.

    Returns the surface point (r, z), the tangent direction in
    the (r, z) plane as a unit vector (dr, dz), and the slope
    angle in degrees. The line touches the funnel at the surface
    point and lifts away from it on both sides.
    """
    r_s = float(r_surface)
    z_s = float(funnel_z(r_s, depth, eps, rim, taper_start_frac))
    slope = float(funnel_slope(r_s, depth, eps, rim, taper_start_frac))
    theta = math.atan(slope)
    return {
        "r": r_s,
        "z": z_s,
        "slope": slope,
        "angle_deg": math.degrees(theta),
        "dir_r": math.cos(theta),
        "dir_z": math.sin(theta),
        "half_len": float(half_len),
    }


def smoothstep_ramp(
    t_sec: np.ndarray, start_sec: float, end_sec: float
) -> np.ndarray:
    """Smoothstep ramp: 0 before start, 1 after end."""
    t = np.asarray(t_sec, dtype=np.float64)
    u = np.clip((t - float(start_sec)) / (float(end_sec) - float(start_sec)), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)
