"""Dipole magnetosphere and Shue et al. 1998 magnetopause (Rig v4 F6.1).

Shue, Song, Russell et al., JGR 103, 1998: standoff distance and
flaring parameter from solar-wind dynamic pressure and IMF Bz.
Auroral oval latitude is a declared empirical approximation.
"""
from __future__ import annotations

import math

import numpy as np

EARTH_RADIUS_KM = 6_371.0
GEO_RADIUS_RE = 6.6


def dynamic_pressure_npa(density_cm3: float, speed_km_s: float) -> float:
    """Solar-wind dynamic pressure, nPa. P = 1.6726e-6 * n * v^2."""
    if density_cm3 < 0 or speed_km_s < 0:
        raise ValueError("density and speed must be non-negative")
    return 1.6726e-6 * density_cm3 * speed_km_s ** 2


def shue98(p_dyn_npa: float, bz_nt: float) -> tuple[float, float]:
    """Return (r0 standoff in Earth radii, alpha flaring parameter)."""
    if p_dyn_npa <= 0:
        raise ValueError("dynamic pressure must be positive")
    r0 = (10.7 + 1.29 * math.tanh(0.184 * (bz_nt + 8.14))) \
        * p_dyn_npa ** (-1.0 / 6.6)
    alpha = (0.58 - 0.007 * bz_nt) * (1.0 + 0.024 * math.log(p_dyn_npa))
    return r0, alpha


def magnetopause_radius_re(theta_rad: float, r0: float, alpha: float) -> float:
    """Shue surface radius at angle theta from the Sun-Earth line."""
    denom = 1.0 + math.cos(theta_rad)
    if denom <= 1e-9:
        return math.inf
    return r0 * (2.0 / denom) ** alpha


def magnetopause_shell(r0: float, alpha: float, n_theta: int = 25,
                       n_phi: int = 49, theta_max_deg: float = 150.0) -> np.ndarray:
    """Shell points in Earth radii, x toward the Sun."""
    thetas = np.linspace(0.0, math.radians(theta_max_deg), n_theta)
    phis = np.linspace(0.0, 2.0 * math.pi, n_phi)
    pts = []
    for theta in thetas:
        r = magnetopause_radius_re(float(theta), r0, alpha)
        for phi in phis:
            pts.append((r * math.cos(theta),
                        r * math.sin(theta) * math.cos(phi),
                        r * math.sin(theta) * math.sin(phi)))
    return np.array(pts)

def magnetopause_shell_faces(n_theta: int = 25,
                             n_phi: int = 49) -> list[tuple[int, int, int, int]]:
    """Quad faces for magnetopause_shell points (theta-major grid).

    The shell points alone render as nothing; the Rig v5 review found
    the Blender builder shipped vertices with no faces. Phi wraps by
    the duplicated seam column, so faces stop at n_phi - 1.
    """
    faces = []
    for i in range(n_theta - 1):
        for j in range(n_phi - 1):
            a = i * n_phi + j
            b = a + 1
            c = a + n_phi
            d = c + 1
            faces.append((a, b, d, c))
    return faces


def dipole_field_line(l_shell: float, n: int = 101) -> np.ndarray:
    """Dipole field line r = L cos^2(lat), points in Earth radii.

    x toward the Sun, z north. Latitudes where r < 1 are dropped.
    """
    lat_max = math.acos(math.sqrt(1.0 / l_shell)) if l_shell >= 1.0 else 0.0
    lats = np.linspace(-lat_max, lat_max, n)
    r = l_shell * np.cos(lats) ** 2
    return np.column_stack([r * np.cos(lats), np.zeros_like(r),
                            r * np.sin(lats)])


def auroral_oval_latitude_deg(p_dyn_npa: float, bz_nt: float) -> float:
    """Equatorward auroral boundary, magnetic latitude, empirical model.

    Declared approximation: quiet oval near 66.5 deg, expands equatorward
    with pressure and southward Bz. Not a fitted oval model.
    """
    if p_dyn_npa <= 0:
        raise ValueError("dynamic pressure must be positive")
    lat = 66.5 - 2.2 * math.log10(p_dyn_npa) + 0.35 * bz_nt
    return max(45.0, min(75.0, lat))


def is_g5_compression(density_cm3: float, speed_km_s: float,
                      bz_nt: float) -> bool:
    r0, _ = shue98(dynamic_pressure_npa(density_cm3, speed_km_s), bz_nt)
    return speed_km_s >= 800.0 and r0 < GEO_RADIUS_RE


def disclosure() -> str:
    return ("Magnetopause uses the Shue et al. 1998 analytic model. "
            "Auroral oval latitude is an empirical approximation. "
            "Field lines are a centred dipole.")
