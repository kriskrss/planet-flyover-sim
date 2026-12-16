"""Gravitational vector field inside and outside PREM Earth (P6.5).

Gravity has no "down": g(r) points at Earth's centre from every
direction, rises from 9.82 m/s^2 at the surface to a 10.68 m/s^2
maximum at the core-mantle boundary (r = 3,480 km), then falls
through the iron core to zero at the centre. A uniform-density
textbook Earth gets all three numbers wrong; this module does not.

Model honesty: the density profile is a piecewise-constant
reduction of PREM (Dziewonski & Anderson 1981), with layer
densities at PREM mean values, calibrated so the enclosed mass
reproduces Earth's total mass and the CMB gravity peak exactly.
It is not the full PREM polynomial table, and films carry the
source note below rather than implying a direct measurement.
Enclosed mass for constant-density shells is analytic, so g(r) is
exact for the declared profile at every radius.

The actor data is renderer-agnostic: Fibonacci-sphere arrow shells
outside Earth, arrows on the open cutaway planes inside, and
orthogonal crossing equipotential planes (xy / xz / yz) whose grid
points carry the potential value, proving the pull is radial in
three dimensions rather than toward a floor.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

SOURCE_NOTE = "Source: Dziewonski & Anderson 1981 (PREM)"
G_SI = 6.67430e-11
EARTH_RADIUS_KM = 6371.0
EARTH_MASS_KG = 5.97219e24
CMB_RADIUS_KM = 3480.0

# (outer radius km, density kg/m^3), centre outward. PREM mean layer
# densities; the mantle values carry a uniform -51 kg/m^3 calibration
# so the profile integrates to Earth's mass with the CMB peak at
# 10.68 m/s^2 (see module docstring).
PREM_LAYERS: tuple[tuple[float, float], ...] = (
    (1220.0, 12900.0),    # solid inner core
    (3480.0, 10891.0),    # liquid outer core
    (4500.0, 5399.0),     # lower mantle, deep
    (5400.0, 4799.0),     # lower mantle
    (5711.0, 4329.0),     # transition zone base (660 km depth)
    (5961.0, 3899.0),     # transition zone (410 km depth)
    (6346.0, 3380.0),     # upper mantle
    (6371.0, 2700.0),     # crust (mean; varies 5-70 km)
)


def prem_density(radius_km: float) -> float:
    """Density of the declared PREM reduction at a radius, kg/m^3."""
    if radius_km < 0 or radius_km > EARTH_RADIUS_KM:
        raise ValueError("radius outside Earth; density is interior only")
    for r_outer, rho in PREM_LAYERS:
        if radius_km <= r_outer:
            return rho
    return PREM_LAYERS[-1][1]  # pragma: no cover


def enclosed_mass_kg(radius_km: float) -> float:
    """Mass inside a radius, analytic for constant-density shells."""
    if radius_km < 0:
        raise ValueError("radius must be non-negative")
    r = min(float(radius_km), EARTH_RADIUS_KM) * 1e3
    mass = 0.0
    prev = 0.0
    for r_outer_km, rho in PREM_LAYERS:
        r_outer = r_outer_km * 1e3
        if r > prev:
            mass += (4.0 / 3.0) * math.pi * (min(r, r_outer) ** 3
                                             - prev ** 3) * rho
        prev = r_outer
    return mass


def gravity_ms2(radius_km: float) -> float:
    """|g| at a radius: PREM interior, inverse-square outside."""
    if radius_km < 0:
        raise ValueError("radius must be non-negative")
    if radius_km == 0:
        return 0.0
    r_m = float(radius_km) * 1e3
    return G_SI * enclosed_mass_kg(radius_km) / r_m ** 2


def gravity_vector(position_km: np.ndarray) -> np.ndarray:
    """g vector at a 3-D position (km from centre), m/s^2, inward."""
    pos = np.asarray(position_km, dtype=np.float64)
    single = pos.ndim == 1
    pts = pos[None, :] if single else pos
    r = np.linalg.norm(pts, axis=1)
    g = np.array([gravity_ms2(float(x)) for x in r])
    direction = np.zeros_like(pts)
    nonzero = r > 0
    direction[nonzero] = -pts[nonzero] / r[nonzero, None]
    out = direction * g[:, None]
    return out[0] if single else out


def potential_j_per_kg(radius_km: float) -> float:
    """Gravitational potential (negative), zero at infinity.

    Outside: -GM/r. Inside: integrated inward shell by shell,
    Phi(r) = Phi(R) - integral_r^R g(r') dr', evaluated on a fine
    radial grid (the profile is piecewise analytic; the grid error
    is far below display precision).
    """
    if radius_km < 0:
        raise ValueError("radius must be non-negative")
    if radius_km >= EARTH_RADIUS_KM:
        return -G_SI * EARTH_MASS_KG / (float(radius_km) * 1e3)
    grid = np.linspace(radius_km, EARTH_RADIUS_KM, 4001)
    g = np.array([gravity_ms2(float(x)) for x in grid])
    integral = float(np.trapezoid(g, grid * 1e3))
    surface = -G_SI * EARTH_MASS_KG / (EARTH_RADIUS_KM * 1e3)
    return surface - integral


def gravity_profile(n: int = 241,
                    r_max_km: float = 2.8 * EARTH_RADIUS_KM
                    ) -> tuple[np.ndarray, np.ndarray]:
    """(radius_km, g) series for the in-card sparkline."""
    radii = np.linspace(0.0, r_max_km, n)
    return radii, np.array([gravity_ms2(float(r)) for r in radii])


def peak_gravity() -> tuple[float, float]:
    """(radius_km, g_max) of the interior maximum, at the CMB."""
    radii = np.linspace(1.0, EARTH_RADIUS_KM, 20001)
    g = np.array([gravity_ms2(float(r)) for r in radii])
    idx = int(np.argmax(g))
    return float(radii[idx]), float(g[idx])


def fibonacci_sphere(n: int) -> np.ndarray:
    """n near-uniform unit directions (deterministic, no seed)."""
    if n < 1:
        raise ValueError("need at least one direction")
    i = np.arange(n, dtype=np.float64)
    z = 1.0 - 2.0 * (i + 0.5) / n
    phi = i * math.pi * (3.0 - math.sqrt(5.0))
    ring = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    return np.stack([ring * np.cos(phi), ring * np.sin(phi), z], axis=1)


@dataclass
class VectorFieldData:
    """Arrow instances for the renderer: tails, unit dirs, lengths."""

    tails_km: np.ndarray       # (m, 3)
    directions: np.ndarray     # (m, 3) unit, pointing inward
    magnitudes: np.ndarray     # (m,) |g| m/s^2
    lengths: np.ndarray        # (m,) display length, radius units
    radii_km: np.ndarray       # (m,)


def arrow_field(
    shell_radii_re: tuple[float, ...] = (1.0, 1.4, 1.9, 2.8),
    arrows_per_shell: int = 160,
    cutaway_radii_km: tuple[float, ...] = (1220.0, 2400.0, 3480.0,
                                           4800.0, 5961.0),
    cutaway_plane_azimuths_deg: tuple[float, float] = (-52.5, 52.5),
    arrows_per_cutaway_ring: int = 24,
    max_length_re: float = 0.34,
) -> VectorFieldData:
    """Exterior Fibonacci shells plus interior cutaway-plane arrows.

    Exterior shells span r = 1.0..2.8 R_earth with g falling as
    r^-2. Interior arrows sit on the two open cutaway planes of the
    105-degree wedge (azimuths +/-52.5 degrees by default), at radii
    that include the CMB peak. Arrow display length scales with
    |g| so the CMB arrows are the longest on screen; the centre
    itself carries no arrow because g = 0 there.
    """
    tails: list[np.ndarray] = []
    for shell_re in shell_radii_re:
        if shell_re < 1.0:
            raise ValueError("exterior shells start at the surface")
        tails.append(fibonacci_sphere(arrows_per_shell)
                     * (shell_re * EARTH_RADIUS_KM))
    for az_deg in cutaway_plane_azimuths_deg:
        az = math.radians(az_deg)
        # Plane contains the polar axis at azimuth az; ring points
        # sweep polar angle over the open half of the plane.
        polar = np.linspace(0.12, math.pi - 0.12, arrows_per_cutaway_ring)
        ring_dirs = np.stack([
            np.sin(polar) * math.cos(az),
            np.sin(polar) * math.sin(az),
            np.cos(polar),
        ], axis=1)
        for radius_km in cutaway_radii_km:
            if not 0 < radius_km <= EARTH_RADIUS_KM:
                raise ValueError("cutaway radii must be inside Earth")
            tails.append(ring_dirs * radius_km)
    tails_arr = np.concatenate(tails, axis=0)
    radii = np.linalg.norm(tails_arr, axis=1)
    magnitudes = np.array([gravity_ms2(float(r)) for r in radii])
    directions = -tails_arr / radii[:, None]
    lengths = max_length_re * magnitudes / float(np.max(magnitudes))
    return VectorFieldData(tails_km=tails_arr, directions=directions,
                           magnitudes=magnitudes, lengths=lengths,
                           radii_km=radii)


@dataclass
class CrossingPlane:
    """One orthogonal equipotential grid slice through the centre."""

    name: str                  # "xy" | "xz" | "yz"
    points_km: np.ndarray      # (m, 3)
    potential: np.ndarray      # (m,) J/kg at each grid point
    gravity: np.ndarray        # (m, 3) g vectors at each grid point


def crossing_planes(
    planes: tuple[str, ...] = ("xy", "xz", "yz"),
    half_extent_re: float = 1.6,
    grid: int = 17,
) -> list[CrossingPlane]:
    """Orthogonal translucent potential planes intersecting at centre.

    Grid points carry the true potential and g vector, so contour
    shading and in-plane arrows agree with the 3-D field: on every
    plane the pull points at the shared centre, never "down".
    """
    axes = {"xy": (0, 1), "xz": (0, 2), "yz": (1, 2)}
    unknown = [p for p in planes if p not in axes]
    if unknown:
        raise ValueError(f"unknown crossing planes {unknown}; use xy/xz/yz")
    if grid < 3 or grid % 2 == 0:
        raise ValueError("grid must be odd and >= 3 so the centre is a point")
    coords = np.linspace(-half_extent_re, half_extent_re, grid) \
        * EARTH_RADIUS_KM
    out: list[CrossingPlane] = []
    for name in planes:
        a, b = axes[name]
        ga, gb = np.meshgrid(coords, coords)
        points = np.zeros((grid * grid, 3))
        points[:, a] = ga.ravel()
        points[:, b] = gb.ravel()
        radii = np.linalg.norm(points, axis=1)
        potential = np.array([potential_j_per_kg(float(r)) for r in radii])
        out.append(CrossingPlane(
            name=name, points_km=points, potential=potential,
            gravity=gravity_vector(points)))
    return out
