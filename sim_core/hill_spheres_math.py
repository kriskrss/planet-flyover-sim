"""Pure-NumPy math for the Hill sphere comparison films.

DEPRECATED FOR NEW V2 FILMS (Phase 2 A1): New simulations should use
spec.yaml v2 (`actors` + `scene_package.json` + `blender_kit/scene_runner.py`)
instead of Blender-side *_math.py shims. Kept intact for Brief 45 v1 parity.

No astropy and no package-level imports beyond NumPy, so a
Blender template can load this file directly (the gravity_sheet
pattern): inside Blender the system python has no astropy, and
sim_core's __init__ imports it. The bake module
(sim_core/hill_spheres.py) imports these same functions, so the
numbers the tests check are the numbers the film draws.

A planet's Hill radius is the distance at which its own gravity
gives way to the Sun's tides:

    r_H = a * (m / (3 M)) ** (1/3)

with a the planet's mean distance from the Sun, m the planet's
mass and M the Sun's mass. A moon at distance d sits at the share
d / r_H of its planet's sphere.
"""

from __future__ import annotations

import numpy as np


def hill_radius_km(semi_major_km: float, mass_kg: float, sun_mass_kg: float) -> float:
    """Hill radius in km from the orbit size and the two masses."""
    a = float(semi_major_km)
    ratio = float(mass_kg) / (3.0 * float(sun_mass_kg))
    return a * ratio ** (1.0 / 3.0)


def hill_share(distance_km: float, hill_radius: float) -> float:
    """A moon's distance as a fraction of its planet's Hill radius."""
    return float(distance_km) / float(hill_radius)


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


def phase_position(
    centre_xyz: np.ndarray, radius_units: float, phase_deg: float
) -> np.ndarray:
    """One body's fixed xy-plane position at the given phase angle."""
    phase = np.deg2rad(float(phase_deg))
    offset = np.array(
        [
            float(radius_units) * float(np.cos(phase)),
            float(radius_units) * float(np.sin(phase)),
            0.0,
        ],
        dtype=np.float64,
    )
    return np.asarray(centre_xyz, dtype=np.float64) + offset
