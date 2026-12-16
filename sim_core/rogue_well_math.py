"""Pure-NumPy math for the rogue planet well film.

DEPRECATED FOR NEW V2 FILMS (Phase 2 A1): New simulations should use
spec.yaml v2 (`actors` + `scene_package.json` + `blender_kit/scene_runner.py`)
instead of Blender-side *_math.py shims. Kept intact for Brief 45 v1 parity.

No astropy and no package-level imports beyond NumPy and the
standard library, so a Blender template can load this file
directly (the gravity_sheet pattern): inside Blender the system
python has no astropy, and sim_core's __init__ imports it. The
bake module (sim_core/rogue_well.py) imports these same
functions, so the numbers the tests check are the numbers the
film draws.

The film's declared values come in mixed units: Jupiter in
kilometres and kilograms (NASA Planetary Fact Sheet), the rogue
planet PSO J318.5-22 in Jupiter masses and Jupiter radii (Liu et
al. 2013, the discovery paper), and the Sun in kilometres and
kilograms (NASA Sun Fact Sheet). Every conversion runs through
the declared Jupiter values.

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


def planet_mass_kg(mass_mjup: float, jupiter_mass_kg: float) -> float:
    """The planet's mass in kg from its published Jupiter masses."""
    return float(mass_mjup) * float(jupiter_mass_kg)


def planet_radius_km(radius_rjup: float, jupiter_radius_km: float) -> float:
    """The planet's radius in km from its published Jupiter radii."""
    return float(radius_rjup) * float(jupiter_radius_km)


def escape_speed_km_s(mass_kg: float, radius_km: float) -> float:
    """Surface escape speed of a body from its mass and radius, km/s."""
    return math.sqrt(2.0 * G_SI * float(mass_kg) / (float(radius_km) * 1000.0)) / 1000.0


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


def orbit_escape_speed_km_s(star_mass_kg: float, distance_km: float) -> float:
    """Escape speed from the star at a stated distance, km/s.

    This is the depth of the star's potential at that distance
    stated as a speed: the sheet under a body orbiting there
    sits ladder_depth of this speed below the flat.
    """
    return (
        math.sqrt(2.0 * G_SI * float(star_mass_kg) / (float(distance_km) * 1000.0))
        / 1000.0
    )


def star_pull_ms2(star_mass_kg: float, distance_km: float) -> float:
    """The star's gravitational acceleration at a stated distance, m/s^2.

    This is the slope the sheet runs at that distance: the pull
    a body there feels toward the star.
    """
    r_m = float(distance_km) * 1000.0
    return float(G_SI * float(star_mass_kg) / r_m**2)


def well_ramp(t_sec: np.ndarray, start_sec: float, end_sec: float) -> np.ndarray:
    """Smoothstep ramp: 0 before start, 1 after end."""
    t = np.asarray(t_sec, dtype=np.float64)
    u = np.clip((t - float(start_sec)) / (float(end_sec) - float(start_sec)), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)
