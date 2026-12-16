"""Pure-NumPy math for the eighty Jupiters film.

DEPRECATED FOR NEW V2 FILMS (Phase 2 A1): New simulations should use
spec.yaml v2 (`actors` + `scene_package.json` + `blender_kit/scene_runner.py`)
instead of Blender-side *_math.py shims. Kept intact for Brief 45 v1 parity.

No astropy and no package-level imports beyond NumPy and the
standard library, so a Blender template can load this file
directly (the gravity_sheet pattern): inside Blender the system
python has no astropy, and sim_core's __init__ imports it. The
bake module (sim_core/eighty_jupiters.py) imports these same
functions, so the numbers the tests check are the numbers the
film draws.

The film compares two bodies whose published values come in
mixed units: Jupiter in kilometres and kilograms (NASA
Planetary Fact Sheet) and the star EBLM J0555-57Ab in Jupiter
masses and Jupiter radii (von Boetticher et al. 2017). Every
conversion runs through the declared Jupiter and Sun values, so
the star's mass in kilograms and in Suns, its radius in
kilometres, and the hydrogen-burning limit in Jupiter masses
all come out of the one declared table.
"""

from __future__ import annotations

import math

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


def mass_in_jupiters(mass_kg: float, jupiter_mass_kg: float) -> float:
    """A mass in kg expressed in Jupiter masses."""
    return float(mass_kg) / float(jupiter_mass_kg)


def mass_in_suns(mass_kg: float, sun_mass_kg: float) -> float:
    """A mass in kg expressed in solar masses."""
    return float(mass_kg) / float(sun_mass_kg)


def star_mass_kg(mass_mjup: float, jupiter_mass_kg: float) -> float:
    """The star's mass in kg from its published Jupiter masses."""
    return float(mass_mjup) * float(jupiter_mass_kg)


def star_radius_km(radius_rjup: float, jupiter_radius_km: float) -> float:
    """The star's radius in km from its published Jupiter radii."""
    return float(radius_rjup) * float(jupiter_radius_km)


def burning_limit_mjup(
    limit_msun: float, sun_mass_kg: float, jupiter_mass_kg: float
) -> float:
    """The hydrogen-burning limit in Jupiter masses.

    The limit is published in solar masses; the film states it in
    Jupiter masses, converted through the declared Sun and
    Jupiter masses.
    """
    return float(limit_msun) * float(sun_mass_kg) / float(jupiter_mass_kg)
