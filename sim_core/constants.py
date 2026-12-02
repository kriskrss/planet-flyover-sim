"""Astropy-checked physical constants, galactic defaults, and palette definitions."""

from pathlib import Path

import astropy.constants as const
import astropy.units as u

# Distance and time unit conversions
PC_TO_LY: float = float((1.0 * u.pc).to(u.lyr).value)
AU_TO_KM: float = float((1.0 * u.AU).to(u.km).value)
AU_TO_LY: float = float((1.0 * u.AU).to(u.lyr).value)
KM_PER_LY: float = float((1.0 * u.lyr).to(u.km).value)

SEC_PER_DAY: float = 86400.0
DAYS_PER_JULIAN_YR: float = 365.25
SEC_PER_JULIAN_YR: float = DAYS_PER_JULIAN_YR * SEC_PER_DAY

# Velocity and gravitational constants in N-body and galactic units
KMS_TO_KPC_PER_MYR: float = float((1.0 * u.km / u.s).to(u.kpc / u.Myr).value)
KMS_TO_AU_PER_YR: float = float((1.0 * u.km / u.s).to(u.AU / u.yr).value)
G_AU_YR_MSUN: float = float((const.G * const.M_sun).to(u.AU**3 / u.yr**2).value)
G_KPC_MYR_MSUN: float = float((const.G * const.M_sun).to(u.kpc**3 / u.Myr**2).value)

# Solar system body masses in units of solar mass (IAU / JPL DE421)
PLANET_MASSES_MSUN: dict[str, float] = {
    "Sun": 1.0,
    "Mercury": 1.0 / 6023600.0,
    "Venus": 1.0 / 408523.71,
    "Earth": 1.0 / 332946.0487,
    "Moon": 1.0 / 27068700.3875,
    "Mars": 1.0 / 3098708.0,
    "Jupiter": 1.0 / 1047.3486,
    "Saturn": 1.0 / 3497.898,
    "Uranus": 1.0 / 22902.98,
    "Neptune": 1.0 / 19412.24,
    "Pluto": 1.0 / 135200000.0,
}

# Standard galactic parameters
DEFAULT_R0_KPC: float = 8.178
DEFAULT_V_CIRC_KMS: float = 232.0
DEFAULT_Z_SUN_PC: float = 20.8
DEFAULT_Z_AMP_PC: float = 68.0
DEFAULT_Z_PERIOD_MYR: float = 64.0

# Observatory Dark house palette (decision D2)
PALETTE: dict[str, str] = {
    "space_bg": "#05070B",
    "core_gold": "#FFD27D",
    "core_white": "#FFF6E5",
    "cyan_wave": "#4CC9F0",
    "trail_coral": "#FF5964",
    "trail_amber": "#F7A072",
    "label_white": "#F4F7FA",
    "hook_mint": "#A8E6CF",
}


def default_data_dir() -> Path:
    """Return the path to the repository read-only data directory."""
    return Path(__file__).resolve().parent.parent / "data"
