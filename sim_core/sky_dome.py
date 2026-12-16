"""Heliocentric to observer sky-dome conversion (Rig v4 F5.1).

Pure spherical astronomy: ecliptic heliocentric vector to equatorial
RA/Dec, GMST, and topocentric alt-az for a named observer. No ephemeris
dependency; callers pass baked positions.
"""
from __future__ import annotations

import math
from datetime import datetime, timezone

import numpy as np

OBLIQUITY_DEG = 23.439281
FULL_MOON_DIAMETER_DEG = 0.52


def ecliptic_to_equatorial(vec_au: np.ndarray) -> np.ndarray:
    eps = math.radians(OBLIQUITY_DEG)
    rot = np.array([[1.0, 0.0, 0.0],
                    [0.0, math.cos(eps), -math.sin(eps)],
                    [0.0, math.sin(eps), math.cos(eps)]])
    return rot @ np.asarray(vec_au, dtype=float)


def ra_dec_deg(vec_equatorial: np.ndarray) -> tuple[float, float]:
    x, y, z = np.asarray(vec_equatorial, dtype=float)
    ra = math.degrees(math.atan2(y, x)) % 360.0
    dec = math.degrees(math.atan2(z, math.hypot(x, y)))
    return ra, dec


def gmst_deg(when: datetime) -> float:
    """Greenwich mean sidereal time, degrees (IAU simplified formula)."""
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    jd = when.timestamp() / 86400.0 + 2440587.5
    t = (jd - 2451545.0) / 36525.0
    gmst = (280.46061837 + 360.98564736629 * (jd - 2451545.0)
            + 0.000387933 * t * t - t ** 3 / 38710000.0)
    return gmst % 360.0


def alt_az_deg(ra_deg: float, dec_deg: float, lat_deg: float,
               lon_deg: float, when: datetime) -> tuple[float, float]:
    """Topocentric altitude and azimuth (from north, eastward)."""
    lst = (gmst_deg(when) + lon_deg) % 360.0
    ha = math.radians((lst - ra_deg + 540.0) % 360.0 - 180.0)
    dec, lat = math.radians(dec_deg), math.radians(lat_deg)
    alt = math.asin(math.sin(dec) * math.sin(lat)
                    + math.cos(dec) * math.cos(lat) * math.cos(ha))
    az = math.atan2(-math.sin(ha),
                    math.tan(dec) * math.cos(lat)
                    - math.sin(lat) * math.cos(ha))
    return math.degrees(alt), math.degrees(az) % 360.0


def _to_equatorial(vec_au: np.ndarray, frame: str) -> np.ndarray:
    if frame == "equatorial":
        return np.asarray(vec_au, dtype=float)
    if frame == "ecliptic":
        return ecliptic_to_equatorial(vec_au)
    raise ValueError(f"unknown position frame {frame!r}")


def heliocentric_to_alt_az(target_au: np.ndarray, earth_au: np.ndarray,
                           lat_deg: float, lon_deg: float,
                           when: datetime,
                           target_frame: str = "ecliptic",
                           earth_frame: str = "ecliptic") -> dict:
    """Geocentric direction of a heliocentric target, as observer alt-az.

    Frames name the input coordinates: conic trajectory bodies are
    ecliptic, DE ephemeris positions are ICRF equatorial. Rotating an
    equatorial vector again was the Rig v5 sky proof bug (Moon altitude
    off by 7.2 degrees), so the caller states each frame and only
    ecliptic inputs get the obliquity rotation.
    """
    geo_eq = (_to_equatorial(target_au, target_frame)
              - _to_equatorial(earth_au, earth_frame))
    ra, dec = ra_dec_deg(geo_eq)
    alt, az = alt_az_deg(ra, dec, lat_deg, lon_deg, when)
    return {"ra_deg": ra, "dec_deg": dec, "alt_deg": alt, "az_deg": az,
            "distance_au": float(np.linalg.norm(geo_eq))}


def angular_separation_deg(a: tuple[float, float],
                           b: tuple[float, float]) -> float:
    """Separation between two (ra, dec) pairs, degrees."""
    ra1, dec1 = map(math.radians, a)
    ra2, dec2 = map(math.radians, b)
    cos_sep = (math.sin(dec1) * math.sin(dec2)
               + math.cos(dec1) * math.cos(dec2) * math.cos(ra1 - ra2))
    return math.degrees(math.acos(max(-1.0, min(1.0, cos_sep))))


def separation_in_moon_widths(sep_deg: float) -> float:
    return sep_deg / FULL_MOON_DIAMETER_DEG


def compass_point(az_deg: float) -> str:
    points = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
    return points[int(((az_deg % 360.0) + 22.5) // 45) % 8]
