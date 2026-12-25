"""Saturn's rings and the ring rain, in units of Saturn's equatorial radius.

Real: the planet's flattened shape, where each ring lies, how fast ice circles at
each distance, and the latitudes that ice grains reach when they slide down the
lines of a simple bar-magnet field. The rate, about 10 tonnes a second, and the
lifetime, less than 100 million years, are published estimates.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

RADIUS_KM = 60_268.0
POLAR = 54_364.0 / RADIUS_KM
RING_IN, RING_OUT = 1.239, 2.27       # C ring's inner edge to the A ring's outer edge
GM = 3.7931e7                         # km^3 / s^2
TONNES_PER_SEC = 10.0                 # "as much as 10,000 kilograms a second" (SwRI, 2018)
LIFE_MYR = 100.0                      # "less than 100 million years" (O'Donoghue, 2018)
HOURS_PER_SEC = 0.12                  # ring motion: film seconds to real hours
SPIN_HOURS = 10.7
FADE = (24.0, 33.0)                   # film seconds over which the rings run out; the film ends just before
SUN = np.array([math.cos(math.radians(24.0)), 0.0, math.sin(math.radians(24.0))])


def period_hours(r):
    """Time for ice at r planet radii to circle Saturn once."""
    a = np.asarray(r, dtype=np.float64) * RADIUS_KM
    return 2.0 * math.pi * np.sqrt(a ** 3 / GM) / 3600.0


def landing_latitude(r):
    """Latitude in degrees where a dipole field line from the ring at r meets the planet."""
    lat = np.zeros_like(np.asarray(r, dtype=np.float64))
    for _ in range(30):               # the planet is flattened, so solve by steps
        g = np.arctan(np.tan(lat))
        surf = POLAR / np.sqrt((POLAR * np.cos(g)) ** 2 + np.sin(g) ** 2)
        lat = np.arccos(np.sqrt(np.clip(surf / np.asarray(r, dtype=np.float64), 0.0, 1.0)))
    return np.degrees(lat)


def tonnes(t):
    return TONNES_PER_SEC * np.asarray(t, dtype=np.float64)


def years_ahead(t):
    """Millions of years passed, in the last part of the film."""
    x = np.clip((np.asarray(t, dtype=np.float64) - FADE[0]) / (FADE[1] - FADE[0]), 0.0, 1.0)
    return LIFE_MYR * x


def ring_left(t) -> float:
    """Share of the rings still there, falling evenly from 1 to 0."""
    return float(1.0 - years_ahead(t) / LIFE_MYR)


def rain_level(t: float) -> float:
    def s(a: float, b: float) -> float:
        x = min(max((t - a) / (b - a), 0.0), 1.0)
        return x * x * (3.0 - 2.0 * x)
    return s(9.0, 12.0) * (1.0 - 0.85 * s(FADE[0] + 3.0, FADE[1] - 1.0))


def camera_lookup(name: str, _t: float = 0.0) -> np.ndarray:
    spots = {"saturn": (0.0, 0.0, 0.0), "ring": (0.0, -1.75, 0.0),
             "inner edge": (0.0, -1.2, 0.0), "rain": (0.0, -0.95, 0.35)}
    key = name.strip().lower()
    if key not in spots:
        raise ValueError(f"unknown camera target {name!r}: use {', '.join(spots)}")
    return np.array(spots[key])


def bake_rain(spec: Any, _actor: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    n = int(round(float(spec.duration_sec) * float(spec.fps)))
    t = np.arange(n) / float(spec.fps)
    lat = landing_latitude(np.array([1.3, 1.9]))
    track = {"tonnes": tonnes(t), "myr_ahead": years_ahead(t),
             "ring_left": np.array([ring_left(x) for x in t])}
    truth = {"rain_tonnes_per_sec": TONNES_PER_SEC, "rain_life_myr": LIFE_MYR,
             "rain_tonnes_total": float(tonnes(float(spec.duration_sec))),
             "rain_lat_low_deg": float(lat[0]), "rain_lat_high_deg": float(lat[1])}
    return track, truth
