"""The birth of the solar system, for the planet_birth actor.

A cloud falls in, spins up and flattens into a disc. The Sun lights up, dust
gathers, four giant planets carve gaps, the gas clears and eight planets stay.

One scene unit is not a real length: orbits are drawn at 6.2 * sqrt(distance in
AU), so near and far planets fit one picture. Everything on an orbit turns at a
rate that falls as radius ** -1.5, as Kepler's third law asks, in drawn units.

Gaps sit on each planet's real place in the picture and deepen as it grows. The
spiral wakes follow the standard shape for a planet in a disc (Rafikov 2002).
The cloud's fall is a drawn sequence, not a solved collapse.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from scipy.interpolate import PchipInterpolator

SCALE = 6.2  # drawn radius of a 1 AU orbit
AGE_BILLION_YEARS = 4.567   # oldest solids: Connelly et al. 2012, 2017
GAS_GONE_MYR = 3.8          # Wang et al. 2017
SUN_R = 1.45
TURN = 0.12                 # rad per film second at Jupiter's orbit
DISC = (2.7, 44.0)

# name: (distance in AU, drawn radius, angle at the end in degrees,
#        film seconds over which it grows)
PLANETS: dict[str, tuple[float, float, float, tuple[float, float]]] = {
    "Mercury": (0.387, 0.20, 205.0, (26.5, 30.0)),
    "Venus": (0.723, 0.33, 262.0, (26.5, 30.5)),
    "Earth": (1.000, 0.35, 20.0, (26.8, 31.0)),
    "Mars": (1.524, 0.25, 118.0, (26.8, 30.5)),
    "Jupiter": (5.203, 1.55, 108.0, (16.0, 21.5)),
    "Saturn": (9.537, 1.15, 290.0, (17.5, 23.0)),
    "Uranus": (19.19, 0.72, 350.0, (19.0, 24.5)),
    "Neptune": (30.07, 0.72, 318.0, (19.5, 25.0)),
}
GIANTS = ("Jupiter", "Saturn", "Uranus", "Neptune")
GAP_HALF_WIDTH = {"Jupiter": 2.1, "Saturn": 1.7, "Uranus": 1.7, "Neptune": 2.0}
WAKE = {"Jupiter": 1.0, "Saturn": 0.75, "Uranus": 0.4, "Neptune": 0.45}
BELT = (6.2 * math.sqrt(2.15), 6.2 * math.sqrt(3.25))   # main asteroid belt
KUIPER = (6.2 * math.sqrt(38.0), 6.2 * math.sqrt(48.0))
IGNITE = 11.6                # film second at which the young Sun lights up
CLEAR = (25.5, 30.0)         # film seconds over which the gas clears
FORM = (6.5, 11.8)           # film seconds over which cloud becomes disc


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def orbit_r(name: str) -> float:
    return SCALE * math.sqrt(PLANETS[name][0])


def omega(r):
    """Turning rate in the picture, falling outward as Kepler's law asks."""
    return TURN * (np.asarray(r, dtype=np.float64) / orbit_r("Jupiter")) ** -1.5


def angle(name: str, t, end: float):
    return math.radians(PLANETS[name][2]) + omega(orbit_r(name)) * (np.asarray(t) - end)


def position(name: str, t, end: float) -> np.ndarray:
    r, a = orbit_r(name), angle(name, t, end)
    return np.stack([r * np.cos(a), r * np.sin(a), np.zeros_like(a)], axis=-1)


def growth(name: str, t) -> np.ndarray:
    lo, hi = PLANETS[name][3]
    return smooth((np.asarray(t, dtype=np.float64) - lo) / (hi - lo))


def height(r):
    """Half thickness of the gas disc, flaring outward."""
    return 0.040 * r * (r / 14.0) ** 0.25


def gap(r, t: float):
    """Share of the dust left at radius r as the giants sweep their paths."""
    out = np.ones_like(r)
    for name in GIANTS:
        x = (r - orbit_r(name)) / GAP_HALF_WIDTH[name]
        out = out * (1.0 - 0.96 * float(growth(name, t)) * np.exp(-x ** 4))
    return out


def rings(r, t: float):
    """Bright rings where dust piles up, as young discs show (HL Tau, ALMA 2015)."""
    a = 0.55 * float(smooth((t - 11.0) / 6.0))
    x = np.log(r)
    return 1.0 + a * (0.62 * np.sin(17.0 * x + 0.6) + 0.38 * np.sin(29.0 * x + 2.0))


def wake_angle(name: str, r):
    """Angle ahead of the planet at which its spiral wake sits (Rafikov 2002)."""
    q = np.maximum(r / orbit_r(name), 1e-3)
    b, h = 0.25, 0.075
    k1, k2 = 1.0 / (1.0 + b), 1.0 / (1.0 - 1.5 + b)
    return -np.sign(q - 1.0) / h * (q ** (1.0 + b) * (k1 - k2 * q ** -1.5) - (k1 - k2))


def gas_left(r, t: float):
    """The gas clears from the inside out."""
    lo, hi = CLEAR
    front = DISC[0] + (1.35 * DISC[1] - DISC[0]) * (t - lo) / (hi - lo)
    return smooth((r - front) / 9.0 + 0.5) if t > lo - 1.5 else np.ones_like(r)


def camera_lookup(end: float):
    def where(name: str, t: float = 0.0) -> np.ndarray:
        low = name.strip().lower()
        if low == "sun":
            return np.zeros(3)
        for p in PLANETS:
            if p.lower() == low:
                return position(p, float(t), end)
        raise ValueError(f"unknown planet_birth camera target {name!r}")
    return where


def clock(actor: Any, t):
    """Millions of years since the cloud began to fall."""
    # Smooth, and never overshoots, so time cannot slip backward between keys.
    a, b = np.array(actor.clock_keys, dtype=np.float64).T
    x = np.clip(np.atleast_1d(t), a[0], a[-1])
    return np.maximum(10.0 ** PchipInterpolator(a, np.log10(b + 0.05))(x) - 0.05, 0.0)


def bake_birth(spec: Any, actor: Any) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    end = float(spec.duration_sec)
    t = np.arange(int(round(end * float(spec.fps)))) / float(spec.fps)
    names = ["Sun", *PLANETS]
    pos = np.stack([np.zeros((len(t), 3))] + [position(p, t, end) for p in PLANETS], axis=1)
    myr = clock(actor, t)
    return ({"positions": pos, "names": np.asarray(names), "myr": myr}, {
        "birth_age_billion_years": AGE_BILLION_YEARS,
        "birth_gas_gone_million_years": GAS_GONE_MYR,
        "birth_planets": len(PLANETS),
        "birth_end_million_years": float(myr[-1]),
        "birth_grains": int(actor.grain_count),
    })
