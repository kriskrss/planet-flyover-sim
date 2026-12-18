"""Four moon systems stack bake math (render polish proof, Dec 17).

Exact dot counts are the truth claim: Neptune 16, Uranus 29,
Jupiter 115, Saturn 293, total 453. Close regular moons orbit in
the equatorial plane; far irregular moons are tilted, stretched,
and some run backward. Orbit shapes are schematic display
geometry, stated on screen in the proof film; counts and the
regular/irregular split direction are the declared facts.
Positions are analytic circular orbits so the loop closes when
each moon completes a whole number of turns in the film.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

MOON_CLEARANCE_FACTOR = 1.65
MOON_COUNTS = {"Neptune": 16, "Uranus": 29, "Jupiter": 115, "Saturn": 293}


def moon_system_positions(
    systems: list[dict[str, Any]],
    t_sec: np.ndarray,
    duration_sec: float,
    seed: int = 17,
) -> dict[str, np.ndarray]:
    """Per-system moon positions (frames, count, 3), loop-closed.

    Each system: name, center (x,y,z), radius_units (planet),
    extent_units (outermost moon orbit), regular_frac.
    Moon angular speed falls with orbit radius (Kepler-like) and
    is quantized to whole turns per film so frame 0 == loop end.
    """
    rng = np.random.default_rng(int(seed))
    t = np.asarray(t_sec, dtype=np.float64)
    out: dict[str, np.ndarray] = {}
    for system in systems:
        name = str(system["name"])
        count = int(system.get("count") or MOON_COUNTS[name])
        center = np.asarray(system["center"], dtype=np.float64)
        r_planet = float(system["radius_units"])
        extent = float(system["extent_units"])
        regular_frac = float(system.get("regular_frac", 0.35))
        n_regular = max(1, int(round(count * regular_frac)))
        # Orbit radii: regular moons close in, irregulars spread far.
        u = rng.uniform(0.0, 1.0, size=count)
        radii = np.empty(count)
        radii[:n_regular] = r_planet * 1.6 + (extent * 0.38 - r_planet * 1.6) * u[:n_regular]
        radii[n_regular:] = extent * (0.42 + 0.58 * u[n_regular:] ** 1.4)
        phase0 = rng.uniform(0.0, 2.0 * math.pi, size=count)
        # Whole turns per film, Kepler-like falloff, min 1 turn.
        turns = np.maximum(1, np.round(14.0 * (radii[0] / radii) ** 1.5)).astype(int)
        direction = np.ones(count)
        # Some irregulars run backward.
        retro = rng.uniform(0.0, 1.0, size=count) < 0.35
        direction[n_regular:] = np.where(retro[n_regular:], -1.0, 1.0)
        incl = np.zeros(count)
        incl[n_regular:] = rng.uniform(-0.65, 0.65, size=count - n_regular)
        node = rng.uniform(0.0, 2.0 * math.pi, size=count)
        phase = phase0[None, :] + direction[None, :] * turns[None, :] * (
            2.0 * math.pi * t[:, None] / float(duration_sec))
        x = radii[None, :] * np.cos(phase)
        y = radii[None, :] * np.sin(phase)
        # Tilt irregular orbits about their node axis (x-axis approx
        # after node rotation in plane).
        cos_n, sin_n = np.cos(node)[None, :], np.sin(node)[None, :]
        xr = x * cos_n - y * sin_n
        yr = x * sin_n + y * cos_n
        z = yr * np.sin(incl)[None, :]
        yr = yr * np.cos(incl)[None, :]
        pos = np.stack([xr, yr, z], axis=-1) + center[None, None, :]
        out[name] = pos.astype(np.float32)
    return out
