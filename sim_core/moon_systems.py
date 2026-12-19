"""Four moon systems stack bake math (render polish proof, Dec 17).

Exact dot counts are the truth claim: Neptune 16, Uranus 29,
Jupiter 115, Saturn 293, total 453. Close regular moons orbit in
the equatorial plane; far irregular moons are tilted, stretched,
and some run backward. Orbit shapes are schematic display
geometry, stated on screen in the proof film; counts and the
regular/irregular split direction are the declared facts.
Positions are analytic circular orbits so the loop closes when
each moon completes a whole number of turns in the film.

Rig v7 Phase 1: every moon orbit clears the planet disc by
``MOON_CLEARANCE_FACTOR`` planet radii, and the swarm tint is
derived pale/desaturated from the system colour so moon dots
never share the planet's fill (the Dec 17 Neptune camouflage).
The central body is a textured hero planet in the runner; this
module owns the bake-side geometry and tint truth.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

MOON_CLEARANCE_FACTOR = 1.65
MOON_COUNTS = {"Neptune": 16, "Uranus": 29, "Jupiter": 115, "Saturn": 293}

#: Inner moon-clearance buffer, in planet radii. Regular moons
#: start here; nothing orbits inside it, so the textured disc and
#: its atmosphere rim read clean against the swarm (V6).
MOON_CLEARANCE_FACTOR = 1.65


def moon_swarm_tint(color_hex: str) -> str:
    """Pale desaturated swarm tint derived from a system colour.

    Mixes the declared colour 72% toward white. Neptune #4CC9F0
    becomes a pale ice tint far from the textured blue disc, so
    V6 swarm separation passes by construction instead of by
    spec-author discipline. Deterministic, no RNG.
    """
    text = str(color_hex or "#FFD27D").strip().lstrip("#")
    if len(text) != 6:
        raise ValueError(f"color_hex must be #RRGGBB, got {color_hex!r}")
    rgb = [int(text[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]
    pale = [c + (1.0 - c) * 0.72 for c in rgb]
    return "#" + "".join(f"{round(c * 255):02X}" for c in pale)


def moon_orbit_radii(system: dict[str, Any],
                     rng: np.random.Generator) -> np.ndarray:
    """Orbit radii for one system, clearance-enforced.

    Regular moons sit between the clearance radius and 62% of the
    extent (never inside the planet: the pre-v7 formula ran
    Jupiter regulars down to 0.87 units against a 1.1-unit disc).
    Irregulars spread from max(42% extent, clearance) to extent.
    """
    name = str(system["name"])
    count = int(system.get("count") or MOON_COUNTS[name])
    r_planet = float(system["radius_units"])
    extent = float(system["extent_units"])
    clearance = MOON_CLEARANCE_FACTOR * r_planet
    if extent <= clearance:
        raise ValueError(
            f"moon system {name}: extent_units {extent} must clear "
            f"{MOON_CLEARANCE_FACTOR} x radius_units {r_planet} "
            f"= {clearance:.3f}; widen the system or shrink the planet")
    regular_frac = float(system.get("regular_frac", 0.35))
    n_regular = max(1, int(round(count * regular_frac)))
    u = rng.uniform(0.0, 1.0, size=count)
    radii = np.empty(count)
    regular_outer = max(clearance * 1.08, min(extent * 0.62, extent))
    radii[:n_regular] = clearance + (
        regular_outer - clearance) * u[:n_regular]
    irregular_inner = max(extent * 0.42, clearance)
    radii[n_regular:] = irregular_inner + (
        extent - irregular_inner) * u[n_regular:] ** 1.4
    return radii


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
    Every position stays at least MOON_CLEARANCE_FACTOR planet
    radii from the centre in 3D.
    """
    rng = np.random.default_rng(int(seed))
    t = np.asarray(t_sec, dtype=np.float64)
    out: dict[str, np.ndarray] = {}
    for system in systems:
        name = str(system["name"])
        count = int(system.get("count") or MOON_COUNTS[name])
        center = np.asarray(system["center"], dtype=np.float64)
        radii = moon_orbit_radii(system, rng)
        regular_frac = float(system.get("regular_frac", 0.35))
        n_regular = max(1, int(round(count * regular_frac)))
        phase0 = rng.uniform(0.0, 2.0 * math.pi, size=count)
        # Whole turns per film, Kepler-like falloff, min 1 turn.
        turns = np.maximum(
            1, np.round(14.0 * (radii.min() / radii) ** 1.5)).astype(int)
        direction = np.ones(count)
        retro = rng.uniform(0.0, 1.0, size=count) < 0.35
        direction[n_regular:] = np.where(retro[n_regular:], -1.0, 1.0)
        incl = np.zeros(count)
        incl[n_regular:] = rng.uniform(-0.65, 0.65, size=count - n_regular)
        node = rng.uniform(0.0, 2.0 * math.pi, size=count)
        phase = phase0[None, :] + direction[None, :] * turns[None, :] * (
            2.0 * math.pi * t[:, None] / float(duration_sec))
        x = radii[None, :] * np.cos(phase)
        y = radii[None, :] * np.sin(phase)
        cos_n, sin_n = np.cos(node)[None, :], np.sin(node)[None, :]
        xr = x * cos_n - y * sin_n
        yr = x * sin_n + y * cos_n
        z = yr * np.sin(incl)[None, :]
        yr = yr * np.cos(incl)[None, :]
        pos = np.stack([xr, yr, z], axis=-1) + center[None, None, :]
        out[name] = pos.astype(np.float32)
    return out
