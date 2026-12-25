"""Santa's sled around the galactic snowman, for the santa_sled actor.

Imagined: the sled, the reindeer and the snowman. Real: the lap time and the
direction of travel, the order of the planets, the trailing spiral arms, and
the size and place of the Fermi bubbles that the snowman melts into.

Scene units follow sun_voyage: 1000 units is 15 kpc, +x points from today's Sun
to the galactic centre, +y along today's direction of travel, +z to galactic
north. The sled is hugely enlarged, and grows again as the camera pulls back.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from sim_core.constants import DEFAULT_V_CIRC_KMS
from sim_core.sun_voyage import (
    LAP_MYR,
    PLANETS,
    R0_UNITS,
    SUN_RADIUS,
    UNITS_PER_KPC,
    elapsed_myr,
    path_table,
    planet_position,
    sun_position,
)

LY_PER_KPC = 3261.56
# Su, Slatyer and Finkbeiner 2010: about 25,000 light years each way.
BUBBLE_LY = 25_000.0
BUBBLE_UNITS = BUBBLE_LY / LY_PER_KPC * UNITS_PER_KPC
BUBBLE_FOUND_YEAR = 2010

# Sled units: x forward, y left, z up from the snow.
SUN_AT = (-0.62, 0.0, 1.62)
SUN_R = 0.74
TEAM_AT = (4.2, 0.0, 1.0)
# name: (x, y, radius) of the globe each reindeer carries, in true order.
TEAM: dict[str, tuple[float, float, float]] = {
    name: (3.7 + 2.45 * (i // 2), 0.68 if i % 2 == 0 else -0.68, r)
    for i, (name, r) in enumerate(zip(PLANETS, (
        0.22, 0.29, 0.30, 0.25, 0.44, 0.36, 0.33, 0.32)))}
SADDLE_Z = 1.62
# Radians further round their orbits than in sun-around-milky-way, so Saturn
# and Uranus fly to the team from beyond the Sun and not past the camera, and
# Jupiter stays clear of the opening text. Neither film
# claims a date for the planets' places.
TURN = {"Jupiter": 0.5, "Saturn": 4.3, "Uranus": 3.4}


def smooth_keys(keys, t):
    """Smooth value through (second, value) keys, flat at both ends."""
    from blender_kit.camera_rigs import _eval_pchip, _pchip_slopes

    kt = np.array([k[0] for k in keys], dtype=np.float64)
    kv = np.array([k[1] for k in keys], dtype=np.float64)
    if len(kt) == 1:
        return float(kv[0])
    return float(_eval_pchip(kt, kv, _pchip_slopes(kt, kv),
                             float(np.clip(t, kt[0], kt[-1]))))


def frame_at(q: float, gain: float) -> tuple[np.ndarray, np.ndarray]:
    """(point on the snow, rows forward/left/up) at a distance along the path."""
    p = sun_position(q, gain)
    fwd = sun_position(q + 0.05, gain) - sun_position(q - 0.05, gain)
    fwd /= np.linalg.norm(fwd)
    left = np.cross([0.0, 0.0, 1.0], fwd)
    left /= np.linalg.norm(left)
    return p, np.stack([fwd, left, np.cross(fwd, left)])


def sled_point(s: float, scale: float, gain: float, at) -> np.ndarray:
    """World place of a sled-unit point. The team bends along the path."""
    p, axes = frame_at(s + scale * at[0], gain)
    return p + scale * (at[1] * axes[1] + at[2] * axes[2])


def ramp(x: float, a: float, b: float) -> float:
    q = min(1.0, max(0.0, (x - a) / (b - a)))
    return q * q * (3.0 - 2.0 * q)


def sun_radius(scale: float, real: float) -> float:
    """The Sun shrinks a little to fit the sled."""
    return scale * SUN_R + ramp(real, 0.1, 0.9) * (SUN_RADIUS - scale * SUN_R)


def orbit_offset(name: str, q, gain: float) -> np.ndarray:
    """From the Sun to a planet, at a distance along the Sun's path."""
    q = np.asarray(q, dtype=np.float64) + TURN.get(name, 0.0) * PLANETS[name][1] / (2.0 * math.pi)
    return planet_position(name, q, gain) - sun_position(q, gain)


def planet_place(name: str, s: float, scale: float, gain: float, real: float
                 ) -> tuple[np.ndarray, float]:
    """(place, radius): on its orbit when real is 1, on its reindeer when 0."""
    x, y, r = TEAM[name]
    seat = sled_point(s, scale, gain, (x - 0.05, y, SADDLE_Z + 0.8 * r))
    # The inner planets leave their orbits first.
    late = 0.3 * list(TEAM).index(name) / 7.0
    k = ramp(real, late, late + 0.7)
    if k <= 0.0:
        return seat, r * scale
    sun = sled_point(s, scale, gain, SUN_AT)
    orbit = orbit_offset(name, s, gain)
    # Curving in past the Sun keeps the big outer planets away from the camera.
    return (sun + (1.0 - k) * (seat - sun) + k ** 1.9 * orbit,
            r * scale + k ** 1.9 * (PLANETS[name][2] - r * scale))


def camera_lookup(actor: Any, duration: float):
    """Named camera targets: Sun, Sled (the whole team) and Galactic centre."""
    table = path_table(actor.speed_keys, duration)
    gain = float(actor.wave_gain)

    def where(name: str, t: float) -> np.ndarray:
        key = name.lower()
        if key == "galactic centre":
            return np.zeros(3)
        s = float(np.interp(t, *table))
        scale = smooth_keys(actor.scale_keys, t)
        return sled_point(s, scale, gain, SUN_AT if key == "sun" else TEAM_AT)
    return where


def bake_santa(spec: Any, actor: Any) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    n = int(round(float(spec.duration_sec) * float(spec.fps)))
    t = np.arange(n) / float(spec.fps)
    s = np.interp(t, *path_table(actor.speed_keys, float(spec.duration_sec)))
    gain = float(actor.wave_gain)
    scale = np.array([smooth_keys(actor.scale_keys, x) for x in t])
    names = ["Sun", *TEAM, "Sled"]
    real = np.array([smooth_keys(actor.real_keys, x) for x in t])
    pos = np.array([[sled_point(a, k, gain, SUN_AT),
                     *[planet_place(p, a, k, gain, r)[0] for p in TEAM],
                     sled_point(a, k, gain, TEAM_AT)] for a, k, r in zip(s, scale, real)])
    melt = np.array([smooth_keys(actor.melt_keys, x) for x in t])
    return ({"path": s, "myr": elapsed_myr(s), "scale": scale, "melt": melt, "real": real,
             "positions": pos, "names": np.asarray(names)}, {
        "santa_speed_kms": DEFAULT_V_CIRC_KMS,
        "santa_lap_myr": LAP_MYR,
        "santa_bubble_ly": BUBBLE_UNITS / UNITS_PER_KPC * LY_PER_KPC,
        "santa_bubble_found_year": BUBBLE_FOUND_YEAR,
        "santa_planets": len(TEAM),
        "santa_wave_gain": gain,
        "santa_laps_shown": float((s[-1] - s[0]) / (2.0 * math.pi * R0_UNITS)),
    })
