"""Path of the Sun and planets around the Milky Way, for the sun_voyage actor.

Real: the lap time, the direction of travel, the phase and period of the
Sun's rise and fall, and the planets' orbital plane, which keeps its fixed
60 degree tilt to the galaxy. Enlarged so one frame can hold them: the Sun,
the planets, their orbits, and the height of the wave.

Scene units: 1000 units is 15 kpc. +x points from today's Sun to the
galactic centre, +y along today's direction of travel, +z to galactic north.
The galaxy is held still, so the Sun's own path shows.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from sim_core.constants import (
    DEFAULT_R0_KPC,
    DEFAULT_V_CIRC_KMS,
    DEFAULT_Z_AMP_PC,
    DEFAULT_Z_PERIOD_MYR,
    DEFAULT_Z_SUN_PC,
    KMS_TO_KPC_PER_MYR,
)

UNITS_PER_KPC = 1000.0 / 15.0
R0_UNITS = DEFAULT_R0_KPC * UNITS_PER_KPC
LAP_MYR = 2.0 * math.pi * DEFAULT_R0_KPC / (DEFAULT_V_CIRC_KMS * KMS_TO_KPC_PER_MYR)
SUN_AGE_MYR = 4568.0
# Ecliptic north pole in galactic longitude and latitude.
ECLIPTIC_POLE_LB_DEG = (96.38, 29.81)

# name: (orbit radius, loop length along the Sun's path, body radius), units.
# Order is real. Sizes and spacings are compressed so all eight fit.
PLANETS: dict[str, tuple[float, float, float]] = {
    "Mercury": (2.7, 15.0, 0.20), "Venus": (3.8, 22.0, 0.31),
    "Earth": (5.0, 29.0, 0.33), "Mars": (6.3, 38.0, 0.26),
    "Jupiter": (9.0, 62.0, 0.86), "Saturn": (12.2, 88.0, 0.70),
    "Uranus": (15.6, 124.0, 0.48), "Neptune": (19.0, 168.0, 0.47),
}
SUN_RADIUS = 1.55
START_ANGLE = {"Mercury": 0.4, "Venus": 2.5, "Earth": 5.3, "Mars": 3.7,
               "Jupiter": 1.5, "Saturn": 4.5, "Uranus": 6.0, "Neptune": 2.9}


def ecliptic_axes() -> np.ndarray:
    """Rows: two axes in the planets' plane, then its north pole."""
    lon, lat = (math.radians(v) for v in ECLIPTIC_POLE_LB_DEG)
    pole = np.array([math.cos(lat) * math.cos(lon), math.cos(lat) * math.sin(lon),
                     math.sin(lat)])
    u = np.cross([0.0, 0.0, 1.0], pole)
    u /= np.linalg.norm(u)
    return np.stack([u, np.cross(pole, u), pole])


def elapsed_myr(path):
    """Million years from today for a distance along the galactic circle."""
    return np.asarray(path) / (2.0 * math.pi * R0_UNITS) * LAP_MYR


def sun_position(path, wave_gain: float) -> np.ndarray:
    s = np.asarray(path, dtype=np.float64)
    ang = math.pi - s / R0_UNITS  # clockwise seen from galactic north
    phase = math.asin(DEFAULT_Z_SUN_PC / DEFAULT_Z_AMP_PC) \
        + 2.0 * math.pi * elapsed_myr(s) / DEFAULT_Z_PERIOD_MYR
    z = wave_gain * DEFAULT_Z_AMP_PC / 1000.0 * UNITS_PER_KPC * np.sin(phase)
    return np.stack([R0_UNITS * np.cos(ang), R0_UNITS * np.sin(ang), z], axis=-1)


def planet_position(name: str, path, wave_gain: float) -> np.ndarray:
    s = np.asarray(path, dtype=np.float64)
    radius, loop, _ = PLANETS[name]
    e = ecliptic_axes()
    a = START_ANGLE[name] + 2.0 * math.pi * s / loop
    return sun_position(s, wave_gain) + radius * (
        np.cos(a)[..., None] * e[0] + np.sin(a)[..., None] * e[1])


def path_table(keys: list[tuple[float, float]], duration: float
               ) -> tuple[np.ndarray, np.ndarray]:
    """(t, distance along the path) for (t_sec, units per second) keys."""
    from blender_kit.camera_rigs import _eval_pchip, _pchip_slopes

    kt = np.array([k[0] for k in keys], dtype=np.float64)
    ky = np.log([k[1] for k in keys])
    slopes = _pchip_slopes(kt, ky)
    t = np.linspace(-0.1, duration + 0.1, int((duration + 0.2) * 240) + 1)
    speed = np.exp([_eval_pchip(kt, ky, slopes, float(x)) for x in t])
    s = np.concatenate([[0.0], np.cumsum(0.5 * (speed[1:] + speed[:-1]) * np.diff(t))])
    return t, s - np.interp(0.0, t, s)


def bake_voyage(spec: Any, actor: Any) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    n = int(round(float(spec.duration_sec) * float(spec.fps)))
    t = np.arange(n) / float(spec.fps)
    tt, ss = path_table(actor.speed_keys, float(spec.duration_sec))
    s = np.interp(t, tt, ss)
    myr = elapsed_myr(s)
    gain = float(actor.wave_gain)
    names = ["Sun", *PLANETS]
    pos = np.stack([sun_position(s, gain)] + [
        planet_position(p, s, gain) for p in PLANETS], axis=1)
    tilt = math.degrees(math.acos(ecliptic_axes()[2, 2]))
    return ({"path": s, "myr": myr, "positions": pos, "names": np.asarray(names)}, {
        "voyage_speed_kms": DEFAULT_V_CIRC_KMS,
        "voyage_lap_myr": LAP_MYR,
        "voyage_laps_so_far": SUN_AGE_MYR / LAP_MYR,
        "voyage_planet_plane_tilt_deg": tilt,
        "voyage_wave_period_myr": DEFAULT_Z_PERIOD_MYR,
        "voyage_wave_gain": gain,
        "voyage_end_myr": float(myr[-1]),
    })


def screen_track(spec: Any, positions: np.ndarray, width: int, height: int
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pixel x, y and depth of every body in every frame."""
    from blender_kit.camera_rigs import ContinuousOrbitRig

    rig = ContinuousOrbitRig.from_spec_camera(spec.camera, width=width, height=height)
    fps, out = float(spec.fps), []
    for i, bodies in enumerate(positions):
        def where(name: str, _t: float, sun=bodies[0]) -> np.ndarray:
            return sun if name.lower() == "sun" else np.zeros(3)

        pos, _aim, right, up, back = rig.evaluate_full(i / fps, where)
        q = (bodies - np.asarray(pos)) @ np.stack([right, up, back]).T
        z = -q[:, 2]
        f = 0.5 * width / math.tan(math.radians(rig.evaluate_fov_x_deg(i / fps)) * 0.5)
        safe = np.where(z > 1e-3, z, 1e-3)
        out.append((0.5 * width + f * q[:, 0] / safe, 0.5 * height - f * q[:, 1] / safe, z))
    x, y, z = (np.stack(a) for a in zip(*out))
    return x, y, z
