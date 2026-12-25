"""One day of Space Station laps around the Earth, for earth_laps films.

Lengths are in Earth radii. The picture is drawn in a frame that rides with the
station at first (x ahead, z straight up), then slows to a stop as the camera
pulls away. The Earth turns under the orbit at its real rate, so every lap
crosses the ground further west. All times come from one clock, ``minutes``.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

EARTH_KM = 6371.0
HEIGHT_KM = 420.0                     # NASA: about 400 km up
STATION_R = 1.0 + HEIGHT_KM / EARTH_KM
LAP_MIN = 2.0 * math.pi * math.sqrt((EARTH_KM + HEIGHT_KM) ** 3 / 398600.4) / 60.0
TILT_DEG = 51.64
DAY_MIN = 1436.07                     # one turn of the Earth against the stars
SUNRISE_SEC = 8.6                     # film second of the first sunrise
LAST_SEC = 27.4                       # film second of the sixteenth
SUNRISES = 16
FAST = (11.0, 14.5)                   # the clock speeds up
SLOW = (25.5, 28.5)                   # and slows down again
RATE0, RATE2 = 1.2, 5.0              # minutes a film second at the start and at the end
DIP = math.acos(1.0 / STATION_R)      # how far the horizon sits below level
SUN_U, SUN_OFF = math.radians(207.0), math.radians(-4.0)  # the Sun along, and beside, the orbit
START_LON = 55.0                      # turns the Earth so the opening crosses Europe


def _s(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _area(t, a: float, b: float):
    """Integral of the smooth step from a to b, up to t."""
    x = np.clip((np.asarray(t, dtype=np.float64) - a) / (b - a), 0.0, 1.0)
    return (b - a) * (x ** 3 - 0.5 * x ** 4) + np.maximum(np.asarray(t) - b, 0.0)


def _raw(t, rate1: float):
    return RATE0 * np.asarray(t, dtype=np.float64) + (rate1 - RATE0) * _area(t, *FAST) \
        - (rate1 - RATE2) * _area(t, *SLOW)


def _solve() -> float:
    want = (SUNRISES - 1) * LAP_MIN
    f = [float(_raw(LAST_SEC, r) - _raw(SUNRISE_SEC, r)) for r in (0.0, 1.0)]
    return (want - f[0]) / (f[1] - f[0])


RATE1 = _solve()


def minutes(t):
    """Real minutes since the first sunrise."""
    return _raw(t, RATE1) - _raw(SUNRISE_SEC, RATE1)


_IN_PLANE = math.cos(SUN_OFF)
RISE_U = SUN_U - math.acos(math.cos(0.5 * math.pi + DIP) / _IN_PLANE)


def phase(minute):
    """Angle along the orbit; every sunrise is one full lap after the last."""
    return RISE_U + 2.0 * math.pi * np.asarray(minute, dtype=np.float64) / LAP_MIN


def sunrises(t):
    """Sunrises seen so far."""
    m = np.asarray(minutes(t), dtype=np.float64)
    return np.where(m < 0.0, 0.0, np.floor(m / LAP_MIN + 1e-9) + 1.0)


_I = math.radians(TILT_DEG)
NORMAL = np.array([0.0, -math.sin(_I), math.cos(_I)])


def on_orbit(u):
    """Unit direction of the station (Earth's axis is z, the stars stand still)."""
    u = np.asarray(u, dtype=np.float64)
    return np.stack([np.cos(u), np.sin(u) * math.cos(_I), np.sin(u) * math.sin(_I)], axis=-1)


SUN = _IN_PLANE * on_orbit(SUN_U) + math.sin(SUN_OFF) * NORMAL


def frame_axes(t: float) -> np.ndarray:
    """Rows: ahead, left, up, of the picture's frame."""
    slow = RATE0 * (t - SUNRISE_SEC) - RATE0 * float(_area(t, FAST[0], FAST[0] + 6.0))
    u = float(phase(slow))
    up, ahead = on_orbit(u), on_orbit(u + 0.5 * math.pi)
    return np.stack([ahead, NORMAL, up])


def turned(minute):
    """How far the Earth has turned, in radians."""
    return math.radians(START_LON) + 2.0 * math.pi * np.asarray(minute, dtype=np.float64) / DAY_MIN


def ground(p: np.ndarray, minute) -> np.ndarray:
    """From the still frame to one fixed to the turning Earth."""
    a = turned(minute)
    c, s = np.cos(a), np.sin(a)
    return np.stack([c * p[..., 0] + s * p[..., 1], c * p[..., 1] - s * p[..., 0], p[..., 2]], axis=-1)


def place(lat_deg: float, lon_deg: float, t: float) -> np.ndarray:
    """Where one spot on the turning Earth sits in the picture's frame."""
    la, a = math.radians(lat_deg), math.radians(lon_deg) + float(turned(minutes(t)))
    p = np.array([math.cos(la) * math.cos(a), math.cos(la) * math.sin(a), math.sin(la)])
    return frame_axes(t) @ p


def latlon(minute) -> tuple[Any, Any]:
    p = ground(on_orbit(phase(minute)), minute)
    return np.degrees(np.arcsin(p[..., 2])), np.degrees(np.arctan2(p[..., 1], p[..., 0]))


def camera_lookup(name: str, _t: float = 0.0) -> np.ndarray:
    spots = {"ahead": (math.sin(DIP), 0.0, math.cos(DIP)), "earth": (0.0, 0.0, 0.0)}
    key = name.strip().lower()
    if key not in spots:
        raise ValueError(f"unknown camera target {name!r}: use Ahead or Earth")
    return np.array(spots[key])


def bake_laps(spec: Any, _actor: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    t = np.arange(int(round(float(spec.duration_sec) * float(spec.fps)))) / float(spec.fps)
    m = minutes(t)
    lat, lon = latlon(m)
    track = {"sunrises": sunrises(t), "minutes": m, "lat": lat, "lon": lon}
    return track, {"laps_sunrises": int(track["sunrises"][-1]), "laps_minutes_each": LAP_MIN,
                   "laps_height_km": HEIGHT_KM, "laps_per_day": 1440.0 / LAP_MIN}
