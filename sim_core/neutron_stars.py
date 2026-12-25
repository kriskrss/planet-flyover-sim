"""Two neutron stars spiral together and collide (neutron_stars actor).

One length unit is 10 km. The two stars, their distance and every lap are drawn
to true scale. The shrinking of the orbit is the standard formula for energy lost
to gravitational waves (Peters 1964), for two equal stars with the total weight
measured in GW170817. Only time is changed: it is slowed about 200 times until
the stars touch, and speeds up afterwards.

Illustrative: the ripples on the grid (their beat is real, two per lap, but they
are drawn far too tall, too short and too slow), the merger itself, the jets and
the cloud. The cloud follows the measured colour change, blue to red in days.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

UNIT_KM = 10.0
TOTAL_MSUN = 2.74          # Abbott et al. 2017, low-spin total
DISTANCE_MLY = 40.0 * 3.2616
SIGNAL_SEC = 100.0
STAR_KM = 11.9             # radius, Abbott et al. 2018
T_M = 4.925491e-6 * TOTAL_MSUN      # G M / c^3 in seconds
RG_KM = 1.476625 * TOTAL_MSUN       # G M / c^2
ETA = 0.25                 # equal stars
START_KM = 65.0
TOUCH_KM = 2.0 * STAR_KM
STAR_R = STAR_KM / UNIT_KM
TOUCH_SEC = 14.0           # film second when they touch
WAVE = 3300.0              # drawn wave speed, units per real second (about c / 9)
WELL, WELL_CORE = 1.25, 1.7  # drawn depth and width of each star's dip


def time_left(sep_km):
    """Seconds until the two points would meet, from their separation."""
    return 5.0 / (256.0 * ETA) * (np.asarray(sep_km) / RG_KM) ** 4 * T_M


def separation_km(left):
    return RG_KM * (256.0 * ETA / 5.0 * np.maximum(left, 0.0) / T_M) ** 0.25


def laps_per_sec(sep_km):
    return (np.asarray(sep_km) / RG_KM) ** -1.5 / (2.0 * math.pi * T_M)


def laps_left(left):
    """Laps still to go at a time before the meeting point."""
    return (separation_km(left) / RG_KM) ** 2.5 / (64.0 * math.pi * ETA)


LEFT_START, LEFT_TOUCH = float(time_left(START_KM)), float(time_left(TOUCH_KM))
LAPS = float(laps_left(LEFT_START) - laps_left(LEFT_TOUCH))
FIRST_RATE = 0.62          # laps per film second as the film opens
_LAST_RATE = FIRST_RATE + 3.0 * (LAPS / TOUCH_SEC - FIRST_RATE)
TOUCH_RATE = float(laps_per_sec(TOUCH_KM))
AFTER = _LAST_RATE / TOUCH_RATE   # real seconds in a film second just after touch


def turned(t):
    """Laps made by film time t. The turning quickens smoothly until they touch."""
    u = np.minimum(np.asarray(t, dtype=np.float64), TOUCH_SEC) / TOUCH_SEC
    return TOUCH_SEC * (FIRST_RATE * u + (_LAST_RATE - FIRST_RATE) * u ** 3 / 3.0)


def left_at(t):
    """Real time before the meeting point at film time t (below LEFT_TOUCH after contact)."""
    t = np.asarray(t, dtype=np.float64)
    laps = float(laps_left(LEFT_START)) - turned(t)
    sep = RG_KM * (64.0 * math.pi * ETA * laps) ** 0.4
    return np.where(t <= TOUCH_SEC, time_left(sep), LEFT_TOUCH - (t - TOUCH_SEC) * AFTER)


def slowed() -> float:
    return TOUCH_SEC / (LEFT_START - LEFT_TOUCH)


def sep_units(t):
    """Drawn separation: real until contact, then the stars sink into one."""
    t = np.asarray(t, dtype=np.float64)
    real = separation_km(left_at(np.minimum(t, TOUCH_SEC))) / UNIT_KM
    return real * np.exp(-np.maximum(t - TOUCH_SEC, 0.0) / 0.34)


def angle(t):
    t = np.asarray(t, dtype=np.float64)
    more = np.maximum(t - TOUCH_SEC, 0.0) * _LAST_RATE
    return 2.0 * math.pi * (turned(t) + more)


def sheet_level(t: float) -> float:
    """The grid fades out once the cloud takes over."""
    x = min(max((t - TOUCH_SEC - 2.2) / 3.0, 0.0), 1.0)
    return 1.0 - x * x * (3.0 - 2.0 * x)


def stars(t: float) -> np.ndarray:
    """Centres of the two stars, resting in their dips."""
    s, a = 0.5 * float(sep_units(t)), float(angle(t))
    d = np.array([math.cos(a), math.sin(a)]) * s
    z = -0.1
    return np.array([[d[0], d[1], z], [-d[0], -d[1], z]])


# -- after the crash ------------------------------------------------------------
def growth(t):
    """Size of the cloud in units: it keeps widening, quickly at first."""
    x = np.maximum(np.asarray(t, dtype=np.float64) - TOUCH_SEC - 0.15, 0.0)
    return 9.0 * x / (1.0 + 0.055 * x) + 2.2 * (1.0 - np.exp(-x / 0.25))


def days_after(t):
    """Days since the crash on the cloud's clock: 0.5 day soon after, about 10 at the end."""
    x = np.maximum(np.asarray(t, dtype=np.float64) - TOUCH_SEC, 0.0)
    return 0.06 * x + 0.026 * x * x


def camera_lookup(name: str, _t: float = 0.0) -> np.ndarray:
    if name.strip().lower() == "centre":
        return np.zeros(3)
    raise ValueError(f"unknown neutron_stars camera target {name!r}")


def bake_stars(spec: Any, actor: Any) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    fps = float(spec.fps)
    t = np.arange(int(round(float(spec.duration_sec) * fps))) / fps
    sep = separation_km(np.maximum(left_at(t), LEFT_TOUCH))
    where = np.array([stars(float(x)) for x in t])
    return ({"left_sec": left_at(t), "separation_km": sep,
             "laps_per_sec": laps_per_sec(sep), "positions": where,
             "names": np.asarray(["Star A", "Star B"])}, {
        "ns_total_suns": TOTAL_MSUN, "ns_distance_million_ly": DISTANCE_MLY,
        "ns_signal_sec": SIGNAL_SEC, "ns_star_width_km": 2.0 * STAR_KM,
        "ns_start_separation_km": START_KM, "ns_laps_shown": LAPS,
        "ns_final_laps_per_sec": TOUCH_RATE, "ns_slowed_times": slowed(),
        "ns_shown_sec": LEFT_START - LEFT_TOUCH,
        "ns_particles": int(actor.particle_count),
    })
