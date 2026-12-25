"""Jupiter's Trojan asteroids on their real orbits, for trojan_swarms films.

Lengths are Earth-Sun distances (au), z is north of the Earth's orbit plane. The
picture's frame turns with Jupiter at first, so the swarms hang still while we
look; then it stops turning, and they are seen marching round the Sun. Each
asteroid follows its listed orbit. That is good for the two decades shown, not
for the slow swing of the swarms over centuries.
"""
from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

DATA = Path(__file__).resolve().parent.parent / "data" / "jupiter_trojans.json"
START_JD = 2461398.5                  # Dec 24, 2026
DAY = 365.25
RATES = (0.22, 0.55, 0.95)            # years a film second: in the cloud, above it, at the end
UP1, UP2 = (6.0, 11.0), (22.5, 27.0)
SECOND = (23.6, 26.0)                 # the trailing swarm lights up
J_A, J_E = 5.202887, 0.04838624       # JPL approximate elements for Jupiter
J_I, J_NODE = math.radians(1.30440), math.radians(100.47391)


def _s(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _area(t, a: float, b: float):
    """Integral of the smooth step from a to b, up to t."""
    x = np.clip((np.asarray(t, dtype=np.float64) - a) / (b - a), 0.0, 1.0)
    return (b - a) * (x ** 3 - 0.5 * x ** 4) + np.maximum(np.asarray(t) - b, 0.0)


def years(t):
    """Years since the opening date at film second t."""
    return RATES[0] * np.asarray(t, dtype=np.float64) + (RATES[1] - RATES[0]) * _area(t, *UP1) \
        + (RATES[2] - RATES[1]) * _area(t, *UP2)


@lru_cache(maxsize=1)
def orbits() -> dict[str, np.ndarray]:
    rows = json.loads(DATA.read_text())["data"]
    v = np.array([[float(x) for x in r[1:9]] for r in rows])
    ep, a, e, i, om, w, ma, h = v.T
    i, om, w = np.radians(i), np.radians(om), np.radians(w)
    c, s = np.cos, np.sin
    p = np.stack([c(om) * c(w) - s(om) * s(w) * c(i), s(om) * c(w) + c(om) * s(w) * c(i),
                  s(w) * s(i)], 1)
    q = np.stack([-c(om) * s(w) - s(om) * c(w) * c(i), -s(om) * s(w) + c(om) * c(w) * c(i),
                  c(w) * s(i)], 1)
    rate = 0.01720209895 * a ** -1.5                        # radians a day
    out = {"a": a, "e": e, "p": p, "q": q, "rate": rate, "h": h,
           "m0": np.radians(ma) + rate * (START_JD - ep)}
    out["lead"] = _ahead(out, 0.0) > 0.0
    return out


def _still(o: dict[str, np.ndarray], yr: float) -> np.ndarray:
    m, e = o["m0"] + o["rate"] * yr * DAY, o["e"]
    k = m + e * np.sin(m)
    for _ in range(5):
        k = k - (k - e * np.sin(k) - m) / (1.0 - e * np.cos(k))
    a = o["a"]
    return (a * (np.cos(k) - e))[:, None] * o["p"] \
        + (a * np.sqrt(1.0 - e * e) * np.sin(k))[:, None] * o["q"]


def jupiter_still(yr) -> np.ndarray:
    c = (START_JD - 2451545.0) / 36525.0 + np.asarray(yr, dtype=np.float64) / 100.0
    lon = np.radians(34.39644 + 3034.74612775 * c)
    peri = np.radians(14.72847983 + 0.21252668 * c)
    m = lon - peri
    k = m + J_E * np.sin(m)
    for _ in range(5):
        k = k - (k - J_E * np.sin(k) - m) / (1.0 - J_E * np.cos(k))
    nu = 2.0 * np.arctan2(math.sqrt(1 + J_E) * np.sin(k / 2), math.sqrt(1 - J_E) * np.cos(k / 2))
    r, u = J_A * (1.0 - J_E * np.cos(k)), nu + peri - J_NODE
    x, y = r * np.cos(u), r * np.sin(u)
    cn, sn = math.cos(J_NODE), math.sin(J_NODE)
    return np.stack([x * cn - y * math.cos(J_I) * sn, x * sn + y * math.cos(J_I) * cn,
                     y * math.sin(J_I)], -1)


def _ahead(o: dict[str, np.ndarray], yr: float) -> np.ndarray:
    """Degrees ahead of Jupiter round the Sun, from -180 to 180."""
    p, j = _still(o, yr), jupiter_still(yr)
    d = np.degrees(np.arctan2(p[:, 1], p[:, 0]) - math.atan2(j[1], j[0]))
    return (d + 180.0) % 360.0 - 180.0


def mean_lon(yr):
    return np.radians(34.39644 + 3034.74612775 * ((START_JD - 2451545.0) / 36525.0
                                                  + np.asarray(yr, dtype=np.float64) / 100.0))


@lru_cache(maxsize=1)
def _turn_table() -> tuple[np.ndarray, np.ndarray]:
    t = np.linspace(0.0, 40.0, 4001)
    lon = mean_lon(years(t))
    step = np.diff(lon) * (1.0 - _s((0.5 * (t[1:] + t[:-1]) - UP2[0]) / 4.0))
    return t, lon[0] + np.concatenate([[0.0], np.cumsum(step)])


def turn(t: float) -> np.ndarray:
    """Rows: towards Jupiter, ahead of it, north. Stops turning near the end."""
    a = float(np.interp(t, *_turn_table()))
    return np.array([[math.cos(a), math.sin(a), 0.0], [-math.sin(a), math.cos(a), 0.0],
                     [0.0, 0.0, 1.0]])


def swarm(t: float) -> np.ndarray:
    return _still(orbits(), float(years(t))) @ turn(t).T


def jupiter(t: float) -> np.ndarray:
    return turn(t) @ jupiter_still(float(years(t)))


SPOTS = {"sun": (0.0, 0.0, 0.0), "swarm": (0.5 * J_A, 0.5 * math.sqrt(3.0) * J_A, 0.0)}


def camera_lookup(name: str, _t: float = 0.0) -> np.ndarray:
    key = name.strip().lower()
    if key not in SPOTS:
        raise ValueError(f"unknown camera target {name!r}: use Sun or Swarm")
    return np.array(SPOTS[key])


def bake_trojans(spec: Any, _actor: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    t = np.arange(int(round(float(spec.duration_sec) * float(spec.fps)))) / float(spec.fps)
    o = orbits()
    lead = o["lead"]
    ahead = _ahead(o, 0.0)
    track = {"years": years(t).astype(np.float64)}
    truth = {"trojans_known": int(lead.size), "trojans_leading": int(lead.sum()),
             "trojans_trailing": int((~lead).sum()),
             "trojans_lead_deg": round(float(np.median(ahead[lead])), 2),
             "trojans_trail_deg": round(float(np.median(ahead[~lead])), 2)}
    return track, truth
