"""Real dated places of Voyager 1 and the planets, from NASA/JPL Horizons.

The table is data/solar_paths_pinned.json, written by tools/pin_solar_paths.py.
Places are Sun-centred, in AU, on the ecliptic of J2000 (+z is north).
"""
from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

AU_KM = 149_597_870.7
LIGHT_DAY_AU = 173.144633
LIGHT_YEAR_AU = 63_241.077
AU_DAY_TO_KMS = AU_KM / 86_400.0


@lru_cache(maxsize=1)
def table() -> dict[str, Any]:
    path = Path(__file__).resolve().parent.parent / "data" / "solar_paths_pinned.json"
    return json.loads(path.read_text())


def known(name: str) -> str | None:
    """The table's own spelling of a name, or None."""
    return next((k for k in table()["bodies"] if k.lower() == name.lower()), None)


def julian(year: Any) -> Any:
    return 2451545.0 + (np.asarray(year, dtype=np.float64) - 2000.0) * 365.25


@lru_cache(maxsize=16)
def _curve(name: str):
    from scipy.interpolate import CubicHermiteSpline

    r = np.array(table()["bodies"][known(name)]["rows"], dtype=np.float64)
    return CubicHermiteSpline(r[:, 0], r[:, 1:4], r[:, 4:7]), r[0, 0], r[-1, 0]


def span_years(name: str) -> tuple[float, float]:
    _c, a, b = _curve(name)
    return 2000.0 + (a - 2451545.0) / 365.25, 2000.0 + (b - 2451545.0) / 365.25


def lap_years(name: str) -> float | None:
    return table()["bodies"][known(name)].get("lap_years")


def place_au(name: str, year: Any) -> np.ndarray:
    """Place at a decimal year; it rests at the ends of the table."""
    curve, a, b = _curve(name)
    return curve(np.clip(julian(year), a, b))


def speed_kms(name: str, year: float) -> float:
    return float(np.linalg.norm(_curve(name)[0](julian(year), 1)) * AU_DAY_TO_KMS)


def direction(lon_deg: float, lat_deg: float) -> np.ndarray:
    lon, lat = math.radians(lon_deg), math.radians(lat_deg)
    return np.array([math.cos(lat) * math.cos(lon), math.cos(lat) * math.sin(lon),
                     math.sin(lat)])


@lru_cache(maxsize=8)
def _dates(keys: tuple):
    from scipy.interpolate import PchipInterpolator

    k = np.array(keys, dtype=np.float64)
    return PchipInterpolator(k[:, 0], k[:, 1]), k[0, 0], k[-1, 0]


def year_at(keys: Any, t: Any) -> Any:
    """Decimal year at film second ``t``; dates stand still outside the keys."""
    curve, a, b = _dates(tuple(map(tuple, keys)))
    return curve(np.clip(t, a, b))
