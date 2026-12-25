"""The Sun and its real neighbour stars riding round the galaxy, for star_river films.

One clock drives everything. It starts long before today, reaches today as the
camera arrives at the Earth, then runs 100,000 years ahead. Each star sits at
its catalogue place and moves in a straight line at its catalogue speed, which
is good for this span and not for a whole lap of the galaxy.

Scene units: UNITS_PER_LY to a light year, with the Sun always at the origin.
Axes are the galaxy's, turned half way round the line to its centre: +x points
to the galactic centre, -y the way the Sun travels, +z to galactic south. So the
Big Dipper, which lies towards galactic north, is seen the right way up.
"""
from __future__ import annotations

import csv
import gzip
import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from sim_core.catalogues import sun_galactocentric_state
from sim_core.sun_voyage import PLANETS, START_ANGLE, ecliptic_axes, path_table

DATA = Path(__file__).resolve().parent.parent / "data" / "hyg_v44.csv.gz"
LY_PER_PC = 3.261563777
KMS_TO_LY_PER_YR = 1.0 / 299792.458
UNITS_PER_LY = 12.0
# Equatorial (J2000) to galactic axes, then the half turn described above.
GALACTIC = np.array([[-0.0548755604, -0.8734370902, -0.4838350155],
                     [0.4941094279, -0.4448296300, 0.7469822445],
                     [-0.8676661490, -0.1980763734, 0.4559837762]])
FLIP = np.diag([1.0, -1.0, -1.0])
SCENE = FLIP @ GALACTIC
SUN_KMS = sun_galactocentric_state()[2]                 # round the galaxy, galactic axes
SUN_V = FLIP @ SUN_KMS * KMS_TO_LY_PER_YR * UNITS_PER_LY  # units a year
SUN_SPEED = float(np.linalg.norm(SUN_V))
AHEAD = SUN_V / SUN_SPEED

RIVER_LY = 120.0
FAMOUS = {"Alpha Centauri": "Rigil Kentaurus", "Sirius": "Sirius", "Vega": "Vega",
          "Arcturus": "Arcturus"}
DIPPER = ("Alkaid", "Mizar", "Alioth", "Megrez", "Phecda", "Merak", "Dubhe")
# Handle, then round the bowl and back to where the handle joins it.
DIPPER_LINES = ((0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 3))

# Years a film second before today, as (film second, rate).
PAST_KEYS = [(0.0, 1000.0), (3.8, 1200.0), (7.0, 4000.0), (11.0, 8000.0), (14.0, 14000.0),
             (16.6, 14000.0), (18.2, 4500.0), (19.6, 20.0)]
NOW, CENTURY, LAST = 19.6, 24.3, 33.2    # film seconds: today, 100 years on, the last year shown
LAST_YEARS = 100_000.0
ARRIVE = (17.0, 20.4)                    # the camera settles beside the Earth
PLANET_PHASE = 26.0                      # units; where on their loops the planets start
EYE_OFF = 3.0                            # units from the Sun, so it slips below the horizon
DIPPER_ALT_DEG = 24.0                    # height of the Dipper above the drawn horizon


def _s(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


@lru_cache(maxsize=1)
def _past() -> tuple[np.ndarray, np.ndarray]:
    t, y = path_table(PAST_KEYS, NOW)
    return t, y - np.interp(NOW, t, y)


def years(t):
    """Years from today at film second t; negative before the camera reaches the Earth."""
    t = np.asarray(t, dtype=np.float64)
    past = np.interp(t, *_past())
    first = 100.0 * (t - NOW) / (CENTURY - NOW)
    # A soft start, a long steady run and a soft stop.
    rise, fall = 0.7, 1.0
    x = np.clip(t, CENTURY, LAST) - CENTURY
    run = np.where(x < rise, 0.5 * x * x / rise, x - 0.5 * rise) \
        - 0.5 * np.maximum(x - (LAST - CENTURY - fall), 0.0) ** 2 / fall
    later = 100.0 + (LAST_YEARS - 100.0) * run / (LAST - CENTURY - 0.5 * (rise + fall))
    return np.where(t < NOW, past, np.where(t < CENTURY, first, later))


@lru_cache(maxsize=1)
def stars() -> dict[str, Any]:
    """Places (units), speeds (units a year, past the Sun), brightness and colour."""
    with gzip.open(DATA, "rt", encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r["proper"] != "Sol"]
    num = lambda k: np.array([float(r[k] or "nan") for r in rows])  # noqa: E731
    pos = np.stack([num(k) for k in "xyz"], 1) @ SCENE.T * LY_PER_PC * UNITS_PER_LY
    vel = np.stack([num(k) for k in ("vx", "vy", "vz")], 1) @ SCENE.T * LY_PER_PC * UNITS_PER_LY
    mag, absmag = num("mag"), num("absmag")
    ci = np.nan_to_num(num("ci"), nan=0.6)
    ly = num("dist") * LY_PER_PC
    names = np.array([r["proper"] for r in rows])
    # A catalogue speed is whole only with a measured motion along our line of sight.
    river = (ly < RIVER_LY) & (np.nan_to_num(num("rv")) != 0.0)
    # No companions: a pair would only draw the same line twice.
    river &= np.array([(r["comp"] or "1") == "1" for r in rows])
    keep = np.isfinite(pos).all(1) & np.isfinite(vel).all(1) & np.isfinite(absmag) \
        & ((mag < 8.0) | river)
    out = {"pos": pos[keep], "vel": vel[keep], "absmag": absmag[keep], "ci": ci[keep],
           "ly": ly[keep], "river": river[keep], "name": names[keep], "mag": mag[keep]}
    find = {n: i for i, n in enumerate(out["name"]) if n}
    out["famous"] = {k: find[v] for k, v in FAMOUS.items()}
    out["dipper"] = np.array([find[n] for n in DIPPER])
    return out


def places(yr: float, pick=slice(None)) -> np.ndarray:
    s = stars()
    return s["pos"][pick] + s["vel"][pick] * float(yr)


def round_galaxy(pick=slice(None)) -> np.ndarray:
    """Velocity round the galaxy, units a year."""
    return stars()["vel"][pick] + SUN_V


def planet_offset(name: str, path) -> np.ndarray:
    """A planet's place beside the Sun after the Sun has gone ``path`` units."""
    radius, loop, _ = PLANETS[name]
    e = ecliptic_axes() @ FLIP
    path = np.asarray(path, dtype=np.float64) + PLANET_PHASE
    a = START_ANGLE[name] + 2.0 * math.pi * path / loop
    return radius * (np.cos(a)[..., None] * e[0] + np.sin(a)[..., None] * e[1])


@lru_cache(maxsize=1)
def sky_axes() -> dict[str, np.ndarray]:
    """Direction of today's Dipper, picture-up there, and straight up on the ground."""
    p = places(0.0, stars()["dipper"])
    d = (p / np.linalg.norm(p, axis=1, keepdims=True)).mean(0)
    d /= np.linalg.norm(d)
    up = np.array([0.0, 0.0, 1.0]) - d[2] * d
    up /= np.linalg.norm(up)
    a = math.radians(DIPPER_ALT_DEG)
    return {"dipper": d, "up": up, "zenith": math.sin(a) * d + math.cos(a) * up}


def observer_latitude_deg() -> float:
    """Where on Earth the drawn horizon is real: its overhead point's declination."""
    return math.degrees(math.asin(float((SCENE.T @ sky_axes()["zenith"])[2])))


def camera_lookup(name: str, _t: float = 0.0) -> np.ndarray:
    key = name.strip().lower()
    if key == "sun":
        return np.zeros(3)
    if key == "big dipper":
        return sky_axes()["dipper"] * 90.0 * UNITS_PER_LY
    raise ValueError(f"unknown camera target {name!r}: use Sun or Big Dipper")


def view(rig: Any, t: float) -> tuple[np.ndarray, np.ndarray]:
    """Camera place and axes (right, up, back). It comes to rest beside the Earth."""
    pos, _aim, right, up, back = rig.evaluate_full(t, camera_lookup)
    w = float(_s((t - ARRIVE[0]) / (ARRIVE[1] - ARRIVE[0])))
    return (1.0 - w) * np.asarray(pos) + w * EYE_OFF * sky_axes()["up"], np.stack([right, up, back])


def shift_deg(name: str, yr: float) -> float:
    i = int(np.flatnonzero(stars()["name"] == name)[0])
    a, b = places(0.0, [i])[0], places(yr, [i])[0]
    return math.degrees(math.acos(min(1.0, float(a @ b / np.linalg.norm(a) / np.linalg.norm(b)))))


def bake_river(spec: Any, _actor: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    t = np.arange(int(round(float(spec.duration_sec) * float(spec.fps)))) / float(spec.fps)
    s, yr = stars(), years(t)
    kms = 1.0 / UNITS_PER_LY / KMS_TO_LY_PER_YR
    lon = math.degrees(math.atan2(SUN_KMS[1], SUN_KMS[0]))
    v = round_galaxy(np.flatnonzero(s["river"]))
    same = (v @ AHEAD) / np.linalg.norm(v, axis=1) > math.cos(math.radians(30.0))
    arc = s["famous"]["Arcturus"]
    track = {"clock": yr, "years": np.maximum(yr, 0.0)}
    truth = {"river_sun_kms": round(SUN_SPEED * kms, 1), "river_heading_l_deg": round(lon, 1),
             "river_stars": int(s["river"].sum()), "river_same_way": round(float(same.mean()), 4),
             "river_arcturus_past_us_kms": round(float(np.linalg.norm(s["vel"][arc])) * kms, 1),
             "river_arcturus_round_galaxy_kms": round(
                 float(np.linalg.norm(round_galaxy([arc]))) * kms, 1),
             "river_median_past_us_kms": round(float(np.median(
                 np.linalg.norm(s["vel"][s["river"]], axis=1))) * kms, 1),
             "river_dipper_shift_100yr_deg": round(max(shift_deg(n, 100.0) for n in DIPPER), 5),
             "river_dipper_shift_end_deg": round(max(shift_deg(n, LAST_YEARS) for n in DIPPER), 3),
             "river_last_years": LAST_YEARS, "river_latitude_deg": round(observer_latitude_deg(), 1)}
    return track, truth
