"""Measured orbits of the stars around Sagittarius A*, for the star_orbits actor.

One scene unit is one AU, and everything but the drawn size of the stars is to
scale. The scene is the sky as seen from Earth: +x is west, +y is north and +z
points at us, so a camera straight above (+z) sees what the telescopes see.

Shapes and tilts: Gillessen et al. 2017, ApJ 837, 30, Table 3 (every star
there with a closed orbit). S2, S29, S38 and S55 use the sharper fit of
GRAVITY Collaboration 2022, A&A 657, L12, Table B.1, which also gives the mass
and the distance. Lap times follow from Kepler's third law with that mass, so
all stars circle one point under one pull.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

MASS_MSUN = 4.297e6
DISTANCE_PC = 8277.0
AU_KM = 1.495978707e8
YEAR_SEC = 365.25 * 86400.0
GM_SUN = 1.32712440018e11  # km^3/s^2
C_KMS = 299792.458
MERCURY_ORBIT_AU = 0.387
# mu in AU^3 / yr^2
MU = GM_SUN * MASS_MSUN / AU_KM ** 3 * YEAR_SEC ** 2
RG_AU = GM_SUN * MASS_MSUN / C_KMS ** 2 / AU_KM
KMS_PER_AU_YR = AU_KM / YEAR_SEC

# name: a (arcsec), e, i, node, argument of periapsis (deg), periapsis (yr),
# published period (yr, None where the source lists none), colour type
# (e: young and blue, l: old and orange, ?: not known), K magnitude.
ORBITS: dict[str, tuple] = {
    "S1": (0.595, 0.556, 119.14, 342.04, 122.3, 2001.80, 166.0, "e", 14.7),
    "S2": (0.12495, 0.88441, 134.70, 228.19, 66.25, 2018.3789, 16.0455, "e", 13.95),
    "S4": (0.3570, 0.3905, 80.33, 258.84, 290.8, 1957.4, 77.0, "e", 14.4),
    "S6": (0.6574, 0.8400, 87.24, 85.07, 116.23, 2108.61, 192.0, "e", 15.4),
    "S8": (0.4047, 0.8031, 74.37, 315.43, 346.70, 1983.64, 92.9, "e", 14.5),
    "S9": (0.2724, 0.644, 82.41, 156.60, 150.6, 1976.71, 51.3, "e", 15.1),
    "S12": (0.2987, 0.8883, 33.56, 230.1, 317.9, 1995.59, 58.9, "e", 15.5),
    "S13": (0.2641, 0.4250, 24.70, 74.5, 245.2, 2004.86, 49.0, "e", 15.8),
    "S14": (0.2863, 0.9761, 100.59, 226.38, 334.59, 2000.12, 55.3, "e", 15.7),
    "S17": (0.3559, 0.397, 96.83, 191.62, 326.0, 1991.19, 76.6, "l", 15.3),
    "S18": (0.2379, 0.471, 110.67, 49.11, 349.46, 1993.86, 41.9, "e", 16.7),
    "S19": (0.520, 0.750, 71.96, 344.60, 155.2, 2005.39, 135.0, "e", 16.0),
    "S21": (0.2190, 0.764, 58.8, 259.64, 166.4, 2027.40, 37.0, "l", 16.9),
    "S22": (1.31, 0.449, 105.76, 291.7, 95.0, 1996.9, 540.0, "e", 16.6),
    "S23": (0.253, 0.56, 48.0, 249.0, 39.0, 2024.7, 45.8, "e", 17.8),
    "S24": (0.944, 0.8970, 103.67, 7.93, 290.0, 2024.50, 331.0, "l", 15.6),
    "S29": (0.3975, 0.9693, 144.37, 7.00, 205.79, 2021.4104, None, "e", 16.7),
    "S31": (0.449, 0.5497, 109.03, 137.16, 308.0, 2018.07, 108.0, "e", 15.7),
    "S33": (0.657, 0.608, 60.5, 100.1, 303.7, 1928.0, 192.0, "e", 16.0),
    "S38": (0.14254, 0.8145, 166.65, 109.45, 27.17, 2022.7044, None, "l", 17.0),
    "S39": (0.370, 0.9236, 89.36, 159.03, 23.3, 2000.06, 81.1, "?", 16.8),
    "S42": (0.95, 0.567, 67.16, 196.14, 35.8, 2008.24, 335.0, "e", 17.5),
    "S54": (1.20, 0.893, 62.2, 288.35, 140.8, 2004.46, 477.0, "e", 17.5),
    "S55": (0.10440, 0.7267, 158.52, 314.94, 322.78, 2021.6940, None, "?", 17.5),
    "S60": (0.3877, 0.7179, 126.87, 170.54, 29.37, 2023.89, 87.1, "e", 16.3),
    "S66": (1.502, 0.128, 128.5, 92.3, 134.0, 1771.0, 664.0, "e", 14.8),
    "S67": (1.126, 0.293, 136.0, 96.5, 213.5, 1705.0, 431.0, "e", 12.1),
    "S71": (0.973, 0.899, 74.0, 35.16, 337.8, 1695.0, 346.0, "e", 16.1),
    "S83": (1.49, 0.365, 127.2, 87.7, 203.6, 2046.8, 656.0, "e", 13.6),
    "S85": (4.6, 0.78, 84.78, 107.36, 156.3, 1930.2, 3580.0, "l", 15.6),
    "S87": (2.74, 0.224, 119.54, 106.32, 336.1, 611.0, 1640.0, "e", 13.6),
    "S89": (1.081, 0.639, 87.61, 238.99, 126.4, 1783.0, 406.0, "l", 15.3),
    "S91": (1.917, 0.303, 114.49, 105.35, 356.4, 1108.0, 958.0, "e", 12.2),
    "S96": (1.499, 0.174, 126.36, 115.66, 233.6, 1646.0, 662.0, "e", 10.0),
    "S97": (2.32, 0.35, 113.0, 113.2, 28.0, 2132.0, 1270.0, "e", 10.3),
    "S145": (1.12, 0.50, 83.7, 263.92, 185.0, 1808.0, 426.0, "l", 17.5),
    "S175": (0.414, 0.9867, 88.53, 326.83, 68.52, 2009.51, 96.2, "e", 17.5),
    "R34": (1.81, 0.641, 136.0, 330.0, 57.0, 1522.0, 877.0, "e", 14.0),
    "R44": (3.9, 0.27, 131.0, 80.5, 217.0, 1963.0, 2730.0, "e", 14.0),
}
NAMES = tuple(ORBITS)
HERO = NAMES.index("S2")
PASS_SHARE = 0.6


def _elements() -> dict[str, np.ndarray]:
    rows = np.array([o[:6] for o in ORBITS.values()], dtype=np.float64)
    a = rows[:, 0] * DISTANCE_PC  # arcsec times parsec is AU
    e, inc = rows[:, 1], np.radians(rows[:, 2])
    node, peri = np.radians(rows[:, 3]), np.radians(rows[:, 4])

    def sky(u):
        """Unit vector at angle u from the node, in scene axes."""
        east = np.sin(node) * np.cos(u) + np.cos(node) * np.sin(u) * np.cos(inc)
        north = np.cos(node) * np.cos(u) - np.sin(node) * np.sin(u) * np.cos(inc)
        away = np.sin(u) * np.sin(inc)
        return np.stack([-east, north, -away], axis=1)

    return {"a": a, "e": e, "p": sky(peri), "q": sky(peri + 0.5 * math.pi),
            "t_peri": rows[:, 5], "period": 2.0 * math.pi * np.sqrt(a ** 3 / MU)}


EL = _elements()


def eccentric_anomaly(mean, e) -> np.ndarray:
    """Kepler's equation, solved to rounding error for any e below 1."""
    mean, e = np.broadcast_arrays(np.asarray(mean, dtype=np.float64), e)
    m = (mean + math.pi) % (2.0 * math.pi) - math.pi
    lo, hi = np.full(m.shape, -math.pi), np.full(m.shape, math.pi)
    x = m + 0.85 * np.sign(m) * e
    for _ in range(60):
        f = x - e * np.sin(x) - m
        lo, hi = np.where(f < 0, x, lo), np.where(f >= 0, x, hi)
        step = x - f / (1.0 - e * np.cos(x))
        x_new = np.where((step > lo) & (step < hi), step, 0.5 * (lo + hi))
        if np.all(np.abs(x_new - x) < 1e-14):
            return x_new
        x = x_new
    return x


def anomaly_at(year) -> np.ndarray:
    """Eccentric anomaly of every star; the last axis is the star."""
    year = np.asarray(year, dtype=np.float64)[..., None]
    return eccentric_anomaly(2.0 * math.pi * (year - EL["t_peri"]) / EL["period"], EL["e"])


def place(ecc, i=slice(None)) -> np.ndarray:
    """Position in AU for eccentric anomaly ``ecc`` on orbit(s) ``i``."""
    a, e = EL["a"][i], EL["e"][i]
    x = a * (np.cos(ecc) - e)
    y = a * np.sqrt(1.0 - e * e) * np.sin(ecc)
    return x[..., None] * EL["p"][i] + y[..., None] * EL["q"][i]


def positions(year) -> np.ndarray:
    return place(anomaly_at(year))


def speed_kms(radius_au, i) -> np.ndarray:
    return np.sqrt(MU * (2.0 / np.asarray(radius_au) - 1.0 / EL["a"][i])) * KMS_PER_AU_YR


def film_clock(actor: Any, duration: float) -> tuple[np.ndarray, np.ndarray]:
    """(film seconds, calendar year). S2's closest pass lands on closest_sec."""
    from sim_core.sun_voyage import path_table

    t, yr = path_table(actor.rate_keys, duration)
    return t, yr - np.interp(float(actor.closest_sec), t, yr) + EL["t_peri"][HERO]


def curve(keys, t: float) -> float:
    """A smooth curve through (film seconds, value) keys."""
    from blender_kit.camera_rigs import _eval_pchip, _pchip_slopes

    kt, ky = (np.array(v, dtype=np.float64) for v in zip(*keys))
    if len(kt) == 1:
        return float(ky[0])
    return float(_eval_pchip(kt, ky, _pchip_slopes(kt, ky), float(t)))


def camera_lookup(year: float):
    """Where a camera target is in a given year."""
    def where(name: str, _t: float = 0.0) -> np.ndarray:
        low = name.strip().lower()
        if low == "centre":
            return np.zeros(3)
        if low == "s2 pass":
            # Between S2 and the centre, so the ride holds both in view.
            return PASS_SHARE * place(anomaly_at(year)[HERO], HERO)
        for i, n in enumerate(NAMES):
            if n.lower() == low:
                return place(anomaly_at(year)[i], i)
        raise ValueError(f"unknown star_orbits camera target {name!r}")
    return where


def bake_orbits(spec: Any, actor: Any) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    n = int(round(float(spec.duration_sec) * float(spec.fps)))
    t = np.arange(n) / float(spec.fps)
    year = np.interp(t, *film_clock(actor, float(spec.duration_sec)))
    pos = positions(year)
    r = np.linalg.norm(pos[:, HERO], axis=1)
    a, e = float(EL["a"][HERO]), float(EL["e"][HERO])
    closest = a * (1.0 - e)
    top = float(speed_kms(closest, HERO))
    shadow = 2.0 * math.sqrt(27.0) * RG_AU
    return ({"year": year, "speed_kms": speed_kms(r, HERO), "s2_radius_au": r,
             "positions": np.concatenate([pos, np.zeros((n, 1, 3))], axis=1),
             "names": np.asarray([*NAMES, "Centre"])}, {
        "orbits_star_count": len(NAMES),
        "orbits_mass_msun": MASS_MSUN,
        "orbits_mass_million_suns": MASS_MSUN / 1e6,
        "orbits_s2_lap_years": float(EL["period"][HERO]),
        "orbits_s2_closest_au": closest,
        "orbits_s2_top_speed_kms": top,
        "orbits_s2_top_speed_pct_light": 100.0 * top / C_KMS,
        "orbits_shadow_width_au": shadow,
        "orbits_shadow_to_mercury_orbit": shadow / (2.0 * MERCURY_ORBIT_AU),
        "orbits_s2_orbit_to_shadow": 2.0 * a / shadow,
    })


def screen_track(spec: Any, actor: Any, width: int, height: int) -> dict[str, np.ndarray]:
    """Pixel x, y, depth of every star and the centre, plus focal length."""
    from blender_kit.camera_rigs import ContinuousOrbitRig

    rig = ContinuousOrbitRig.from_spec_camera(spec.camera, width=width, height=height)
    fps = float(spec.fps)
    clock = film_clock(actor, float(spec.duration_sec))
    rows = []
    for i in range(int(round(float(spec.duration_sec) * fps))):
        year = float(np.interp(i / fps, *clock))
        pos, _aim, right, up, back = rig.evaluate_full(i / fps, camera_lookup(year))
        pts = np.concatenate([positions(year), np.zeros((1, 3))])
        q = (pts - np.asarray(pos)) @ np.stack([right, up, back]).T
        z = -q[:, 2]
        f = 0.5 * width / math.tan(math.radians(rig.evaluate_fov_x_deg(i / fps)) * 0.5)
        safe = np.where(z > 1e-3, z, 1e-3)
        rows.append((0.5 * width + f * q[:, 0] / safe, 0.5 * height - f * q[:, 1] / safe,
                     z, np.full(len(z), f)))
    x, y, z, f = (np.stack(a) for a in zip(*rows))
    return {"x": x, "y": y, "z": z, "f": f[:, 0]}
