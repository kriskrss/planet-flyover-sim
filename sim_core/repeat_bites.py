"""A black hole that takes gas from the same star again and again (repeat_bites actor).

Units are G = M = c = 1 for the black hole, as in ``torn_star``. The star follows
one long oval orbit, solved exactly, with the turn of closest approach that
Einstein's theory adds each lap. At every close pass gas leaves the two ends of
the stretched star. Each gas particle keeps the velocity the star had at that
moment, plus a small push outward, and then follows its own exact orbit.

Not solved: gas pressure, the star's own pull on gas that has left, and how the
returning gas settles. The star is drawn far too large and its orbit is much
rounder and tighter than the real one would be. One lap is shown as the measured
114 days (Payne et al. 2021), so the countdown is the real clock.
"""
from __future__ import annotations

import math
from functools import lru_cache
from typing import Any

import numpy as np

from sim_core import torn_star as ts
from sim_core.star_orbits import curve

PERIOD_DAYS = 114.2          # mean gap between flares, Payne et al. 2021
DISTANCE_MLY = 188.0 * 3.2616  # luminosity distance 188 Mpc, same paper
ECC, R_PERI = 0.97, 14.0     # drawn orbit
P_ORBIT = R_PERI * (1.0 + ECC)
A_ORBIT = R_PERI / (1.0 - ECC)
LAP = 2.0 * math.pi * A_ORBIT ** 1.5
TURN = 3.0 / P_ORBIT
STAR_R = 3.3                 # drawn radius
TILT = math.radians(27.0)    # of the star's orbit against the disc
SETTLE_SEC = 2.6             # film seconds from return to disc
DISC_RG = (6.0, 15.0)
STRANDS = 64
_PLANE = np.array([[1.0, 0.0, 0.0],
                   [0.0, math.cos(TILT), -math.sin(TILT)],
                   [0.0, math.sin(TILT), math.cos(TILT)]])


def star(tau) -> tuple[np.ndarray, np.ndarray]:
    """(position, velocity) of the star; closest passes are at tau = 0, LAP, 2 LAP..."""
    tau = np.atleast_1d(np.asarray(tau, dtype=np.float64))
    laps = np.round(tau / LAP)
    mean = (tau - laps * LAP) / A_ORBIT ** 1.5
    ecc = ts.kepler(mean, np.full(len(tau), ECC))
    root = math.sqrt(1.0 - ECC * ECC)
    f = np.arctan2(root * np.sin(ecc), np.cos(ecc) - ECC)
    r = P_ORBIT / (1.0 + ECC * np.cos(f))
    ang = TURN * (f + 2.0 * math.pi * laps + ECC * np.sin(f))
    a = f + ang
    h = 1.0 / math.sqrt(P_ORBIT)
    vx, vy = -h * np.sin(f), h * (ECC + np.cos(f))
    c, s = np.cos(ang), np.sin(ang)
    flat = np.stack([r * np.cos(a), r * np.sin(a), np.zeros_like(r)], axis=1)
    vel = np.stack([vx * c - vy * s, vx * s + vy * c, np.zeros_like(r)], axis=1)
    return flat @ _PLANE.T, vel @ _PLANE.T


def centre(tau: float) -> np.ndarray:
    return star(tau)[0][0]


def since_bite(tau: float) -> float:
    return float(tau - np.round(tau / LAP) * LAP)


def stretch(tau: float) -> float:
    """How far the star is drawn out: most at the closest pass, then it rings and rests."""
    x = since_bite(tau)
    r = float(np.linalg.norm(centre(tau)))
    pull = 0.62 * min(1.0, (R_PERI / r) ** 3)
    ring = 0.14 * math.exp(-x / 60.0) * math.sin(x / 11.0) if x > 0.0 else 0.0
    return max(pull + ring, 0.0)


def days_to_bite(tau) -> np.ndarray:
    left = np.mod(-np.asarray(tau, dtype=np.float64), LAP)
    return left / LAP * PERIOD_DAYS


# -- the gas ------------------------------------------------------------------
def launch(x: np.ndarray, vel: np.ndarray, t0: np.ndarray) -> dict[str, np.ndarray]:
    """Orbit of gas set free at place x with velocity vel at time t0, one per particle."""
    r = np.linalg.norm(x, axis=1)
    h = np.cross(x, vel)
    h2 = (h * h).sum(1)
    evec = np.cross(vel, h) - x / r[:, None]
    e = np.linalg.norm(evec, axis=1)
    e = np.where(np.abs(e - 1.0) < 1e-6, 1.0 - 1e-6, e)
    p_axis = evec / np.linalg.norm(evec, axis=1, keepdims=True)
    q_axis = np.cross(h / np.sqrt(h2)[:, None], p_axis)
    f0 = np.arctan2((x * q_axis).sum(1), (x * p_axis).sum(1))
    a = h2 / np.abs(1.0 - e * e)
    n = a ** -1.5
    t_peri = t0 - ts._anomaly_from_true(f0, e) / n
    bound = e < 1.0
    hit_f = math.pi - 3.0 * math.pi / h2
    hit = np.where(bound, t_peri + (2.0 * math.pi + ts._anomaly_from_true(
        hit_f, np.where(bound, e, 0.5))) / n, np.inf)
    return {"e": e, "a": a, "n": n, "t_peri": t_peri, "p": p_axis, "q": q_axis,
            "turn": 3.0 / h2, "g0": f0 + e * np.sin(f0), "bound": bound, "hit": hit}


@lru_cache(maxsize=2)
def gas(count: int, bites: int) -> dict[str, np.ndarray]:
    """Every particle: when it leaves, from which end, and its orbit after that."""
    rng = np.random.default_rng(77)
    n = count // bites * bites
    bite = np.arange(n) % bites
    # Most gas leaves just after the closest pass, when the star is most stretched.
    # A thinner supply trails on, so the stream stays joined to the star.
    late = np.where(rng.random(n) < 0.72, rng.normal(4.0, 11.0, n),
                    rng.exponential(26.0, n))
    late = np.clip(late, -24.0, 110.0)
    left = bite * LAP + late
    side = np.where(rng.random(n) < 0.58, 1.0, -1.0)  # 1 = the end facing the hole
    pos, vel = star(left)
    toward = -pos / np.linalg.norm(pos, axis=1, keepdims=True)
    across = np.cross(toward, _PLANE[:, 2])
    up = np.broadcast_to(_PLANE[:, 2], pos.shape)
    # Threads: gas gathers in strands that keep their place across the stream.
    strands = STRANDS
    strand = rng.integers(0, strands, n)
    ang = strand * 2.39996
    rho = STAR_R * 0.50 * np.sqrt((strand + 0.5) / strands)
    # Each strand wanders as it leaves, so they cross instead of running side by side.
    wander = 0.10 * STAR_R * np.sin(late / (5.0 + 9.0 * rng.random(strands)[strand])
                                    + 6.3 * rng.random(strands)[strand])
    rho = rho + wander
    loose = np.where(rng.random(n) < 0.16, 0.26, 0.022) * STAR_R
    s = rho * np.cos(ang) + loose * rng.standard_normal(n)
    z = rho * np.sin(ang) + loose * rng.standard_normal(n)
    out = STAR_R * (1.0 + 0.30 * np.exp(-(late / 26.0) ** 2)) \
        * np.sqrt(np.clip(1.0 - (s * s + z * z) / STAR_R ** 2, 0.05, 1.0))
    x = pos + (side * out)[:, None] * toward + s[:, None] * across + z[:, None] * up
    push = side * (0.030 + 0.040 * rng.random(strands)[strand] + 0.003 * rng.standard_normal(n))
    v = vel + push[:, None] * toward + 0.0016 * rng.standard_normal((n, 3))
    g = launch(x, v, left)
    g.update(left=left, late=late, bite=bite, side=side, strand=strand)
    return g


# -- clock and camera -----------------------------------------------------------
_SOFT = 200.0
_HALF = math.asinh(0.5 * LAP / _SOFT)


def film_clock(actor: Any, duration: float) -> tuple[np.ndarray, np.ndarray]:
    """(film seconds, scene time). Keys are (second, bite number, time from that bite).

    Slow near a bite, fast through the long empty part of the orbit.
    """
    soft = [(t, 2.0 * _HALF * k + math.asinh(v / _SOFT)) for t, k, v in actor.clock_keys]
    t = np.linspace(0.0, duration, int(duration * 120) + 1)
    s = np.array([curve(soft, float(x)) for x in t])
    lap = np.round(s / (2.0 * _HALF))
    return t, lap * LAP + _SOFT * np.sinh(s - 2.0 * _HALF * lap)


def bite_times(actor: Any, duration: float) -> np.ndarray:
    """Film seconds of each closest pass."""
    t, tau = film_clock(actor, duration)
    last = int(math.floor(tau[-1] / LAP + 1e-9))
    return np.interp(np.arange(0, last + 1) * LAP, tau, t)


def camera_lookup(tau: float):
    def where(name: str, _t: float = 0.0) -> np.ndarray:
        low = name.strip().lower()
        if low == "hole":
            return np.zeros(3)
        if low == "star":
            return centre(tau)
        if low == "between":
            return 0.5 * centre(tau)
        raise ValueError(f"unknown repeat_bites camera target {name!r}")
    return where


# -- bake and checks --------------------------------------------------------------
def bake_bites(spec: Any, actor: Any) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    n = int(round(float(spec.duration_sec) * float(spec.fps)))
    t = np.arange(n) / float(spec.fps)
    tau = np.interp(t, *film_clock(actor, float(spec.duration_sec)))
    where = star(tau)[0]
    g = gas(int(actor.particle_count), int(actor.bites))
    return ({"tau": tau, "days": np.round(days_to_bite(tau)),
             "positions": np.stack([where, np.zeros_like(where)], axis=1),
             "names": np.asarray(["Star", "Hole"])}, {
        "bites_gap_days": PERIOD_DAYS,
        "bites_distance_million_ly": DISTANCE_MLY,
        "bites_shown": int(len(bite_times(actor, float(spec.duration_sec)))),
        "bites_escaping_percent": 100.0 * float((~g["bound"]).mean()),
        "bites_particles": int(len(g["e"])),
    })


def screen_track(spec: Any, actor: Any, width: int, height: int) -> dict[str, np.ndarray]:
    """Pixel x, y, depth of the star and the hole on every frame, plus focal length."""
    from blender_kit.camera_rigs import ContinuousOrbitRig

    rig = ContinuousOrbitRig.from_spec_camera(spec.camera, width=width, height=height)
    fps, clock, rows = float(spec.fps), film_clock(actor, float(spec.duration_sec)), []
    for i in range(int(round(float(spec.duration_sec) * fps))):
        tau = float(np.interp(i / fps, *clock))
        pos, _aim, right, up, back = rig.evaluate_full(i / fps, camera_lookup(tau))
        q = (np.stack([centre(tau), np.zeros(3)]) - np.asarray(pos)) \
            @ np.stack([right, up, back]).T
        z = -q[:, 2]
        f = 0.5 * width / math.tan(math.radians(rig.evaluate_fov_x_deg(i / fps)) * 0.5)
        safe = np.where(np.abs(z) < 1e-3, 1e-3, z)
        rows.append((0.5 * width + f * q[:, 0] / safe, 0.5 * height - f * q[:, 1] / safe, z,
                     np.full(2, f), np.full(2, tau)))
    a = np.asarray(rows)
    return {"x": a[:, 0], "y": a[:, 1], "z": a[:, 2], "f": a[:, 3, 0], "tau": a[:, 4, 0]}
