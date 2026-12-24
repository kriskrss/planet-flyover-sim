"""A Sun-like star torn apart by a million-Sun black hole, for the torn_star actor.

Units are G = M = c = 1 for the black hole: one length is GM/c^2 and one time is
GM/c^3. The star's orbit lies in the x-y plane, which is also the disc plane,
with closest approach on +x.

The method is the standard frozen-in one (Rees 1988). The star moves as one
body until it crosses the tidal distance. From there every gas particle keeps
the star centre's velocity and follows its own orbit, set by where it was in
the star. Each orbit is solved exactly, with the leading turn of closest
approach that Einstein's theory adds, 6 pi / p radians a lap. Gas pressure and
the star's own gravity are not solved. Because that gravity holds the real
stream narrow (Coughlin et al. 2016), the drawn stream is pulled in toward its
centre line; this is a stand-in, not a calculation.

To be seen, the star is drawn larger than life. That widens the spread of
orbits, so times are reported on a clock scaled to the real first-return time.
"""
from __future__ import annotations

import math
from functools import lru_cache
from typing import Any

import numpy as np

from sim_core.star_orbits import curve

G_SI, C_SI, M_SUN_KG, R_SUN_M = 6.674e-11, 2.99792458e8, 1.98892e30, 6.957e8
MASS_MSUN = 1.0e6
RG_M = G_SI * MASS_MSUN * M_SUN_KG / C_SI ** 2
TIDAL_M = R_SUN_M * MASS_MSUN ** (1.0 / 3.0)  # where a Sun-like star is torn apart
R_TIDAL = TIDAL_M / RG_M                      # about 47
R_PERI = 12.0                                 # a deep pass, well outside the horizon
P_CENTRE = 2.0 * R_PERI                       # semi-latus rectum of the parabola
STAR_R = 3.5                                  # drawn radius, about 7 times life size
SHOCK_SETTLE_SEC = 3.2                        # film seconds from collision to disc
DISC_RG = (7.0, 34.0)
STREAM_SHARE = 0.55  # the "Stream" camera target, as a share of the way out


def real_return_days() -> float:
    """Orbit time of the most tightly bound gas of a real Sun (Rees 1988)."""
    gm = G_SI * MASS_MSUN * M_SUN_KG
    spread = gm * R_SUN_M / TIDAL_M ** 2
    return math.pi / math.sqrt(2.0) * gm / spread ** 1.5 / 86400.0


# -- the star's centre: a parabola that turns -------------------------------
_F_TIDAL = -math.acos(P_CENTRE / R_TIDAL - 1.0)


def _barker_time(d):
    return 0.5 * P_CENTRE ** 1.5 * (d + d ** 3 / 3.0)


T_BREAK = float(_barker_time(math.tan(0.5 * _F_TIDAL)))  # crosses the tidal distance
_G0_CENTRE = _F_TIDAL + math.sin(_F_TIDAL)


def centre(tau):
    """(position, velocity direction angle) of the star's centre at time tau."""
    tau = np.asarray(tau, dtype=np.float64)
    w = 2.0 * tau / P_CENTRE ** 1.5
    y = np.cbrt(1.5 * w + np.sqrt(2.25 * w * w + 1.0))
    f = 2.0 * np.arctan(y - 1.0 / y)
    r = P_CENTRE / (1.0 + np.cos(f))
    a = f + 3.0 / P_CENTRE * (f + np.sin(f) - _G0_CENTRE)
    return np.stack([r * np.cos(a), r * np.sin(a), np.zeros_like(r)], axis=-1)


def _state_at_break():
    f = _F_TIDAL
    pos = np.array([math.cos(f), math.sin(f), 0.0]) * P_CENTRE / (1.0 + math.cos(f))
    vel = np.array([-math.sin(f), 1.0 + math.cos(f), 0.0]) / math.sqrt(P_CENTRE)
    return pos, vel


# -- the gas ------------------------------------------------------------------
def _halton(n: int, base: int) -> np.ndarray:
    i = np.arange(1, n + 1, dtype=np.int64)
    out, f = np.zeros(n), 1.0 / base
    while i.any():
        out += f * (i % base)
        i //= base
        f /= base
    return out


def star_offsets(count: int) -> np.ndarray:
    """Even, mirrored points filling the star, denser toward the middle."""
    half = count // 2
    u, v, w = _halton(half, 2), _halton(half, 3), _halton(half, 5)
    r = STAR_R * u ** 0.42
    ct = 2.0 * v - 1.0
    st = np.sqrt(1.0 - ct * ct)
    ph = 2.0 * math.pi * w
    p = r[:, None] * np.stack([st * np.cos(ph), st * np.sin(ph), ct], axis=1)
    p = _stranded(p)
    # Mirroring through the centre makes the two halves of the spread equal.
    return np.concatenate([p, -p])


STRANDS = 22
LOOSE = 0.16  # share of the gas left between the strands


def _strand_axes():
    pos, _ = _state_at_break()
    along = pos / np.linalg.norm(pos)
    up = np.array([0.0, 0.0, 1.0])
    return along, np.cross(up, along), up


def _stranded(p: np.ndarray) -> np.ndarray:
    """Gather most of the gas into strands that run along the coming stream.

    Only the place across the stream changes, not the distance toward the hole
    that sets the energy of an orbit. The strands are illustrative.
    """
    along, side, up = _strand_axes()
    a, s, z = p @ along, p @ side, p @ up
    rng = np.random.default_rng(41)
    rho = STAR_R * 0.86 * np.sqrt((np.arange(STRANDS) + 0.5) / STRANDS)
    ang = np.arange(STRANDS) * 2.39996 + rng.normal(0.0, 0.25, STRANDS)
    cs, cz = rho * np.cos(ang), rho * np.sin(ang)
    near = np.empty(len(p), dtype=np.int64)
    for i in range(0, len(p), 100_000):
        cut = slice(i, i + 100_000)
        near[cut] = ((s[cut, None] - cs) ** 2 + (z[cut, None] - cz) ** 2).argmin(1)
    # Each strand wanders a little on its way, so they cross instead of
    # running side by side.
    w1, w2 = rng.uniform(0.5, 1.7, (2, STRANDS))
    f1, f2 = rng.uniform(0.0, 2.0 * math.pi, (2, STRANDS))
    sway = 0.42
    ts_, tz = cs[near] + sway * np.sin(w1[near] * a + f1[near]), \
        cz[near] + sway * np.sin(w2[near] * a + f2[near])
    # The whole bundle still tapers with the round star.
    room = np.sqrt(np.maximum(STAR_R ** 2 - a * a, 0.0)) / STAR_R
    tight = np.array([0.90, 0.95, 0.975])[near % 3]
    pull = np.where(rng.random(len(p)) < LOOSE, 0.15, tight)
    s2 = s + pull * (ts_ * room - s)
    z2 = z + pull * (tz * room - z)
    return a[:, None] * along + s2[:, None] * side + z2[:, None] * up


def _anomaly_from_true(f, e):
    """Mean anomaly for true anomaly f, on ellipses and hyperbolas."""
    bound = e < 1.0
    k = np.sqrt(np.abs(1.0 - e) / (1.0 + e)) * np.tan(0.5 * f)
    ecc = 2.0 * np.arctan(np.where(bound, k, 0.0))
    hyp = 2.0 * np.arctanh(np.clip(np.where(bound, 0.0, k), -0.999999999, 0.999999999))
    return np.where(bound, ecc - e * np.sin(ecc), e * np.sinh(hyp) - hyp)


@lru_cache(maxsize=4)
def gas(count: int) -> dict[str, np.ndarray]:
    """Orbit of every gas particle from the moment the star breaks."""
    return _orbits(star_offsets(count))


def _orbits(offset: np.ndarray) -> dict[str, np.ndarray]:
    """Orbits of gas that starts at these places in the star as it breaks."""
    pos, vel = _state_at_break()
    x = pos + offset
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
    t_peri = T_BREAK - _anomaly_from_true(f0, e) / n
    turn = 3.0 / h2
    g0 = f0 + e * np.sin(f0)
    bound = e < 1.0
    # The returning gas runs into gas that left earlier: where two orbits
    # turned by one lap's worth cross.
    hit_f = math.pi - 3.0 * math.pi / h2
    hit = np.where(bound, t_peri + (2.0 * math.pi + _anomaly_from_true(hit_f, np.where(
        bound, e, 0.5))) / n, np.inf)
    return {"offset": offset, "e": e, "a": a, "n": n, "t_peri": t_peri, "p": p_axis,
            "q": q_axis, "turn": turn, "g0": g0, "bound": bound, "hit": hit}


STREAM_WIDTH = 0.52  # share of the free-orbit width the stream keeps once long


def orbit_energy(g: dict[str, np.ndarray]) -> np.ndarray:
    return np.where(g["bound"], -0.5, 0.5) / g["a"]


@lru_cache(maxsize=2)
def spine(nodes: int = 6000) -> dict[str, np.ndarray]:
    """Orbits along the stream's centre line, one for each orbit energy.

    They start on the line through the star toward the hole, where the energy
    spread is set, and are sorted by energy.
    """
    pos, _ = _state_at_break()
    radial = pos / np.linalg.norm(pos)
    line = np.linspace(-1.0, 1.0, nodes)[:, None] * STAR_R * radial
    g = _orbits(line)
    order = np.argsort(orbit_energy(g))
    return {k: v[order] for k, v in g.items()}


def narrowing(tau) -> np.ndarray:
    """How much of its free width the stream keeps: its own gravity holds it in."""
    x = np.clip((np.asarray(tau, dtype=np.float64) - 150.0) / 3500.0, 0.0, 1.0)
    return 1.0 - (1.0 - STREAM_WIDTH) * x * x * (3.0 - 2.0 * x)


def stream_positions(g: dict[str, np.ndarray], tau: float):
    """Gas positions with the stream drawn in toward its centre line."""
    pos, turned = orbit_positions(g, tau)
    keep = float(narrowing(tau))
    if keep < 0.999:
        s = spine()
        line, _ = orbit_positions(s, tau)
        at, have = orbit_energy(g), orbit_energy(s)
        mid = np.stack([np.interp(at, have, line[:, k]) for k in range(3)], axis=1)
        pos = mid + (pos - mid) * keep
    return pos, turned


def return_time(g: dict[str, np.ndarray]) -> float:
    """Scene time from closest pass until the first gas is back.

    Taken as the 0.5th percentile of bound lap times, so one stray particle
    cannot set the clock.
    """
    lap = 2.0 * math.pi / g["n"][g["bound"]]
    return float(np.quantile(lap, 0.005))


def kepler(mean: np.ndarray, e: np.ndarray) -> np.ndarray:
    """Eccentric (e < 1) or hyperbolic (e > 1) anomaly for each mean anomaly."""
    from sim_core.torn_star_kepler import solve

    return solve(mean, e)


def orbit_positions(g: dict[str, np.ndarray], tau: float, idx=slice(None)):
    """(positions, true anomaly since the break) of the gas at time tau >= T_BREAK."""
    e, a, n = g["e"][idx], g["a"][idx], g["n"][idx]
    mean = n * (tau - g["t_peri"][idx])
    bound = g["bound"][idx]
    laps = np.where(bound, np.floor((mean + math.pi) / (2.0 * math.pi)), 0.0)
    ecc = kepler(mean - 2.0 * math.pi * laps, e)
    root = np.sqrt(np.abs(1.0 - e * e))
    cb = np.cos(ecc)
    with np.errstate(over="ignore"):
        ch = np.cosh(np.where(bound, 0.0, ecc))
        sh = np.sinh(np.where(bound, 0.0, ecc))
    xo = np.where(bound, a * (cb - e), a * (e - ch))
    yo = a * root * np.where(bound, np.sin(ecc), sh)
    f = np.arctan2(yo, xo)
    ang = g["turn"][idx] * (f + 2.0 * math.pi * laps + e * np.sin(f) - g["g0"][idx])
    c, s = np.cos(ang), np.sin(ang)
    u, v = xo * c - yo * s, xo * s + yo * c
    return u[:, None] * g["p"][idx] + v[:, None] * g["q"][idx], f + 2.0 * math.pi * laps


# -- clock, camera, bake ------------------------------------------------------
def film_clock(actor: Any, duration: float) -> tuple[np.ndarray, np.ndarray]:
    """(film seconds, scene time). Smooth and always forward."""
    keys = [(t, v) for t, v in actor.clock_keys]
    t = np.linspace(0.0, duration, int(duration * 120) + 1)
    # Interpolated in a signed log of time, so slow and fast stretches join smoothly.
    soft = [(k, math.asinh(v / 200.0)) for k, v in keys]
    return t, 200.0 * np.sinh(np.array([curve(soft, float(x)) for x in t]))


def camera_lookup(tau: float):
    def where(name: str, _t: float = 0.0) -> np.ndarray:
        low = name.strip().lower()
        if low == "hole":
            return np.zeros(3)
        if low == "star":
            return centre(tau)
        if low == "stream":
            # Below the middle of the gas, so the returning end stays in view.
            return STREAM_SHARE * centre(tau)
        raise ValueError(f"unknown torn_star camera target {name!r}")
    return where


def bake_torn(spec: Any, actor: Any) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    n = int(round(float(spec.duration_sec) * float(spec.fps)))
    t = np.arange(n) / float(spec.fps)
    tau = np.interp(t, *film_clock(actor, float(spec.duration_sec)))
    g = gas(int(actor.particle_count))
    back = return_time(g)
    days_real = real_return_days()
    days = tau / back * days_real
    star = centre(tau)
    return ({"tau": tau, "days": np.maximum(days, 0.0),
             "positions": np.stack([star, np.zeros_like(star)], axis=1),
             "names": np.asarray(["Star", "Hole"])}, {
        "tde_black_hole_million_suns": MASS_MSUN / 1e6,
        "tde_tidal_radius_million_km": TIDAL_M / 1e9,
        "tde_horizon_radius_million_km": 2.0 * RG_M / 1e9,
        "tde_closest_pass_million_km": R_PERI * RG_M / 1e9,
        "tde_return_days": days_real,
        "tde_escaping_percent": 100.0 * float((~g["bound"]).mean()),
        "tde_particles": int(len(g["e"])),
        "tde_star_drawn_times_life_size": STAR_R * RG_M / R_SUN_M,
        "tde_end_days": float(days[-1]),
    })


def screen_track(spec: Any, actor: Any, width: int, height: int) -> dict[str, np.ndarray]:
    """Pixel x, y, depth of the star centre and the hole, plus focal length."""
    from blender_kit.camera_rigs import ContinuousOrbitRig

    rig = ContinuousOrbitRig.from_spec_camera(spec.camera, width=width, height=height)
    fps = float(spec.fps)
    clock = film_clock(actor, float(spec.duration_sec))
    rows = []
    for i in range(int(round(float(spec.duration_sec) * fps))):
        tau = float(np.interp(i / fps, *clock))
        pos, _aim, right, up, back = rig.evaluate_full(i / fps, camera_lookup(tau))
        pts = np.stack([centre(tau), np.zeros(3)])
        q = (pts - np.asarray(pos)) @ np.stack([right, up, back]).T
        z = -q[:, 2]
        f = 0.5 * width / math.tan(math.radians(rig.evaluate_fov_x_deg(i / fps)) * 0.5)
        safe = np.where(z > 1e-3, z, 1e-3)
        rows.append((0.5 * width + f * q[:, 0] / safe, 0.5 * height - f * q[:, 1] / safe,
                     z, np.full(len(z), f)))
    x, y, z, f = (np.stack(a) for a in zip(*rows))
    return {"x": x, "y": y, "z": z, "f": f[:, 0]}
