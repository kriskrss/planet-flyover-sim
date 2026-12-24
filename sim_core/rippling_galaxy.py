"""The Milky Way's disc as it really bends: the measured warp and the Great Wave.

Scene units follow sun_voyage: 1000 units is 15 kpc, +z is galactic north, today's
Sun is at -x and moves toward +y. ``phi`` is the angle from the Sun around the
centre, in the direction the galaxy turns.

Measured
- Warp: Zhou et al. 2025 (arXiv:2507.06494), from Cepheid stars: height, twist and
  slow turning. The disc rises on the side the Sun is moving toward.
- Great Wave: Poggio et al. 2025 (A&A 699, arXiv:2407.18659): crest 150 to 200 pc
  high at 10 to 14 kpc on the Sun's side, moving outward.

Assumed: the wave's length (4 kpc, the paper's lower limit), its speed (10 km/s,
the paper's toy model), and that it runs all the way around the galaxy.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from sim_core.sun_voyage import LAP_MYR, UNITS_PER_KPC
from sim_core.sun_voyage_render import make_galaxy

WARP_A, WARP_B = 0.00019, 3.08
NODE_DEG_PER_KPC, NODE_DEG = 3.87, -41.79
WARP_TURN_KMS_KPC = 4.86
KMS_KPC_TO_RAD_PER_MYR = 1.0227e-3
WAVE_KPC, WAVE_LENGTH_KPC, WAVE_KMS = 0.175, 4.0, 10.0
CREST_KPC, CREST_SLOPE = 12.3, 2.0  # further out ahead of the Sun, nearer behind it
EDGE_KPC = 16.5
CORE_UNITS = 150.0  # radius of the bright middle, about 2.2 kpc
SOURCES = {
    "warp": "Zhou et al. 2025, arXiv:2507.06494",
    "great wave": "Poggio et al. 2025, A&A 699, arXiv:2407.18659",
}


def _step(x, lo: float, hi: float, xp):
    q = xp.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return q * q * (3.0 - 2.0 * q)


def grown(span, t):
    """0 before ``span``, 1 after it; 1 throughout without one."""
    return _step(np.asarray(t, dtype=np.float64), *span, np) if span else 1.0


def gain(g: Any, t):
    return 1.0 + (g.height_gain - 1.0) * grown(g.stretch_sec, t)


def warp_kpc(r, phi, myr: float, xp=np):
    turn = WARP_TURN_KMS_KPC * KMS_KPC_TO_RAD_PER_MYR * myr
    node = (NODE_DEG_PER_KPC * r + NODE_DEG) * math.pi / 180.0 + turn
    return WARP_A * xp.minimum(r, EDGE_KPC) ** WARP_B * xp.sin(phi - node)


def wave_kpc(r, phi, myr: float, xp=np):
    out = r - (CREST_KPC + CREST_SLOPE * xp.sin(phi)) - WAVE_KMS * KMS_KPC_TO_RAD_PER_MYR * myr
    return WAVE_KPC * xp.cos(2.0 * math.pi * out / WAVE_LENGTH_KPC) * _step(r, 8.0, 10.5, xp)


def height_kpc(g: Any, r, phi, myr: float, xp=np):
    """True height of the disc's middle, before it is exaggerated."""
    z = 0.0 * r
    if g.warp:
        z = z + warp_kpc(r, phi, myr, xp)
    if g.wave:
        z = z + wave_kpc(r, phi, myr, xp)
    return z


def surface(g: Any, r_kpc, phi, t: float) -> np.ndarray:
    """Scene position of a place on the disc. ``phi`` is where it is at that moment."""
    r, phi = np.broadcast_arrays(np.asarray(r_kpc, float), np.asarray(phi, float))
    ang = math.pi - phi
    return np.stack([r * np.cos(ang), r * np.sin(ang),
                     gain(g, t) * height_kpc(g, r, phi, t * g.myr_per_sec)], axis=-1) * UNITS_PER_KPC


def ride(g: Any, r_kpc: float, ahead_deg: float, t) -> np.ndarray:
    """A star that circles with the disc and rises and falls with it."""
    myr = np.asarray(t, dtype=np.float64) * g.myr_per_sec
    # Flat rotation: one speed everywhere, so inner stars lap sooner.
    lap = LAP_MYR * r_kpc / 8.277
    phi = math.radians(ahead_deg) + 2.0 * math.pi * myr / lap
    ang = math.pi - phi
    z = gain(g, t) * (
        (WARP_A * r_kpc ** WARP_B * np.sin(phi - math.radians(
            NODE_DEG_PER_KPC * r_kpc + NODE_DEG)
            - WARP_TURN_KMS_KPC * KMS_KPC_TO_RAD_PER_MYR * myr) if g.warp else 0.0)
        + (wave_kpc(np.full(np.shape(myr), r_kpc), phi, myr) if g.wave else 0.0))
    return np.stack([r_kpc * np.cos(ang), r_kpc * np.sin(ang), z + 0.0 * ang],
                    axis=-1) * UNITS_PER_KPC


def make_points(count: int) -> dict[str, np.ndarray]:
    """The approved galaxy with its arms trailing, and a fuller outer disc."""
    g = make_galaxy(count)
    for k in ("stars", "gas", "dust"):
        g[k] = g[k] * np.array([1.0, -1.0, 1.0], np.float32)
    rng = np.random.default_rng(31)
    n = count // 2
    r = 9.0 + 7.5 * rng.random(n) ** 1.25
    r = r + rng.normal(0.0, 0.25, n)
    # Broken, trailing arms that thin out toward the edge.
    a = rng.integers(0, 4, n) * 0.5 * math.pi + np.log(r / 3.4) / math.tan(math.radians(13.0))
    a = np.where(rng.random(n) < 0.55, a + rng.normal(0.0, 0.24, n),
                 rng.uniform(0.0, 2.0 * math.pi, n))
    p = np.stack([r * np.cos(a), r * np.sin(a), rng.laplace(0.0, 0.09, n)], 1) * UNITS_PER_KPC
    lum = 0.5 * (0.20 + rng.pareto(2.0, n).clip(0.0, 14.0)) * np.clip((17.0 - r) / 5.0, 0.0, 1.0)
    rgb = np.array([0.50, 0.66, 1.0]) * (0.75 + 0.5 * rng.random((n, 1))) * lum[:, None]
    g["stars"] = np.concatenate([g["stars"], p.astype(np.float32)])
    g["stars_rgb"] = np.concatenate([g["stars_rgb"], rgb.astype(np.float32)])
    # Thin gas out there: faint, until a crest lights it up.
    k = rng.random(n) < 0.35
    haze = np.array([0.20, 0.34, 0.95]) * 0.42 * np.clip((16.8 - r[k]) / 4.0, 0.0, 1.0)[:, None]
    g["gas"] = np.concatenate([g["gas"], p[k].astype(np.float32)])
    g["gas_rgb"] = np.concatenate([g["gas_rgb"], haze.astype(np.float32)])
    return g


def truth(g: Any) -> dict[str, Any]:
    return {"kit_galaxy_height_gain": float(g.height_gain),
            "kit_galaxy_warp_kpc": float(WARP_A * 14.0 ** WARP_B),
            "kit_galaxy_warp_light_years": float(WARP_A * 14.0 ** WARP_B * 3261.56),
            "kit_galaxy_wave_pc": WAVE_KPC * 1000.0,
            "kit_galaxy_wave_light_years": WAVE_KPC * 3261.56,
            "kit_sun_lap_myr": float(LAP_MYR)}
