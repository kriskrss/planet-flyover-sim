"""Truth for a zoom ladder: Earth to a black hole at one scale.

One number drives the film: the width of the screen in kilometres, read from
the camera keyframes. Positions, orbits, the black hole and the counter all
use it, so nothing needs a hand-off between scales.

Coordinates are kilometres from the Sun in the J2000 ecliptic frame. The
black hole is centred on the Sun: this is a size comparison, not a place.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

AU_KM = 149597870.7
OBLIQUITY_DEG = 23.4392911
EARTH_RADIUS_KM = 6371.0
SUN_RADIUS_KM = 695700.0
MOON_ORBIT_KM = 384400.0  # mean Earth-Moon distance
GM_SUN = 1.32712440018e11  # km^3/s^2
GM_EARTH_MOON = 398600.4418 + 4902.800066
PLANETS = ("Mercury", "Venus", "Earth", "Mars", "Jupiter", "Saturn",
           "Uranus", "Neptune")
# Distance of the parked camera in r_g. Far enough that perspective across
# the shadow stays under 0.3 percent, near enough to keep a wide sky.
CAMERA_RG = 80.0


def equatorial_to_ecliptic() -> np.ndarray:
    e = math.radians(OBLIQUITY_DEG)
    c, s = math.cos(e), math.sin(e)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, s], [0.0, -s, c]])


def osculating_ellipse(pos_km: np.ndarray, vel_km_s: np.ndarray, gm: float
                       ) -> dict[str, Any]:
    """Ellipse as centre + cos(E) P + sin(E) Q about the focus, and E now."""
    r = float(np.linalg.norm(pos_km))
    h = np.cross(pos_km, vel_km_s)
    e_vec = np.cross(vel_km_s, h) / gm - pos_km / r
    ecc = float(np.linalg.norm(e_vec))
    a = 1.0 / (2.0 / r - float(vel_km_s @ vel_km_s) / gm)
    p_hat = e_vec / ecc
    q_hat = np.cross(h / np.linalg.norm(h), p_hat)
    b = a * math.sqrt(1.0 - ecc * ecc)
    return {"a_km": a, "ecc": ecc, "centre": -a * ecc * p_hat,
            "p": a * p_hat, "q": b * q_hat,
            "e_now": math.atan2(float(pos_km @ q_hat) / b,
                                float(pos_km @ p_hat) / a + ecc)}


def solar_system(epoch_jd: float) -> dict[str, dict[str, Any]]:
    """Positions and osculating orbits of the planets and the Moon."""
    from sim_core.catalogues import JPLEphemeris

    root = Path(__file__).resolve().parent.parent / "data"
    rot = equatorial_to_ecliptic()
    out: dict[str, dict[str, Any]] = {}
    jpl = JPLEphemeris(root / "de421.bsp")
    try:
        sun = jpl.state_ssb_km("Sun", jd=epoch_jd)
        states = {}
        for name in (*PLANETS, "Moon"):
            pos, vel = jpl.state_ssb_km(name, jd=epoch_jd)
            states[name] = (rot @ (pos - sun[0]), rot @ (vel - sun[1]) / 86400.0)
    finally:
        jpl.close()
    for name in PLANETS:
        pos, vel = states[name]
        out[name] = {"pos": pos, "orbit": osculating_ellipse(pos, vel, GM_SUN),
                     "about": np.zeros(3)}
    earth = states["Earth"]
    pos, vel = states["Moon"]
    out["Moon"] = {"pos": pos, "about": earth[0], "orbit": osculating_ellipse(
        pos - earth[0], vel - earth[1], GM_EARTH_MOON)}
    return out


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def recentre_weight(width_km, band: tuple[float, float]):
    """0 while Earth is centred, 1 once the Sun is, smooth in log width."""
    lo, hi = (math.log(v) for v in band)
    x = np.clip((np.log(width_km) - lo) / (hi - lo), 0.0, 1.0)
    return x * x * x * (x * (6.0 * x - 15.0) + 10.0)


def sun_angle(epoch_jd: float) -> np.ndarray:
    """Greenwich sidereal angle in radians at a Julian date (UT)."""
    return math.radians((280.46061837 + 360.98564736629 * (epoch_jd - 2451545.0))
                        % 360.0)


def bake_ladder(spec: Any, actor: Any) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """(per-frame arrays, summary truth) for one zoom_ladder actor."""
    from blender_kit.camera_rigs import ContinuousOrbitRig
    from sim_core.kerr import horizon_rg
    from sim_core.kerr_camera import pinned_black_hole, rg_metres
    from sim_core.kerr_raytracer_mlx import bardeen_shadow_extents_rg

    rig = ContinuousOrbitRig.from_spec_camera(
        spec.camera, width=spec.resolution[0], height=spec.resolution[1])
    n = int(round(float(spec.duration_sec) * float(spec.fps)))
    t = np.arange(n) / float(spec.fps)
    pose = np.array([rig.evaluate_spherical(x) for x in t])
    uv = np.array([rig.evaluate_screen_uv(x) for x in t])
    width_km = pose[:, 0]
    rec = pinned_black_hole(actor.black_hole)
    mass = float(rec["mass_msun"])
    rg_km = rg_metres(mass) / 1000.0
    a = float(actor.spin_a_star)
    shadow = bardeen_shadow_extents_rg(a, 90.0 - float(pose[-1, 1]))
    shadow_km = float(shadow["horizontal_width_rg"]) * rg_km
    bodies = solar_system(float(actor.epoch_jd))
    neptune_km = 2.0 * bodies["Neptune"]["orbit"]["a_km"]
    horizon_km = 2.0 * horizon_rg(a) * rg_km
    arrays = {
        "screen_width_km": width_km, "elev_deg": pose[:, 1],
        "azim_deg": pose[:, 2], "uv_x": uv[:, 0], "uv_y": uv[:, 1],
        "recentre": recentre_weight(width_km, actor.recentre_km),
    }
    truth = {
        "zoom_mass_msun": mass,
        "zoom_rg_km": rg_km,
        "zoom_spin_a_star": a,
        "zoom_earth_diameter_km": 2.0 * EARTH_RADIUS_KM,
        "zoom_moon_orbit_width_km": 2.0 * MOON_ORBIT_KM,
        "zoom_earth_orbit_width_km": 2.0 * bodies["Earth"]["orbit"]["a_km"],
        "zoom_neptune_orbit_width_km": neptune_km,
        "zoom_horizon_width_km": horizon_km,
        "zoom_shadow_width_km": shadow_km,
        "zoom_shadow_to_neptune_orbit": shadow_km / neptune_km,
        "zoom_horizon_to_neptune_orbit": horizon_km / neptune_km,
        "zoom_start_width_km": float(width_km[0]),
        "zoom_end_width_km": float(width_km[-1]),
    }
    return arrays, truth
