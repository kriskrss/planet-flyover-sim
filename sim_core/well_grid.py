"""Bodies resting in one stretched grid, for the well_grid actor.

Order and catalogue values are real. Two power laws make the range fit in one
picture, and the bake discloses both:

* drawn radius grows as real radius ** SIZE_POWER (Earth is 1 unit);
* drawn well depth grows as escape speed ** DEPTH_POWER (Earth is 1 unit).

So a wider body is always drawn wider, and a body that is harder to leave
always sits in a deeper well. Black hole wells are drawn without a floor.
"""
from __future__ import annotations

import math
from typing import Any, NamedTuple

import numpy as np

from sim_core.zoom_ladder import EARTH_RADIUS_KM, SUN_RADIUS_KM

GM_SUN = 1.32712440018e11  # km^3/s^2
C_KMS = 299792.458
SIZE_POWER = 0.32
DEPTH_POWER = 0.40
# A resting ball touches its dent at this share of its radius.
CONTACT = 0.8
# Wells fade out by this many contact radii, plus a fixed margin.
REACH = (7.0, 5.0)


class Body(NamedTuple):
    kind: str  # planet, star, white_dwarf, red_giant, black_hole
    mass_msun: float
    radius_km: float  # horizon radius 2GM/c^2 for black holes
    x: float
    y: float
    label: str


def _horizon_km(mass: float) -> float:
    return 2.0 * GM_SUN * mass / C_KMS ** 2


# Sources: planets NASA/JPL; Sirius B Bond et al. 2017, ApJ 840, 70;
# Arcturus Ramirez & Allende Prieto 2011, ApJ 743, 135; Cygnus X-1
# Miller-Jones et al. 2021, Science 371, 1046; Sagittarius A* GRAVITY
# Collaboration 2022, A&A 657, L12.
BODIES: dict[str, Body] = {
    "Earth": Body("planet", 3.0035e-6, EARTH_RADIUS_KM, -3.0, 0.0, "Earth"),
    "Jupiter": Body("planet", 9.5479e-4, 69911.0, 5.0, 8.0, "Jupiter"),
    "Sun": Body("star", 1.0, SUN_RADIUS_KM, -9.0, 22.0, "Sun"),
    "Sirius B": Body("white_dwarf", 1.018, 5634.0, 9.0, 33.0, "White dwarf"),
    "Arcturus": Body("red_giant", 1.08, 25.4 * SUN_RADIUS_KM, -17.0, 62.0, "Red giant"),
    "Cygnus X-1": Body("black_hole", 21.2, _horizon_km(21.2), 20.0, 64.0, "Black hole"),
    "Sagittarius A*": Body("black_hole", 4.297e6, _horizon_km(4.297e6), 14.0, 150.0,
                           "Giant black hole"),
}
NAMES = tuple(BODIES)


def escape_speed_kms(name: str) -> float:
    b = BODIES[name]
    return math.sqrt(2.0 * GM_SUN * b.mass_msun / b.radius_km)


def drawn_radius(name: str) -> float:
    return (BODIES[name].radius_km / EARTH_RADIUS_KM) ** SIZE_POWER


def drawn_depth(name: str) -> float:
    return (escape_speed_kms(name) / escape_speed_kms("Earth")) ** DEPTH_POWER


def well_table() -> np.ndarray:
    """Per body: x, y, contact radius, depth, reach, ball radius, is hole."""
    rows = []
    for name, b in BODIES.items():
        r = drawn_radius(name)
        hole = b.kind == "black_hole"
        rc = r if hole else CONTACT * r
        rows.append((b.x, b.y, rc, drawn_depth(name), REACH[0] * rc + REACH[1], r,
                     float(hole)))
    return np.array(rows, dtype=np.float64)


def sheet_height(x, y, skip: int | None = None) -> np.ndarray:
    """Height of the grid outside the balls (they press their own cup)."""
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    z = np.zeros(np.broadcast(x, y).shape)
    for i, (bx, by, rc, depth, reach, _r, _hole) in enumerate(well_table()):
        if i == skip:
            continue
        rho = np.hypot(x - bx, y - by)
        z = z - depth * rc / np.maximum(rho, rc) * np.exp(-(rho / reach) ** 2)
    return z


def body_centres() -> np.ndarray:
    """Centre of every body, resting in its own dent."""
    out = []
    for i, (bx, by, rc, depth, reach, r, hole) in enumerate(well_table()):
        z = float(sheet_height(bx, by, skip=i))
        if hole:
            z -= 0.35 * r  # floats in the mouth of its funnel
        else:
            z += r * math.sqrt(1.0 - CONTACT ** 2) - depth * math.exp(-(rc / reach) ** 2)
        out.append((bx, by, z))
    return np.array(out)


def camera_lookup(name: str, _t: float = 0.0) -> np.ndarray:
    """World point for a camera target name."""
    low = name.strip().lower()
    for n, c in zip(NAMES, body_centres()):
        if n.lower() == low:
            return c
    if low == "grid":
        return np.array([6.0, 74.0, 0.0])
    raise ValueError(f"unknown well_grid camera target {name!r}")


def focus_track(spec: Any) -> np.ndarray:
    """Index of the body the camera is on in each frame, by nearest keyframe."""
    keys = [(float(k.t_sec), str(k.target)) for k in spec.camera.keyframes
            if str(k.target).lower() != "grid"]
    n = int(round(float(spec.duration_sec) * float(spec.fps)))
    t = np.arange(n) / float(spec.fps)
    lower = [x.lower() for x in NAMES]
    kt = np.array([k[0] for k in keys])
    ki = np.array([lower.index(k[1].lower()) for k in keys])
    mids = 0.5 * (kt[1:] + kt[:-1])
    return ki[np.searchsorted(mids, t)]


def bake_wells(spec: Any, actor: Any) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    n = int(round(float(spec.duration_sec) * float(spec.fps)))
    centres = body_centres()
    logs = np.log([escape_speed_kms(x) for x in NAMES])
    # The counter holds each body's value and rolls over in half a second.
    track = logs[focus_track(spec)]
    k = np.hanning(int(0.5 * float(spec.fps)) | 1)
    pad = len(k) // 2
    track = np.convolve(np.pad(track, pad, mode="edge"), k / k.sum(), mode="valid")
    sun, dwarf, giant = (BODIES[x] for x in ("Sun", "Sirius B", "Arcturus"))
    truth = {
        "wells_dwarf_mass_suns": dwarf.mass_msun,
        "wells_dwarf_radius_earths": dwarf.radius_km / EARTH_RADIUS_KM,
        "wells_giant_mass_suns": giant.mass_msun,
        "wells_giant_radius_suns": giant.radius_km / sun.radius_km,
        "wells_final_mass_suns": BODIES["Sagittarius A*"].mass_msun,
        "wells_sun_mass_earths": sun.mass_msun / BODIES["Earth"].mass_msun,
        "wells_escape_kms": {x: escape_speed_kms(x) for x in NAMES},
        "wells_size_power": SIZE_POWER, "wells_depth_power": DEPTH_POWER,
    }
    return ({"escape_kms": np.exp(track), "names": np.asarray(NAMES),
             "positions": np.repeat(centres[None], n, axis=0),
             "radii": np.array([drawn_radius(x) for x in NAMES])}, truth)


def screen_track(spec: Any, width: int, height: int) -> tuple[np.ndarray, ...]:
    """Pixel x, y, depth and radius of every body in every frame."""
    from blender_kit.camera_rigs import ContinuousOrbitRig

    rig = ContinuousOrbitRig.from_spec_camera(spec.camera, width=width, height=height)
    centres, fps = body_centres(), float(spec.fps)
    radii = np.array([drawn_radius(x) for x in NAMES])
    rows = []
    for i in range(int(round(float(spec.duration_sec) * fps))):
        pos, _aim, right, up, back = rig.evaluate_full(i / fps, camera_lookup)
        q = (centres - np.asarray(pos)) @ np.stack([right, up, back]).T
        z = -q[:, 2]
        f = 0.5 * width / math.tan(math.radians(rig.evaluate_fov_x_deg(i / fps)) * 0.5)
        safe = np.where(z > 1e-3, z, 1e-3)
        rows.append((0.5 * width + f * q[:, 0] / safe, 0.5 * height - f * q[:, 1] / safe,
                     z, f * radii / safe))
    return tuple(np.stack(a) for a in zip(*rows))
