"""A flight over the lava world 55 Cancri e as a normal film. Works like ``ground_film``: the camera follows ``Guide``."""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from blender_kit.camera_rigs import ContinuousOrbitRig
from sim_core.ground_film import GroundFilmRenderer, camera_track, lookup
from sim_core.lava_flight_render import RADIUS_KM, STAR_ANGLE, LavaFlightRenderer

YEAR_HOURS = 0.7365474 * 24       # Bourrier et al. 2018
DISTANCE_AU = 0.01544
SUN_ANGLE = 0.00465047            # half the width of our Sun in our sky, radians


def height_km(track: np.ndarray) -> np.ndarray:
    a = (track * track).sum(1) + 2 * track[:, 2] * RADIUS_KM
    return a / (np.sqrt(a + RADIUS_KM ** 2) + RADIUS_KM)


def star_up_deg(track: np.ndarray, sun: tuple[float, float]) -> np.ndarray:
    """How far the top edge of the star stands above the edge of the planet, in degrees. Below 0 it is hidden."""
    a, e = (math.radians(v) for v in sun)
    s = np.array([math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e)])
    p = track + [0.0, 0.0, RADIUS_KM]
    far = np.linalg.norm(p, axis=1)
    height = np.arcsin(np.clip(p @ s / far, -1, 1))
    return np.degrees(height + STAR_ANGLE + np.arccos(np.clip(RADIUS_KM / far, -1, 1)))


def bake_lava(spec: Any, actor: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    track, find = camera_track(spec, actor), lookup(actor)
    return {"height_km": height_km(track), "star_up_deg": star_up_deg(track, actor.sun),
            "guide": np.array([find("Guide", i / float(spec.fps)) for i in range(len(track))])}, {
        "lava_year_hours": round(YEAR_HOURS, 1), "lava_planet_earths": round(RADIUS_KM / 6371.0, 3),
        "lava_times_closer": round(1 / DISTANCE_AU, 1), "lava_star_times_wider": round(STAR_ANGLE / SUN_ANGLE, 1)}


class LavaFilmRenderer(GroundFilmRenderer):
    def __init__(self, spec: Any, actor: Any, width: int, height: int) -> None:
        self.actor, self.w, self.h, self.duration = actor, width, height, float(spec.duration_sec)
        self.rig = ContinuousOrbitRig.from_spec_camera(spec.camera, width=width, height=height)
        self.find = lookup(actor)
        self.land = LavaFlightRenderer(tuple(actor.sun), width, height, samples=int(actor.samples), exposure=float(actor.exposure), bloom=float(actor.bloom))

    def anchors(self, t: float) -> dict[str, Any]:
        return {"55 Cancri e": super().anchors(t)["Ground"]}


def check(spec: Any, actor: Any, shown_km: np.ndarray, land: Any = None) -> tuple[list[str], dict[str, Any]]:
    """Starts in space, flies low over the lava without touching it, and keeps the star hidden until the answer."""
    track, fps, errors = camera_track(spec, actor), float(spec.fps), []
    up, star = height_km(track), star_up_deg(track, actor.sun)
    if up[0] < 3_000:
        errors.append("the flight must start at least 3,000 km up")
    low = up < 4.0
    if low.sum() < 5 * fps:
        errors.append(f"only {low.sum() / fps:.1f} s below 4 km, need 5")
    land = land or LavaFlightRenderer(tuple(actor.sun), 16, 16, samples=1)
    near = np.hypot(track[:, 0], track[:, 1]) < 480
    room = np.array([up[i] - max(land.height(p[0] + a, p[1] + b) for a, b in ((0, 0), (.1, 0), (-.1, 0), (0, .1), (0, -.1)))
                     for i, p in enumerate(track) if near[i]])
    if room.min() < 0.3:
        errors.append(f"the camera comes within {room.min():.2f} km of the ground, need 0.3")
    first = float(spec.hook_opening.reveal_u) * float(spec.duration_sec)
    shown = np.flatnonzero(star > 1.0)
    rises = shown[0] / fps if len(shown) else math.inf
    if rises < first - 1.0:
        errors.append(f"the star is already up at {rises:.1f} s, before the answer at {first:.1f} s")
    if star[-1] < STAR_ANGLE * 180 / math.pi * 0.8:
        errors.append("the star must have risen at least 40% of the way by the end")
    if len(shown_km) != len(up) or np.abs(shown_km - up).max() > 1e-6:
        errors.append("the stored height does not match the camera")
    return errors, {"closest_km": round(float(room.min()), 2), "star_rises_sec": round(float(rises), 2), "star_up_at_end_deg": round(float(star[-1]), 1)}
