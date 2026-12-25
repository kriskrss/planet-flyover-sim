"""A fall into Jupiter as a normal film. Works like ``ground_film``: the camera follows ``Guide``."""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from blender_kit.camera_rigs import ContinuousOrbitRig
from sim_core.ground_film import GroundFilmRenderer, camera_track, lookup
from sim_core.jupiter_flight_render import RADIUS_KM, JupiterFlightRenderer

# The Galileo probe, December 7, 1995: about 166 K where the pressure is 1 bar, and
# about 152 C at 23 bars, its last reading, about 132 km further down.
ONE_BAR_C, WARMING_C_PER_KM, COLDEST_C = -107.0, 1.96, -160.0
PROBE_END_KM = 132.0
WATER_CLOUD_C = 0.0


def altitude(p: np.ndarray) -> np.ndarray:
    p = np.atleast_2d(p)
    a = (p * p).sum(1) + 2 * p[:, 2] * RADIUS_KM
    return a / (np.sqrt(a + RADIUS_KM ** 2) + RADIUS_KM)


def celsius(up_km):
    """Temperature at a height above the one-bar level. Rises steadily with depth, as the probe measured."""
    return np.maximum(ONE_BAR_C - WARMING_C_PER_KM * np.asarray(up_km, float), COLDEST_C)


def bake_jupiter(spec: Any, actor: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    track, find = camera_track(spec, actor), lookup(actor)
    up = altitude(track)
    return {"height_km": up, "celsius": celsius(up), "guide": np.array([find("Guide", i / float(spec.fps)) for i in range(len(track))])}, {
        "jupiter_probe_end_c": round(float(celsius(-PROBE_END_KM)), 0), "jupiter_end_c": round(float(celsius(up[-1])), 1),
        "jupiter_spring_day_km": round((20.0 - ONE_BAR_C) / WARMING_C_PER_KM, 1)}


class JupiterFilmRenderer(GroundFilmRenderer):
    def __init__(self, spec: Any, actor: Any, width: int, height: int) -> None:
        self.actor, self.w, self.h, self.duration = actor, width, height, float(spec.duration_sec)
        self.rig = ContinuousOrbitRig.from_spec_camera(spec.camera, width=width, height=height)
        self.find = lookup(actor)
        self.land = JupiterFlightRenderer(tuple(actor.site), tuple(actor.sun), width, height, samples=int(actor.samples), exposure=float(actor.exposure),
                                          bloom=float(actor.bloom), bolts=[list(b) for b in actor.lightning])

    def anchors(self, t: float) -> dict[str, Any]:
        cam = self.camera(t)
        x, y, z = cam["axes"] @ (np.array([0.0, 0.0, -RADIUS_KM]) - cam["pos"])
        far = math.sqrt(max(x * x + y * y + z * z - RADIUS_KM ** 2, 1.0))
        z = max(-z, 0.05 * RADIUS_KM)
        return {"Jupiter": {"u": round(0.5 * self.w + cam["f"] * x / z, 3), "v": round(0.5 * self.h - cam["f"] * y / z, 3), "z_cam": round(z, 3),
                            "r_px": round(cam["f"] * RADIUS_KM / far, 3), "in_frame": True, "label_alpha": 0.0}}


def check(spec: Any, actor: Any, height_km: np.ndarray, shown_c: np.ndarray) -> tuple[list[str], dict[str, Any]]:
    """Starts far out, only ever falls, gets below the clouds, and the thermometer matches the depth."""
    up, errors = altitude(camera_track(spec, actor)), []
    if up[0] < 20_000:
        errors.append("the fall must start at least 20,000 km up")
    if (np.diff(up) > 0).any():
        errors.append(f"the camera climbs again at {int(np.argmax(np.diff(up) > 0)) / float(spec.fps):.1f} s")
    if up[-1] > -90 or up[-1] < -PROBE_END_KM - 5:
        errors.append(f"the fall must end below the clouds, 90 to {PROBE_END_KM:.0f} km down, where a probe has measured: now {-up[-1]:.0f} km")
    if len(height_km) != len(up) or np.abs(height_km - up).max() > 1e-6 or np.abs(shown_c - celsius(up)).max() > 1e-6:
        errors.append("the thermometer does not match the depth")
    return errors, {"deepest_km": round(float(-up[-1]), 1), "end_c": round(float(shown_c[-1]), 1)}
