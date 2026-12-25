"""A flight into Saturn's rings as a normal film. Works like ``ground_film``: the camera follows ``Guide``."""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np

from blender_kit.camera_rigs import ContinuousOrbitRig
from sim_core.ground_film import GroundFilmRenderer, camera_track, lookup
from sim_core.ring_flight_render import HALF_THICK_KM, RingFlightRenderer
from sim_core.saturn_rain import RADIUS_KM

RING_WIDE_KM = 273_600.0      # across the main rings, to the outer edge of the A ring
THICK_M = 10.0                # "on the order of 10 metres thick, or less" (NASA, Cassini FAQ)
EARTH_KM = 12_742.0
PAPER_M = 0.0001              # an ordinary sheet of paper, 0.1 mm


def bake_rings(spec: Any, actor: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    track, find = camera_track(spec, actor), lookup(actor)
    return {"height_km": np.maximum(track[:, 2], 0.0), "guide": np.array([find("Guide", i / float(spec.fps)) for i in range(len(track))])}, {
        "rings_thick_m": THICK_M, "rings_wide_km": RING_WIDE_KM, "rings_wide_earths": round(RING_WIDE_KM / EARTH_KM, 1),
        "rings_paper_km": round(PAPER_M * RING_WIDE_KM / THICK_M, 2)}


class RingFilmRenderer(GroundFilmRenderer):
    def __init__(self, spec: Any, actor: Any, width: int, height: int) -> None:
        self.actor, self.w, self.h, self.duration = actor, width, height, float(spec.duration_sec)
        self.rig = ContinuousOrbitRig.from_spec_camera(spec.camera, width=width, height=height)
        self.find = lookup(actor)
        # The way the camera really goes is what must stay free of ice.
        way = SimpleNamespace(t=np.array([0.0, self.duration]), values=lambda t: self.camera(t)["pos"])
        self.land = RingFlightRenderer(way, tuple(actor.sun), width, height, ring_km=float(actor.ring_km), samples=int(actor.samples),
                                       exposure=float(actor.exposure), bloom=float(actor.bloom))

    def anchors(self, t: float) -> dict[str, Any]:
        cam = self.camera(t)
        x, y, z = cam["axes"] @ (np.array([-self.land.ring_km, 0.0, 0.0]) - cam["pos"])
        z = max(-z, 0.05 * RADIUS_KM)
        return {"Saturn": {"u": round(0.5 * self.w + cam["f"] * x / z, 3), "v": round(0.5 * self.h - cam["f"] * y / z, 3), "z_cam": round(z, 3),
                           "r_px": round(cam["f"] * RADIUS_KM / z, 3), "in_frame": True, "label_alpha": 0.0}}


def check(spec: Any, actor: Any, height_km: np.ndarray) -> tuple[list[str], dict[str, Any]]:
    """Starts far away, really goes in among the ice, never turns back up on the way, and stays in its cleared lane."""
    track, errors = camera_track(spec, actor), []
    z = track[:, 2]
    inside = np.abs(z) < HALF_THICK_KM
    if z[0] < 20_000:
        errors.append("the flight must start at least 20,000 km above the rings")
    if inside.sum() < 5 * float(spec.fps):
        errors.append(f"only {inside.sum() / float(spec.fps):.1f} s inside the rings, need 5")
    first = int(np.argmax(inside)) if inside.any() else len(z)
    if (np.diff(z[:first]) > 0).any():
        errors.append("the camera climbs again on the way down")
    lane = RingFlightRenderer(SimpleNamespace(t=np.array([0.0, float(spec.duration_sec)]), values=lambda t: _at(track, t * float(spec.fps))), tuple(actor.sun), 16, 16, samples=1).way
    worst = 0.0
    for p in track[inside] * 1000.0:
        a, b = lane[:-1], np.diff(lane, axis=0)
        k = np.clip(((p - a) * b).sum(1) / np.maximum((b * b).sum(1), 1e-9), 0, 1)
        worst = max(worst, float(np.linalg.norm(p - a - k[:, None] * b, axis=1).min()))
    if worst > 0.5:
        errors.append(f"the camera leaves the lane kept free of ice by {worst:.1f} m")
    if len(height_km) != len(track) or np.abs(height_km - np.maximum(z, 0)).max() > 1e-6:
        errors.append("the counter does not match the camera")
    return errors, {"inside_sec": round(float(inside.sum()) / float(spec.fps), 1), "lane_error_m": round(worst, 3)}


def _at(track: np.ndarray, i: float) -> np.ndarray:
    n = np.arange(len(track))
    return np.array([np.interp(i, n, track[:, k]) for k in range(3)])
