"""A ground flight as a normal film: text, counter, gates and all.

The camera follows ``Guide``, an unseen point that glides along the actor's ``guide`` keys
(second, east, north, up in km from the site). Camera keyframes say how far from it and
from which side, so the usual camera checks see the real flight.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from blender_kit.camera_rigs import ContinuousOrbitRig
from sim_core import carve
from sim_core.ground_flight_render import WORLDS, Flight, GroundFlightRenderer

EVEREST_KM = 8.85     # above the sea; Nepal and China, 2020


def guide(actor: Any) -> Flight:
    return Flight([[*k, 0.0, 0.0, 0.0, 0.0] for k in actor.guide], actor.anchor, near_km=getattr(actor, "near_km", 3.0))


def lookup(actor: Any):
    path = guide(actor)
    return lambda _name, t=0.0: path.values(t)[:3]


def height_over_datum(p: np.ndarray, radius: float) -> float:
    return math.hypot(math.hypot(p[0], p[1]), p[2] + radius) - radius


def measured(actor: Any) -> dict[str, float]:
    """Rim and floor of the place we fly through, in real km, straight from the map."""
    world = WORLDS[actor.world]
    with np.load(carve.GROUND / f"{world['site']}.npz") as z:
        h, full = z["inner_height"].astype(float) / 1000.0, float(z["inner_km"])
    side, (cx, cy) = world["near"]["side_km"], world["near"]["centre"]
    v = ((np.arange(h.shape[0]) + 0.5) / h.shape[0] - 0.5) * full
    part = h[np.ix_(np.abs(v - cy) < side / 2, np.abs(v - cx) < side / 2)]
    hist, edge = np.histogram(part[part > np.quantile(part, 0.5)], bins=60)
    rim = float(edge[int(np.argmax(hist))] + 0.5 * (edge[1] - edge[0]))     # the height most of the plain has
    return {"rim_km": rim, "floor_km": float(np.quantile(part, 0.02))}


def camera_track(spec: Any, actor: Any) -> np.ndarray:
    rig, find = ContinuousOrbitRig.from_spec_camera(spec.camera), lookup(actor)
    return np.array([rig.evaluate(i / float(spec.fps), find)[0]
                     for i in range(int(round(float(spec.duration_sec) * float(spec.fps))))])


def bake_ground(spec: Any, actor: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    world, place, track = WORLDS[actor.world], measured(actor), camera_track(spec, actor)
    up = np.array([height_over_datum(p, world["radius"]) for p in track]) / float(world["taller"])
    find = lookup(actor)
    out = {"height_km": up, "below_rim_km": np.maximum(place["rim_km"] - up, 0.0),
           "guide": np.array([find("Guide", i / float(spec.fps)) for i in range(len(up))])}
    deep = place["rim_km"] - place["floor_km"]
    return out, {"ground_canyon_deep_km": round(deep, 2), "ground_everest_km": EVEREST_KM,
                 "ground_stretch": float(world["taller"]), "ground_lowest_km": round(float(out["below_rim_km"].max()), 2)}


class GroundFilmRenderer:
    def __init__(self, spec: Any, actor: Any, width: int, height: int) -> None:
        self.actor, self.w, self.h = actor, width, height
        self.duration = float(spec.duration_sec)
        self.rig = ContinuousOrbitRig.from_spec_camera(spec.camera, width=width, height=height)
        self.find = lookup(actor)
        self.land = GroundFlightRenderer(WORLDS[actor.world], tuple(actor.sun), width, height, samples=int(actor.samples),
                                         exposure=float(actor.exposure), bloom=float(actor.bloom))

    def camera(self, t: float) -> dict[str, Any]:
        t = min(max(t, 0.0), self.duration)
        pos, _aim, right, up, back = self.rig.evaluate_full(t, self.find)
        return {"pos": np.asarray(pos), "axes": np.stack([right, up, back]),
                "f": 0.5 * self.w / math.tan(math.radians(self.rig.evaluate_fov_x_deg(t)) * 0.5)}

    def frame(self, t: float, shutter_sec: float, seed: int, dither: float) -> np.ndarray:
        return self.land.frame(self.camera, t, shutter_sec, seed, dither)

    def anchors(self, t: float) -> dict[str, Any]:
        cam, radius = self.camera(t), self.land.world["radius"]
        d = np.array([0.0, 0.0, -radius]) - cam["pos"]
        x, y, z = cam["axes"] @ d
        far = math.sqrt(max(float(d @ d) - radius ** 2, 1.0))
        z = max(-z, 0.05 * radius)
        u, v = 0.5 * self.w + cam["f"] * x / z, 0.5 * self.h - cam["f"] * y / z
        return {"Ground": {"u": round(u, 3), "v": round(v, 3), "z_cam": round(z, 3), "r_px": round(cam["f"] * radius / far, 3),
                           "in_frame": True, "label_alpha": 0.0}}


def render_ground_film(spec: Any, actor: Any, frames: list[dict[str, Any]], out: Path, *,
                       width: int, height: int, fps: int, force: bool, renderer=GroundFilmRenderer) -> dict[str, Any]:
    t0 = time.perf_counter()
    r = renderer(spec, actor, width, height)
    folder = out / "frames_3d"
    folder.mkdir(parents=True, exist_ok=True)
    dither, anchors = min(float(spec.look.dither_amplitude_lsb), 1.5), []
    for i, fr in enumerate(frames):
        t, path = i / fps, folder / f"frame_{i:04d}.png"
        if force or not path.exists():
            Image.fromarray(r.frame(t, float(actor.shutter) / fps, i + 1, dither)).save(path, compress_level=1)
        anchors.append({"frame": i, "t_sec": t, "t_yr": float(fr.get("t_yr", 0.0)),
                        "rate_label": str(fr.get("rate_label", "")), "anchors": r.anchors(t)})
    (out / "screen_anchors.json").write_text(json.dumps({
        "width": width, "height": height, "fps": fps, "num_frames": len(frames), "frames": anchors}, indent=2) + "\n", encoding="utf-8")
    wall = time.perf_counter() - t0
    return {"renderer": actor.kind, "jobs": 1, "frames": len(frames),
            "wall_sec": round(wall, 4), "sec_per_frame": round(wall / max(1, len(frames)), 4)}
