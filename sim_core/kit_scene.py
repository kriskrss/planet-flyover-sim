"""Scenes built only from a film's spec, for the kit_scene actor.

A kit scene places ready-made bodies (stars, planets, black holes), lets them
orbit or drift, and can lay the curved grid or a galaxy behind them. No new
code is needed: every look comes from a film that was already approved.
See VISUAL-KIT.md for the parts and films/starter-kit-scene for an example.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from sim_core.zoom_ladder import EARTH_RADIUS_KM

STARS = {"sun": "Sun", "white_dwarf": "Sirius B", "red_giant": "Arcturus"}
PLANETS = ("mercury", "venus", "earth", "mars", "jupiter", "saturn", "uranus", "neptune")
LOOKS = (*STARS, *PLANETS, "black_hole")
CONTACT = 0.8  # a resting ball touches its dent at this share of its radius
FAR_FINAL_SEC = 3.0
MIN_LOOK_PX = 24.0


def kind(body: Any) -> str:
    if body.look in PLANETS:
        return "planet"
    return {"sun": "star"}.get(body.look, body.look)


def by_name(actor: Any) -> dict[str, Any]:
    return {b.name.lower(): b for b in actor.bodies}


def flat_position(actor: Any, body: Any, t) -> np.ndarray:
    """Place at film second ``t`` before the grid lowers it. Shape (..., 3)."""
    t = np.asarray(t, dtype=np.float64)
    o = body.orbit
    if o is None:
        return np.asarray(body.at) + t[..., None] * np.asarray(body.drift)
    a = math.radians(o.phase_deg) + 2.0 * math.pi * t / o.period_sec
    tilt = math.radians(o.tilt_deg)
    ring = o.radius * np.stack([np.cos(a), np.sin(a) * math.cos(tilt),
                                np.sin(a) * math.sin(tilt)], axis=-1)
    return flat_position(actor, by_name(actor)[o.around.lower()], t) + ring


def well_table(actor: Any, t: float) -> np.ndarray:
    """Per body: x, y, contact radius, depth, reach, ball radius, is hole."""
    rows = []
    for b in actor.bodies:
        x, y, _z = flat_position(actor, b, t)
        hole = b.look == "black_hole"
        rc = b.radius if hole else CONTACT * b.radius
        rows.append((x, y, rc, b.well_depth, 7.0 * rc + 5.0, b.radius, float(hole)))
    return np.array(rows, dtype=np.float64)


def sheet_height(table: np.ndarray, x, y, skip: int | None = None) -> np.ndarray:
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    z = np.zeros(np.broadcast(x, y).shape)
    for i, (bx, by, rc, depth, reach, _r, _hole) in enumerate(table):
        if i != skip:
            rho = np.hypot(x - bx, y - by)
            z = z - depth * rc / np.maximum(rho, rc) * np.exp(-(rho / reach) ** 2)
    return z


def positions(actor: Any, t: float) -> np.ndarray:
    """Centre of every body. With the grid on, each rests in its own dent."""
    if not actor.grid:
        return np.array([flat_position(actor, b, t) for b in actor.bodies])
    table, out = well_table(actor, t), []
    for i, (bx, by, rc, depth, reach, r, hole) in enumerate(table):
        z = float(sheet_height(table, bx, by, skip=i))
        z += -0.35 * r if hole else (
            r * math.sqrt(1.0 - CONTACT ** 2) - depth * math.exp(-(rc / reach) ** 2))
        out.append((bx, by, z))
    return np.array(out)


def camera_lookup(actor: Any):
    """Target finder for the camera rig: body names and named points."""
    index = {b.name.lower(): i for i, b in enumerate(actor.bodies)}
    points = {k.lower(): np.asarray(v, dtype=np.float64) for k, v in actor.points.items()}

    def where(name: str, t: float = 0.0) -> np.ndarray:
        low = name.strip().lower()
        if low in index:
            return positions(actor, t)[index[low]]
        if low in points:
            return points[low]
        raise ValueError(f"unknown camera target {name!r}; use a body or a named point: "
                         + ", ".join([*index, *points]))
    return where


def rig_for(spec: Any, width: int, height: int) -> Any:
    from blender_kit.camera_rigs import ContinuousOrbitRig

    return ContinuousOrbitRig.from_spec_camera(spec.camera, width=width, height=height)


def focus_track(spec: Any, actor: Any) -> np.ndarray:
    """Index of the body the camera is on in each frame, by nearest keyframe."""
    names = [b.name.lower() for b in actor.bodies]
    keys = [(float(k.t_sec), names.index(str(k.target).lower()))
            for k in spec.camera.keyframes if str(k.target).lower() in names]
    n = int(round(float(spec.duration_sec) * float(spec.fps)))
    if not keys:
        return np.zeros(n, dtype=int)
    kt, ki = np.array([k[0] for k in keys]), np.array([k[1] for k in keys])
    return ki[np.searchsorted(0.5 * (kt[1:] + kt[:-1]), np.arange(n) / float(spec.fps))]


def key(name: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in name.lower()).strip("_")


def bake_kit(spec: Any, actor: Any) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    fps = float(spec.fps)
    n = int(round(float(spec.duration_sec) * fps))
    track = {"names": np.asarray([b.name for b in actor.bodies]),
             "positions": np.stack([positions(actor, i / fps) for i in range(n)]),
             "radii": np.array([b.radius for b in actor.bodies])}
    truth: dict[str, Any] = {"kit_sources": {b.name: b.source for b in actor.bodies if b.source}}
    for b in actor.bodies:
        if b.real_radius_km:
            truth[f"kit_{key(b.name)}_width_earths"] = b.real_radius_km / EARTH_RADIUS_KM
        if b.real_mass_suns:
            truth[f"kit_{key(b.name)}_mass_suns"] = b.real_mass_suns
    for a in actor.bodies:
        for b in actor.bodies:
            if a is not b and a.real_radius_km and b.real_radius_km:
                truth[f"kit_{key(a.name)}_per_{key(b.name)}_width"] = (
                    a.real_radius_km / b.real_radius_km)
    if all(b.real_radius_km for b in actor.bodies):
        # The counter holds each width and rolls over in half a second.
        logs = np.log([2.0 * b.real_radius_km for b in actor.bodies])
        k = np.hanning(int(0.5 * fps) | 1)
        pad = len(k) // 2
        track["width_km"] = np.exp(np.convolve(np.pad(
            logs[focus_track(spec, actor)], pad, mode="edge"), k / k.sum(), mode="valid"))
    return track, truth


def true_sizes(actor: Any) -> bool:
    """Every body drawn at one shared scale (within 1%)."""
    if not all(b.real_radius_km for b in actor.bodies):
        return False
    q = np.array([b.radius / b.real_radius_km for b in actor.bodies])
    return bool(q.max() / q.min() < 1.01)


def disclosure(actor: Any) -> str:
    out = ["Sizes are to scale with each other; distances are not." if true_sizes(actor)
           else "Not to scale: sizes and distances are changed so everything can be seen."]
    if any(b.orbit or any(b.drift) for b in actor.bodies):
        out.append("Orbits and motion are simplified and their speeds are not to scale.")
    if actor.grid:
        out.append("The grid is a picture of gravity, not a real surface.")
    if any(b.look == "black_hole" for b in actor.bodies):
        out.append(f"Black hole spin {actor.spin_a_star:g} is an assumed model value.")
    if actor.backdrop == "galaxy":
        out.append("The galaxy behind is an illustrative model.")
    return " ".join(out)


def screen_track(spec: Any, actor: Any, width: int, height: int) -> dict[str, np.ndarray]:
    """Pixel x, y, depth, radius of every body, and the camera, in every frame."""
    rig, where, fps = rig_for(spec, width, height), camera_lookup(actor), float(spec.fps)
    radii = np.array([b.radius for b in actor.bodies])
    rows = []
    for i in range(int(round(float(spec.duration_sec) * fps))):
        t = i / fps
        pos, _aim, right, up, back = rig.evaluate_full(t, where)
        p = positions(actor, t)
        q = (p - np.asarray(pos)) @ np.stack([right, up, back]).T
        z = -q[:, 2]
        f = 0.5 * width / math.tan(math.radians(rig.evaluate_fov_x_deg(t)) * 0.5)
        safe = np.where(z > 1e-3, z, 1e-3)
        rows.append((0.5 * width + f * q[:, 0] / safe, 0.5 * height - f * q[:, 1] / safe, z,
                     f * radii / safe, np.linalg.norm(p - np.asarray(pos), axis=1) / radii,
                     np.asarray(pos)))
    return dict(zip(("x", "y", "z", "r_px", "clear", "cam"), map(np.stack, zip(*rows))))


def check_scene(spec: Any, width: int, height: int) -> tuple[list[str], dict[str, Any]]:
    """Problems a viewer would notice, each with the fix in plain words."""
    actor = next(a for a in spec.actors if a.kind == "kit_scene")
    tr, fps, errors, best = screen_track(spec, actor, width, height), float(spec.fps), [], {}
    x, y = tr["x"], tr["y"]
    inside = (tr["z"] > 0.3) & (x > 0) & (x < width) & (y > 0) & (y < height)
    need = MIN_LOOK_PX * width / 1080.0
    for i, b in enumerate(actor.bodies):
        size = tr["r_px"][:, i] * (2.6 if b.look == "black_hole" else 1.0)
        best[b.name] = round(float(np.where(inside[:, i], size, 0.0).max()), 1)
        if best[b.name] < need and not b.minor:
            errors.append(f"{b.name} never gets a close look (largest radius {best[b.name]} px, "
                          f"need {need:.0f}): aim a keyframe at it, or set minor: true")
        near = tr["clear"][:, i]
        if near.min() < 1.5:
            errors.append(f"camera comes within {near.min():.2f} radii of {b.name} at "
                          f"{near.argmin() / fps:.1f} s (need 1.5): raise dist there")
    hero = str(getattr(spec.packaging, "hero_object", "") or "").lower()
    names = [b.name.lower() for b in actor.bodies]
    if hero not in names:
        errors.append(f"packaging.hero_object must be one of the bodies: {', '.join(names)}")
    elif not inside[-int(FAR_FINAL_SEC * fps):, names.index(hero)].all():
        errors.append(f"{hero} must stay in frame for the last {FAR_FINAL_SEC:g} s")
    real = [b for b in actor.bodies if b.real_radius_km]
    for a in real:
        for b in real:
            if a.real_radius_km > b.real_radius_km and a.radius < b.radius:
                errors.append(f"{a.name} is really wider than {b.name} but is drawn smaller")
    if actor.grid:
        over = np.array([c[2] - sheet_height(well_table(actor, i / fps), c[0], c[1])
                         for i, c in enumerate(tr["cam"])])
        if over.min() < 1.2:
            errors.append(f"camera skims the grid at {over.argmin() / fps:.1f} s: raise elev_deg")
    return errors, {"largest_radius_px": best,
                    "closest_pass_radii": round(float(tr["clear"].min()), 2)}
