"""Scenes built only from a film's spec, for the kit_scene actor.

A kit scene places ready-made bodies (stars, planets, black holes), lets them
orbit or drift, and can lay the curved grid or a galaxy behind them. No new
code is needed: every look comes from a film that was already approved.
See VISUAL-KIT.md for the parts and films/starter-kit-scene for an example.
"""
from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from sim_core import rippling_galaxy as rg
from sim_core import solar_paths as sp
from sim_core.zoom_ladder import EARTH_RADIUS_KM

STARS = {"sun": "Sun", "white_dwarf": "Sirius B", "red_giant": "Arcturus"}
PLANETS = ("mercury", "venus", "earth", "mars", "jupiter", "saturn", "uranus", "neptune")
MOONS = ("moon", "io", "europa", "ganymede", "callisto", "enceladus", "titan")
LOOKS = (*STARS, *PLANETS, *MOONS, "black_hole", "point", "voyager")
MAX_SWING_DEG_SEC, MAX_ELEV_DEG = 12.0, 60.0  # as for every film's camera
CONTACT = 0.8  # a resting ball touches its dent at this share of its radius
FAR_FINAL_SEC = 3.0
MIN_LOOK_PX = 24.0


def kind(body: Any) -> str:
    if body.look in PLANETS or body.look in MOONS:
        return "planet"
    return {"sun": "star"}.get(body.look, body.look)


def by_name(actor: Any) -> dict[str, Any]:
    return {b.name.lower(): b for b in actor.bodies}


def orbit_offset(t, radius, period, phase, tilt, ecc=0.0, near=0.0, turn=0.0, way=1.0):
    """Place on an oval orbit, solved from Kepler's equation. Shape (..., 3).

    ``phase`` is the angle at t = 0 for a circle; every input may be an array.
    """
    mean = phase - near + way * 2.0 * math.pi * np.asarray(t, dtype=np.float64) / period
    e = np.asarray(ecc, dtype=np.float64)
    if np.any(e > 0.0):
        mean = np.mod(mean + math.pi, 2.0 * math.pi) - math.pi
        x = mean + 0.85 * e * np.sign(np.sin(mean))
        for _ in range(12):
            x = x - (x - e * np.sin(x) - mean) / (1.0 - e * np.cos(x))
        true = 2.0 * np.arctan2(np.sqrt(1.0 + e) * np.sin(0.5 * x),
                                np.sqrt(1.0 - e) * np.cos(0.5 * x))
        r = radius * (1.0 - e * np.cos(x))
    else:
        true, r = mean, radius
    a = true + near
    px, py = r * np.cos(a), r * np.sin(a) * np.cos(tilt)
    return np.stack([px * np.cos(turn) - py * np.sin(turn),
                     px * np.sin(turn) + py * np.cos(turn),
                     r * np.sin(a) * np.sin(tilt)], axis=-1)


@lru_cache(maxsize=1)
def moon_table() -> dict[str, Any]:
    path = Path(__file__).resolve().parent.parent / "data" / "saturn_moons_pinned.json"
    return json.loads(path.read_text())


def real_orbits(actor: Any, around: str, pick: Any) -> dict[str, np.ndarray]:
    """NASA/JPL orbits of the picked moons in scene units and days."""
    home = by_name(actor)[around.lower()]
    unit = home.radius / home.real_radius_km
    rows = [m for m in moon_table()["moons"] if pick(m)]
    col = {k: np.array([m[k] for m in rows]) for k in
           ("a_km", "e", "incl", "node", "peri", "mean", "days")}
    near = np.radians(col["peri"])
    return {"radius": col["a_km"] * unit, "period": col["days"],
            "phase": np.radians(col["mean"]) + near, "tilt": np.radians(col["incl"]),
            "ecc": col["e"], "near": near, "turn": np.radians(col["node"]),
            "way": np.ones(len(rows))}


INNER_KM = 5.0e6  # Iapetus, the last moon of the inner family, is at 3.6 million km
GROUPS = {"inner": lambda m: m["a_km"] < INNER_KM,
          "forward": lambda m: m["a_km"] >= INNER_KM and m["incl"] < 90.0,
          "backward": lambda m: m["incl"] > 90.0}


def real_orbit(actor: Any, b: Any) -> dict[str, float]:
    got = real_orbits(actor, b.orbit.around,
                      lambda m: m["name"].lower() == b.orbit.real.lower())
    if not len(got["radius"]):
        raise ValueError(f"{b.orbit.real} is not in the table of Saturn's moons")
    return {k: float(v[0]) for k, v in got.items()}


@lru_cache(maxsize=8)
def _clock(keys: tuple) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    from scipy.interpolate import PchipInterpolator

    k = np.array(keys, dtype=np.float64)
    at = np.linspace(-5.0, 200.0, 41001)
    rate = np.exp(PchipInterpolator(k[:, 0], np.log(k[:, 1]))(
        np.clip(at, k[0, 0], k[-1, 0])))
    days = np.concatenate([[0.0], np.cumsum(0.5 * (rate[1:] + rate[:-1]) * np.diff(at))])
    return at, days - np.interp(0.0, at, days), rate


def days(actor: Any, t: Any) -> Any:
    """Days that have passed at film time ``t``."""
    at, day, _rate = _clock(tuple(map(tuple, actor.clock)))
    return np.interp(t, at, day)


def blur(actor: Any, t: float, period: Any, fps: float) -> Any:
    """0 to 1: how far a moon is too quick for the eye and becomes an even ring."""
    at, _day, rate = _clock(tuple(map(tuple, actor.clock)))
    return np.clip((np.interp(t, at, rate) / fps / period - 0.05) / 0.05, 0.0, 1.0)


def on_day(actor: Any, b: Any, day: Any) -> np.ndarray:
    home = by_name(actor)[b.orbit.around.lower()]
    return np.asarray(home.at) + orbit_offset(day, **real_orbit(actor, b))


def swarm_orbits(s: Any, actor: Any = None) -> dict[str, np.ndarray]:
    """Orbits of a swarm: real ones, or made up inside its ranges from its seed."""
    if s.real:
        return real_orbits(actor, s.around, GROUPS[s.real])
    rng = np.random.default_rng(s.seed)
    n = s.count
    radius = np.exp(rng.uniform(math.log(s.radius[0]), math.log(s.radius[1]), n))
    return {"radius": radius,
            # Kepler's third law: further out, slower.
            "period": s.period_sec * (radius / s.radius[0]) ** 1.5,
            "phase": rng.uniform(0.0, 2.0 * math.pi, n),
            "tilt": np.radians(rng.uniform(*s.tilt_deg, n)),
            "ecc": rng.uniform(*s.eccentricity, n),
            "near": rng.uniform(0.0, 2.0 * math.pi, n),
            "turn": rng.uniform(0.0, 2.0 * math.pi, n),
            "way": np.where(rng.random(n) < s.backward_share, -1.0, 1.0)}


def swarm_paths(actor: Any, s: Any, orbits: dict[str, np.ndarray], times: np.ndarray
                ) -> np.ndarray:
    """Places of every member at every time, shape (members, times, 3)."""
    ring = orbit_offset(np.atleast_2d(times), **{k: v[:, None] for k, v in orbits.items()})
    if s.real:  # times are days, one row per moon, and the planet stands still
        return ring + np.asarray(by_name(actor)[s.around.lower()].at)
    return ring + flat_position(actor, by_name(actor)[s.around.lower()], times)[None]


def axis(body: Any) -> np.ndarray | None:
    """Where a planet's north points: the same angles as an orbit's tilt and turn."""
    if body.axis_deg is None:
        return None
    tilt, turn = (math.radians(v) for v in body.axis_deg)
    return np.array([math.sin(tilt) * math.sin(turn), -math.sin(tilt) * math.cos(turn),
                     math.cos(tilt)])


def flat_position(actor: Any, body: Any, t) -> np.ndarray:
    """Place at film second ``t`` before the grid lowers it. Shape (..., 3)."""
    t = np.asarray(t, dtype=np.float64)
    o = body.orbit
    if body.rides:
        return rg.ride(actor.galaxy, *body.rides, t)
    if body.path:
        return actor.units_per_au * sp.place_au(body.path, sp.year_at(actor.dates, t))
    if body.sky:
        ly, lon, lat = body.sky
        return np.broadcast_to(actor.units_per_au * ly * sp.LIGHT_YEAR_AU
                               * sp.direction(lon, lat), (*t.shape, 3)).copy()
    if o is None:
        return np.asarray(body.at) + t[..., None] * np.asarray(body.drift)
    if o.real:
        return on_day(actor, body, days(actor, t))
    ring = orbit_offset(t, o.radius, o.period_sec, math.radians(o.phase_deg),
                        math.radians(o.tilt_deg), o.eccentricity, math.radians(o.near_deg),
                        math.radians(o.turn_deg), -1.0 if o.backward else 1.0)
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


def drawn_px(b: Any, r_px: Any, width: int, t: float = 0.0) -> Any:
    """Radius on screen, never under the body's own smallest size."""
    if b.show_px:
        return craft_px(tuple(map(tuple, b.show_px)), t) * width / 1080.0
    return np.maximum(r_px, b.min_px * width / 1080.0)


@lru_cache(maxsize=8)
def _px_curve(keys: tuple):
    from scipy.interpolate import PchipInterpolator

    return PchipInterpolator([k[0] for k in keys], [k[1] for k in keys])


def craft_px(keys: tuple, t: float) -> float:
    if len(keys) == 1:
        return keys[0][1]
    return float(_px_curve(keys)(min(max(t, keys[0][0]), keys[-1][0])))


def pierced(actor: Any, s: Any) -> tuple[float, np.ndarray] | None:
    """(film second, direction) at which a body's path breaks through a shell."""
    b = by_name(actor)[s.pierced_by.lower()]
    t = np.linspace(actor.dates[0][0], actor.dates[-1][0], 6001)
    p = flat_position(actor, b, t) - flat_position(actor, by_name(actor)[s.around.lower()], t)
    out = np.linalg.norm(p, axis=1) >= s.radius[1] * actor.units_per_au
    if out[0] or not out.any():
        return None
    i = int(out.argmax())
    return float(t[i]), p[i] / np.linalg.norm(p[i])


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


def spans(split: Any, t: float) -> tuple[tuple[float, float], tuple[float, float]]:
    """Top and bottom edge of the first and second picture, as shares of the height."""
    def ease(a: float) -> float:
        q = min(max((t - a) / split.slide_sec, 0.0), 1.0)
        return q * q * (3.0 - 2.0 * q)

    first = 1.0 - 0.5 * ease(split.start_sec)
    if split.end_sec is not None:
        back = 0.5 * ease(split.end_sec - split.slide_sec)
        first += back if split.then == "first" else -back
    if split.put == "bottom":
        return (0.0, first), (first, 1.0)
    return (1.0 - first, 1.0), (0.0, 1.0 - first)


def views(spec: Any, actor: Any) -> list[tuple[Any, Any, Any]]:
    """[(spec, actor, edges at a time)] for each picture in the film."""
    s = actor.split
    if s is None:
        return [(spec, actor, lambda t: (0.0, 1.0))]
    other = actor.second()
    cam = spec.camera.model_copy(update={"keyframes": list(s.keyframes)})
    return [(spec, actor, lambda t: spans(s, t)[0]),
            (spec.model_copy(update={"camera": cam, "actors": [other]}), other,
             lambda t: spans(s, t)[1])]


def bake_kit(spec: Any, actor: Any) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Tracks and facts of the film. A second picture only adds what the first lacks."""
    track, truth = bake_view(spec, actor)
    for s, a, _edges in views(spec, actor)[1:]:
        more, facts = bake_view(s, a)
        for k, v in more.items():
            track.setdefault(k, v)
        for k, v in facts.items():
            truth.setdefault(k, v)
        truth["kit_sources"] = {**facts["kit_sources"], **truth["kit_sources"]}
    return track, truth


def bake_view(spec: Any, actor: Any) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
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
    if actor.dates:
        track["year"] = np.floor(sp.year_at(actor.dates, np.arange(n) / fps))
        end = actor.dates[-1][1]
        truth["kit_last_date"] = end
        for b in actor.bodies:
            if b.path:
                at = sp.place_au(b.path, end)
                earth = float(np.linalg.norm(at - sp.place_au("Earth", end)))
                truth.update({f"kit_{key(b.name)}_sun_au": float(np.linalg.norm(at)),
                              f"kit_{key(b.name)}_earth_light_days": earth / sp.LIGHT_DAY_AU,
                              f"kit_{key(b.name)}_kms": sp.speed_kms(b.path, end)})
            if b.sky:
                truth[f"kit_{key(b.name)}_light_years"] = b.sky[0]
                truth[f"kit_{key(b.name)}_au"] = b.sky[0] * sp.LIGHT_YEAR_AU
        for s in actor.shells:
            if s.pierced_by and pierced(actor, s):
                truth[f"kit_{key(s.name)}_pierced_year"] = float(
                    sp.year_at(actor.dates, pierced(actor, s)[0]))
        truth["kit_sources"]["real places"] = sp.table()["source"]
    if actor.galaxy:
        track["elapsed_myr"] = np.arange(n) / fps * actor.galaxy.myr_per_sec
        truth.update(rg.truth(actor.galaxy))
        truth["kit_sources"].update(rg.SOURCES)
    if actor.clock:
        track["elapsed_days"] = days(actor, np.arange(n) / fps)
        track["day"] = np.floor(track["elapsed_days"]) + 1.0  # the first day is day 1
        track["elapsed_years"] = track["elapsed_days"] / 365.25
        table = moon_table()
        moons = table["moons"]
        truth["kit_moons_confirmed"] = table["confirmed_total"]
        truth["kit_moons_with_orbits"] = len(moons)
        for k, pick in GROUPS.items():
            truth[f"kit_moons_{k}"] = sum(map(pick, moons))
        truth["kit_sources"]["moon orbits"] = table["source"]
        truth["kit_sources"]["moon count"] = table["confirmed_source"]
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
    if actor.split:
        one, two = disclosure(actor.model_copy(update={"split": None})), disclosure(actor.second())
        if one == two:
            return one
        names = [v or d for v, d in zip(actor.split.labels, ("First picture", "Second picture"))]
        return f"{names[0]}: {one} {names[1]}: {two}"
    out = ["Sizes are to scale with each other; distances are not." if true_sizes(actor)
           else "Not to scale: sizes and distances are changed so everything can be seen."]
    if actor.clock:
        out = ["Distances are to scale. Moons and the far-off planet are drawn as dots larger "
               "than life. Orbits are NASA/JPL's average ones from their positions in 2000, so "
               "this is not a sky map for a date; slow changes are left out. Time speeds up "
               "during the film, and moons too quick to follow are drawn as rings. The planet's "
               "spin and the brightness of the lines are not real."]
    if actor.galaxy:
        g = actor.galaxy
        out = ["The Sun and other bodies are hugely enlarged; the galaxy's width is to scale."]
        if g.height_gain > 1.0:
            out.append(f"Heights in the galaxy are exaggerated {g.height_gain:g} times.")
        out.append("The warp follows a fit to measured stars. The wave is measured only on our "
                   "side of the galaxy; its length, speed and the rest of its path are assumed. "
                   "Spiral arms, colours and guide lines are illustrative, and the arms turn as "
                   "one piece.")
    if actor.dates:
        out = ["Distances, directions and dates are real, from NASA/JPL Horizons; before 1981 "
               "Voyager's path there is a rough one. Bodies and the spacecraft are drawn hugely "
               "enlarged, and time changes speed during the film."]
    for s in actor.shells:
        out.append(f"{s.name}: an illustrative picture. " + (
            "Its true shape is debated." if s.look == "glow"
            else "Nobody has seen it directly, and its size is uncertain."))
    for s in actor.swarms:
        if s.real:
            continue
        out.append(f"{s.name}: {s.count} small bodies on made-up orbits, not real objects.")
    if any(b.look in ("europa", "callisto") for b in actor.bodies):
        out.append("Small unmapped areas on Europa and Callisto are filled in smoothly.")
    if actor.belts:
        out.append("The belts are illustrative: far more crowded and brighter than real ones.")
    if any(b.ahead_sec for b in actor.bodies):
        out.append("Dashed lines show the path still to come in this simplified model.")
    if any(b.orbit and not b.orbit.real or any(b.drift) for b in actor.bodies):
        out.append("Orbits and motion are simplified and their speeds are not to scale.")
    if actor.grid:
        out.append("The grid is a picture of gravity, not a real surface.")
    if any(b.look == "black_hole" for b in actor.bodies):
        out.append(f"Black hole spin {actor.spin_a_star:g} is an assumed model value.")
    if actor.backdrop == "galaxy":
        out.append("The galaxy behind is an illustrative model.")
    if actor.backdrop == "milky_way":
        out.append("The Milky Way band behind is illustrative and brighter than life.")
    return " ".join(out)


def core_seen(q, f: float, width: int, height: int) -> bool:
    """Whether the scene's middle, the centre of a galaxy, is in the picture."""
    return bool(q[2] < -0.3 and abs(f * q[0] / q[2]) < width / 2
                and abs(f * q[1] / q[2]) < height / 2)


def screen_track(spec: Any, actor: Any, width: int, height: int,
                 edges: Any = None) -> dict[str, np.ndarray]:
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
        top, bottom = edges(t) if edges else (0.0, 1.0)
        rows.append((0.5 * width + f * q[:, 0] / safe,
                     0.5 * (top + bottom) * height - f * q[:, 1] / safe, z,
                     np.array([drawn_px(b, r, width, t) for b, r in
                               zip(actor.bodies, f * radii / safe)]), np.linalg.norm(p - np.asarray(pos), axis=1) / radii,
                     np.asarray(pos), core_seen(-np.asarray(pos) @ np.stack([right, up, back]).T,
                                                f, width, (bottom - top) * height),
                     top * height, bottom * height))
    return dict(zip(("x", "y", "z", "r_px", "clear", "cam", "core", "top", "bottom"), map(np.stack, zip(*rows))))


def second_camera_problems(keys: Any) -> list[str]:
    """The limits every film's camera keeps, measured the same way, for a second camera."""
    out = []
    for a, b in zip(keys, keys[1:]):
        if b.t_sec <= a.t_sec:
            out.append(f"the second camera's keyframes must rise in time ({b.t_sec:g} s)")
            continue
        swing = math.hypot(b.azim_deg - a.azim_deg, b.elev_deg - a.elev_deg,
                           b.roll_deg - a.roll_deg) / (b.t_sec - a.t_sec)
        if swing > MAX_SWING_DEG_SEC:
            out.append(f"the second camera swings {swing:.0f} degrees a second from "
                       f"{a.t_sec:g} s (limit {MAX_SWING_DEG_SEC:g}): slow it down")
    high = max(k.elev_deg for k in keys)
    if high > MAX_ELEV_DEG:
        out.append(f"the second camera climbs to {high:.0f} degrees "
                   f"(limit {MAX_ELEV_DEG:g}): lower elev_deg")
    return out


def check_scene(spec: Any, width: int, height: int) -> tuple[list[str], dict[str, Any]]:
    """Problems a viewer would notice, each with the fix in plain words."""
    from sim_core.kit_tags import plan, problems

    whole = next(a for a in spec.actors if a.kind == "kit_scene")
    fps, last = float(spec.fps), int(FAR_FINAL_SEC * float(spec.fps))
    errors, best, minor, tags, closest = [], {}, {}, {}, []
    hero = str(getattr(spec.packaging, "hero_object", "") or "").lower()
    known, kept = [], False
    pictures = views(spec, whole)
    for k, (vs, actor, edges) in enumerate(pictures):
        where = "" if len(pictures) == 1 else (" in the first picture", " in the second picture")[k]
        tr = screen_track(vs, actor, width, height, edges)
        x, y = tr["x"], tr["y"]
        top, bottom = tr["top"][:, None], tr["bottom"][:, None]
        on = tr["bottom"] - tr["top"] > 0.02
        inside = (tr["z"] > 0.3) & (x > 0) & (x < width) & (y > top) & (y < bottom) & on[:, None]
        for i, b in enumerate(actor.bodies):
            size = tr["r_px"][:, i] * (2.6 if b.look == "black_hole" else 1.0)
            best[b.name] = max(best.get(b.name, 0.0), round(
                float(np.where(inside[:, i], size, 0.0).max()), 1))
            minor[b.name] = minor.get(b.name, False) or b.minor
            near = np.where(on, tr["clear"][:, i], np.inf)
            closest.append(float(near.min()))
            if near.min() < 1.5:
                errors.append(f"camera comes within {near.min():.2f} radii of {b.name} at "
                              f"{near.argmin() / fps:.1f} s{where} (need 1.5): raise dist there")
        names = [b.name.lower() for b in actor.bodies] + ["milky way"] * bool(actor.galaxy)
        known += [n for n in names if n not in known]
        if hero in names:
            i = names.index(hero)
            kept |= bool((inside[:, i] if i < len(actor.bodies) else tr["core"] & on)[-last:].all())
        real = [b for b in actor.bodies if b.real_radius_km]
        for a in real:
            for b in real:
                if a.real_radius_km > b.real_radius_km and a.radius < b.radius:
                    errors.append(f"{a.name} is really wider than {b.name} but is drawn smaller")
        if actor.grid:
            over = np.array([c[2] - sheet_height(well_table(actor, i / fps), c[0], c[1])
                             if on[i] else np.inf for i, c in enumerate(tr["cam"])])
            if over.min() < 1.2:
                errors.append(f"camera skims the grid at {over.argmin() / fps:.1f} s{where}: "
                              "raise elev_deg")
        if actor.galaxy and actor.galaxy.height_gain > 1.0:
            shown = " ".join([str(getattr(spec.hook_opening, "question", "")), *(
                str(b.text) for b in (spec.hud.minimal_beats or []))]).lower()
            if "exaggerated" not in shown:
                errors.append("the galaxy's heights are drawn taller than life: add a caption "
                              "that says \"Height exaggerated\"")
        tags.update({n + where: v for n, v in plan(spec, actor, tr, width, height).items()})
    if whole.split:
        errors += second_camera_problems(whole.split.keyframes)
    need = MIN_LOOK_PX * width / 1080.0
    for name, size in best.items():
        if size < need and not minor[name]:
            errors.append(f"{name} never gets a close look (largest radius {size} px, "
                          f"need {need:.0f}): aim a keyframe at it, or set minor: true")
    if hero not in known:
        errors.append(f"packaging.hero_object must be one of the bodies: {', '.join(known)}")
    elif not kept:
        errors.append(f"{hero} must stay in frame for the last {FAR_FINAL_SEC:g} s")
    errors += problems(whole, tags, fps, int(spec.hud.max_callouts))
    return list(dict.fromkeys(errors)), {
        "largest_radius_px": best,
        "tags": {k: {"side": v["side"], "shown_sec": round(
            float((v["alpha"] > 0.5).sum() / fps), 1)} for k, v in tags.items()},
        "closest_pass_radii": round(min(closest), 2)}
