"""A flight down to a gas world, the blue one with glass rain or the one with two suns, as a normal film. Works like ``ground_film``: the camera follows ``Guide``."""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from blender_kit.camera_rigs import ContinuousOrbitRig
from sim_core.ground_film import GroundFilmRenderer, camera_track, height_over_datum, lookup
from sim_core.storm_flight_render import LOOKS, SECOND_WIDE, WIND_KM_S, StormFlightRenderer, glass_at, suns_at

AWAY_LY = 64.5        # Gaia, 19.8 parsecs
DAY_C = 1000.0        # "over 1000 degrees Celsius" (ESA/Hubble 2013)


# Kepler-16 b: Doyle et al. 2011 (sizes, both orbits), NASA (distance).
TWO_SUNS = {"storm_away_ly": 245.0, "storm_stars_days": 41.08, "storm_year_days": 228.8}


def _suns(actor: Any, t: float):
    return suns_at(actor.sun_path or [(0.0, *actor.sun)], actor.second_sun, t)


def bake_storm(spec: Any, actor: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    track, find = camera_track(spec, actor), lookup(actor)
    n, fps = len(track), float(spec.fps)
    radius = LOOKS[actor.world]["radius"]
    truth = {"storm_wind_km_h": round(WIND_KM_S * 3600, 0), "storm_away_ly": AWAY_LY, "storm_day_c": DAY_C} if actor.world == "glass" else dict(TWO_SUNS)
    return {"height_km": np.array([height_over_datum(p, radius) for p in track]), "glass": np.array([glass_at(actor.glass, i / fps) for i in range(n)]),
            "guide": np.array([find("Guide", i / fps) for i in range(n)])}, {
        **truth, "storm_wide_earths": round(radius / 6371.0, 1)}


class StormFilmRenderer(GroundFilmRenderer):
    def __init__(self, spec: Any, actor: Any, width: int, height: int) -> None:
        self.actor, self.w, self.h, self.duration = actor, width, height, float(spec.duration_sec)
        self.rig = ContinuousOrbitRig.from_spec_camera(spec.camera, width=width, height=height)
        self.find = lookup(actor)
        self.land = StormFlightRenderer([list(k) for k in actor.sun_path] if actor.sun_path else tuple(actor.sun), width, height, samples=int(actor.samples), exposure=float(actor.exposure),
                                        bloom=float(actor.bloom), rain=[list(k) for k in actor.glass], look=actor.world,
                                        second=[list(k) for k in actor.second_sun] if actor.second_sun else None)

    def anchors(self, t: float) -> dict[str, Any]:
        return {"Planet": super().anchors(t)["Ground"]}


def check(spec: Any, actor: Any, shown_km: np.ndarray, glass: np.ndarray) -> tuple[list[str], dict[str, Any]]:
    """Starts where the whole planet shows, ends at the cloud tops, and no glass flies before the answer."""
    fps, errors = float(spec.fps), []
    radius = LOOKS[actor.world]["radius"]
    up = np.array([height_over_datum(p, radius) for p in camera_track(spec, actor)])
    if up[0] < 100_000:
        errors.append("the flight must start at least 100,000 km up, where the whole planet shows")
    if up.min() < 8.0:
        errors.append(f"the camera sinks to {up.min():.1f} km, into the thick of the clouds; stay above 8")
    if (up < 60).sum() < 8 * fps:
        errors.append(f"only {(up < 60).sum() / fps:.1f} s among the cloud tops, need 8")
    first = float(spec.hook_opening.reveal_u) * float(spec.duration_sec)
    if len(shown_km) != len(up) or np.abs(shown_km - up).max() > 1e-6:
        errors.append("the stored height does not match the camera")
    if actor.world == "two_suns":
        if glass.max() > 0:
            errors.append("glass does not fly on the world with two suns")
        apart = np.degrees([math.acos(min(float(a @ b), 1.0)) for a, b, _ in (_suns(actor, i / fps) for i in range(len(up)))])
        big = math.degrees(LOOKS["two_suns"]["star"])
        out = np.flatnonzero(apart > big * (1.0 - SECOND_WIDE))
        starts = out[0] / fps if len(out) else float("inf")
        if starts < first - 1.0:
            errors.append(f"the second sun peeks out at {starts:.1f} s, before the answer at {first:.1f} s")
        if apart[-1] < big * (1.0 + SECOND_WIDE):
            errors.append("the second sun must stand clear of the first at the end")
        return errors, {"lowest_km": round(float(up.min()), 1), "second_sun_sec": round(float(starts), 2)}
    seen = np.flatnonzero(glass > 0.05)
    starts = seen[0] / fps if len(seen) else float("inf")
    if starts < first - 1.0:
        errors.append(f"glass already flies at {starts:.1f} s, before the answer at {first:.1f} s")
    if glass[-1] < 0.5:
        errors.append("the glass must be flying at the end")
    return errors, {"lowest_km": round(float(up.min()), 1), "glass_starts_sec": round(float(starts), 2)}
