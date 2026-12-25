"""A flight down to a blue storm world as a normal film. Works like ``ground_film``: the camera follows ``Guide``."""
from __future__ import annotations

from typing import Any

import numpy as np

from blender_kit.camera_rigs import ContinuousOrbitRig
from sim_core.ground_film import GroundFilmRenderer, camera_track, height_over_datum, lookup
from sim_core.storm_flight_render import RADIUS_KM, WIND_KM_S, StormFlightRenderer, glass_at

AWAY_LY = 64.5        # Gaia, 19.8 parsecs
DAY_C = 1000.0        # "over 1000 degrees Celsius" (ESA/Hubble 2013)


def bake_storm(spec: Any, actor: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    track, find = camera_track(spec, actor), lookup(actor)
    n, fps = len(track), float(spec.fps)
    return {"height_km": np.array([height_over_datum(p, RADIUS_KM) for p in track]), "glass": np.array([glass_at(actor.glass, i / fps) for i in range(n)]),
            "guide": np.array([find("Guide", i / fps) for i in range(n)])}, {
        "storm_wind_km_h": round(WIND_KM_S * 3600, 0), "storm_away_ly": AWAY_LY, "storm_day_c": DAY_C, "storm_wide_earths": round(RADIUS_KM / 6371.0, 1)}


class StormFilmRenderer(GroundFilmRenderer):
    def __init__(self, spec: Any, actor: Any, width: int, height: int) -> None:
        self.actor, self.w, self.h, self.duration = actor, width, height, float(spec.duration_sec)
        self.rig = ContinuousOrbitRig.from_spec_camera(spec.camera, width=width, height=height)
        self.find = lookup(actor)
        self.land = StormFlightRenderer(tuple(actor.sun), width, height, samples=int(actor.samples), exposure=float(actor.exposure),
                                        bloom=float(actor.bloom), rain=[list(k) for k in actor.glass])

    def anchors(self, t: float) -> dict[str, Any]:
        return {"Planet": super().anchors(t)["Ground"]}


def check(spec: Any, actor: Any, shown_km: np.ndarray, glass: np.ndarray) -> tuple[list[str], dict[str, Any]]:
    """Starts where the whole planet shows, ends at the cloud tops, and no glass flies before the answer."""
    fps, errors = float(spec.fps), []
    up = np.array([height_over_datum(p, RADIUS_KM) for p in camera_track(spec, actor)])
    if up[0] < 100_000:
        errors.append("the flight must start at least 100,000 km up, where the whole planet shows")
    if up.min() < 8.0:
        errors.append(f"the camera sinks to {up.min():.1f} km, into the thick of the clouds; stay above 8")
    if (up < 60).sum() < 8 * fps:
        errors.append(f"only {(up < 60).sum() / fps:.1f} s among the cloud tops, need 8")
    first = float(spec.hook_opening.reveal_u) * float(spec.duration_sec)
    seen = np.flatnonzero(glass > 0.05)
    starts = seen[0] / fps if len(seen) else float("inf")
    if starts < first - 1.0:
        errors.append(f"glass already flies at {starts:.1f} s, before the answer at {first:.1f} s")
    if glass[-1] < 0.5:
        errors.append("the glass must be flying at the end")
    if len(shown_km) != len(up) or np.abs(shown_km - up).max() > 1e-6:
        errors.append("the stored height does not match the camera")
    return errors, {"lowest_km": round(float(up.min()), 1), "glass_starts_sec": round(float(starts), 2)}
