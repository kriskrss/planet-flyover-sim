"""Scale-journey ladders for Rig v3 (plan F4.1 and F4.2).

A ladder is a continuous fly-through, never a ranked list. Adjacent rungs
coexist in true local relative scale while the camera pulls back, and a
home reference ghost stays in frame until it shrinks to a dot.

Pure NumPy and stdlib. No Blender, no astropy import at module load.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "scale_ladders_pinned.json"

_KIND_ALIASES = {
    "galaxy": "galaxies",
    "galaxies": "galaxies",
    "black_hole": "black_holes",
    "black_holes": "black_holes",
    "bh": "black_holes",
    "star": "stars",
    "stars": "stars",
    "planets":"planets","moons":"moons","nebulae":"nebulae",
}


def load_ladders(path: str | Path | None = None) -> dict:
    """Load the pinned scale-ladder catalogue."""
    p = Path(path) if path is not None else DATA_PATH
    with p.open() as fh:
        data = json.load(fh)
    for key in ("galaxies", "black_holes", "stars", "planets", "moons", "nebulae"):
        if key not in data:
            raise ValueError(f"scale ladder file missing {key!r}")
    return data


def rung_size(rung: dict) -> float:
    """Journey sort size for one rung, in its ladder's native unit.

    Galaxies sort by size_ly (IC 1101 uses its halo midpoint, with the
    core range kept separate in the record). Black holes sort by mass,
    which is proportional to shadow size. Stars sort by radius_km.
    """
    for key in ("size_ly", "diameter_ly", "mass_msun", "radius_km", "radius_rsun", "diameter_km"):
        if key in rung and rung[key]:
            return float(rung[key])
    raise ValueError(f"rung {rung.get('name', '?')!r} has no size field")


def ladder_rungs(kind: str, data: dict | None = None) -> list[dict]:
    """Rungs of one ladder, sorted ascending by size."""
    key = _KIND_ALIASES.get(kind.lower())
    if key is None:
        raise ValueError(f"unknown ladder kind {kind!r}")
    if data is None:
        data = load_ladders()
    return sorted(data[key], key=rung_size)


def home_rung(rungs: list[dict]) -> dict | None:
    """The rung flagged is_home, or None."""
    for rung in rungs:
        if rung.get("is_home"):
            return rung
    return None


def journey_keyframes(
    rungs: list[dict],
    duration_sec: float,
    min_distance: float = 8.0,
    max_distance: float = 40.0,
    hold_frac: float = 0.45,
) -> list[dict]:
    """Log-spaced camera-distance keyframes with a hold on every rung.

    Time is split into equal segments, one per rung. Each segment opens
    with a travel move, then holds still for hold_frac of the segment so
    the viewer can read the scale. Camera distance is log-spaced from
    min_distance to max_distance across rungs, so equal time steps cover
    equal log steps in field size. Distances are scene units; the
    physical field radius of each rung rides along for truth readouts.
    """
    if not rungs:
        raise ValueError("journey needs at least one rung")
    if duration_sec <= 0:
        raise ValueError("duration_sec must be positive")
    if not 0.0 <= hold_frac < 1.0:
        raise ValueError("hold_frac must be in [0, 1)")
    n = len(rungs)
    if n == 1:
        dists = np.array([min_distance])
    else:
        dists = np.exp(np.linspace(math.log(min_distance), math.log(max_distance), n))
    seg = duration_sec / n
    frames: list[dict] = []
    for i, rung in enumerate(rungs):
        t0 = i * seg
        t_hold = t0 + seg * (1.0 - hold_frac)
        t1 = t0 + seg
        size = rung_size(rung)
        common = {
            "rung_index": i,
            "rung": rung["name"],
            "field_radius": size / 2.0,
            "log10_field_radius": math.log10(size / 2.0),
            "camera_distance": float(dists[i]),
        }
        if i == 0:
            frames.append({**common, "t_sec": 0.0, "u": 0.0, "phase": "hold_start"})
        else:
            frames.append({**common, "t_sec": t_hold, "u": t_hold / duration_sec,
                           "phase": "hold_start"})
        frames.append({**common, "t_sec": t1, "u": t1 / duration_sec,
                       "phase": "hold_end"})
    return frames


def pairwise_ratio_check(rungs: list[dict]) -> list[dict]:
    """Exact size ratio between each pair of adjacent rungs.

    Gate B1 uses this: while rung k and k+1 coexist on screen, their
    scene radii must stand in this ratio to better than 1e-4 relative.
    """
    out = []
    for a, b in zip(rungs, rungs[1:]):
        ratio = rung_size(b) / rung_size(a)
        out.append({
            "from": a["name"],
            "to": b["name"],
            "ratio": ratio,
            "log10_ratio": math.log10(ratio),
            "ascending": ratio > 1.0,
        })
    return out


def home_ghost(rung: dict, home: dict, min_visible_frac: float = 0.002) -> dict:
    """Home reference silhouette scale inside one rung's frame.

    If the rung diameter fills the frame width, the home diameter fills
    diameter_frac_of_frame of it. Below min_visible_frac the ghost is a
    labelled center dot, not a drawn silhouette.
    """
    ratio = rung_size(home) / rung_size(rung)
    return {
        "rung": rung["name"],
        "home": home["name"],
        "scale_ratio": ratio,
        "diameter_frac_of_frame": ratio,
        "visible_as_silhouette": ratio >= min_visible_frac,
        "label": "HOME SCALE" if ratio < 1.0 else home["name"].upper(),
    }


def _smoothstep(x: float) -> float:
    x = min(1.0, max(0.0, x))
    return x * x * (3.0 - 2.0 * x)


def rung_visibility(u: float, rung_index: int, n_rungs: int) -> float:
    """Alpha window for one rung at normalized journey time u in [0, 1].

    Full alpha across the middle half of the rung's segment, smooth
    fade across the neighbouring half segments, so adjacent rungs
    coexist during every handoff. First and last rungs stay full at
    the journey edges.
    """
    if n_rungs <= 0:
        raise ValueError("n_rungs must be positive")
    if not 0 <= rung_index < n_rungs:
        raise ValueError("rung_index out of range")
    u = min(1.0, max(0.0, u))
    seg = 1.0 / n_rungs
    center = (rung_index + 0.5) * seg
    plateau = 0.25 * seg
    fade = 0.5 * seg
    d = abs(u - center)
    if rung_index == 0 and u <= center:
        return 1.0
    if rung_index == n_rungs - 1 and u >= center:
        return 1.0
    if d <= plateau:
        return 1.0
    if d >= plateau + fade:
        return 0.0
    return 1.0 - _smoothstep((d - plateau) / fade)
