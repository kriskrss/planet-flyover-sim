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


RANGE_KEYS = (
    "mass_range_msun", "radius_range_rsun", "radius_range_km",
    "diameter_range_km", "diameter_core_range_ly",
)
# Drawn-radius ratio for a range rung: the solid body sits at the
# range low end scaled into the log radius band, the envelope shell
# at the high end. Both scale by the same log-band factor the bake
# applies to the sort size, so envelope/body = high/low in the
# ladder's native unit before log compression of the band itself.
CROSS_DISSOLVE_FRAMES = 18
LAST_RUNG_U = 0.58


def rung_size(rung: dict) -> float:
    """Journey sort size for one rung, in its ladder's native unit.

    Galaxies sort by isophotal stellar diameter (size_ly; IC 1101
    sorts at 475,000 ly, the midpoint of its stellar range, and its
    2 to 4 million ly halo is a separate veil). Black holes sort by
    mass, proportional to shadow size. Stars sort by radius_km.
    Planets and moons sort by diameter_km, nebulae by diameter_ly.
    A range rung still sorts by its pinned central value; the range
    itself is the truth claims read (rung_range).
    """
    for key in ("size_ly", "diameter_ly", "mass_msun", "radius_km", "radius_rsun", "diameter_km"):
        if key in rung and rung[key]:
            return float(rung[key])
    raise ValueError(f"rung {rung.get('name', '?')!r} has no size field")


def rung_range(rung: dict) -> dict | None:
    """Range truth for one rung as {"min", "max", "key"}, or None.

    The first range field present wins, in RANGE_KEYS order. Values
    are in that field's native unit (Suns, solar radii, km, ly), so
    a claim against the range states the range in the same unit the
    catalogue pins. Stephenson 2-18 also carries disputed metadata
    through rung_disputed.
    """
    for key in RANGE_KEYS:
        raw = rung.get(key)
        if raw is None:
            continue
        lo, hi = float(raw[0]), float(raw[1])
        if not 0.0 < lo < hi:
            raise ValueError(
                f"rung {rung.get('name', '?')!r} {key} must satisfy "
                f"0 < min < max, got {raw!r}")
        return {"min": lo, "max": hi, "key": key}
    return None


def rung_disputed(rung: dict) -> bool:
    return bool(rung.get("disputed"))


def range_truth_value(rung: dict) -> float | dict:
    """Truth-summary value for a rung size: range dict or scalar.

    Range rungs emit {"min", "max"} so Gate A2's midpoint ban and
    range-wording check bind. The pinned central value never rides
    alone for a range rung (the pre-v7 loophole: TON 618 and
    Stephenson 2-18 shipped as bare midpoint floats).
    """
    rng = rung_range(rung)
    if rng is None:
        return rung_size(rung)
    # Stars pin radius_km but range in solar radii; convert the
    # range into the sort unit so first/last truth keys stay in one
    # unit per ladder. 1 Rsun = 695,700 km (IAU 2015 nominal).
    if rng["key"] == "radius_range_rsun":
        return {"min": rng["min"] * 695700.0, "max": rng["max"] * 695700.0}
    return {"min": rng["min"], "max": rng["max"]}


def arc_positions(u: float, radii: list[float]) -> list[tuple[float, float, float]]:
    """Side-by-side horizon-arc offsets for every rung at time u.

    The active rung (continuous index a = u * (n - 1)) sits at the
    origin. Neighbours stand left and right on a shallow arc: x by
    stage coordinate s = i - a times a spacing from the pair's drawn
    radii (capped so the huge last rung's edge, not its centre,
    enters beside the active rung), y receding and z dropping with
    |x| so the row reads as a horizon arc, not a flat line. The last
    rung enters at LAST_RUNG_U: before that its stage coordinate
    holds it well off frame, then it slides from s = 1.35 at entry
    to s = 0 at u = 1, the engulf reveal beside the active rungs.
    Pure geometry; the bake writes these per frame and the runner
    and Gate B0 read the same array.
    """
    n = len(radii)
    if n == 0:
        return []
    u = min(1.0, max(0.0, float(u)))
    active = u * (n - 1)
    # Interpolated active drawn radius for pair spacing.
    lo_i = int(math.floor(active))
    hi_i = min(lo_i + 1, n - 1)
    frac = active - lo_i
    r_active = radii[lo_i] * (1.0 - frac) + radii[hi_i] * frac
    out: list[tuple[float, float, float]] = []
    for i, radius in enumerate(radii):
        s = i - active
        if i == n - 1 and n > 1:
            if u < LAST_RUNG_U:
                s = max(s, 2.6)
            else:
                s = 1.35 * (1.0 - u) / max(1.0 - LAST_RUNG_U, 1e-9)
        # Side by side, within a frame the active disc already
        # fills over half of: the incoming neighbour stands at
        # 0.55 of the pair-radii sum, so its centre clears the
        # active disc and its crescent reads beside it. The old
        # compressed spacing (0.31 of the pair sum at u 0) put
        # Pluto's centre (drawn r 3.04) beside Ceres (1.5) and
        # the two rocky discs merged into one frame-filling
        # disc in preview. Outgoing rungs compress to 0.42 so
        # the first rung, Gate B0's secondary, stays unclipped
        # through its arc window instead of sliding off frame.
        spacing = (0.80 if s > 0 else 0.42) * \
            (float(radius) + r_active)
        x = s * spacing
        # Neighbours also recede in depth by their own drawn
        # radius: at the hook frame the incoming rung can be
        # twice the active radius (Pluto beside Ceres) and the
        # held last rung is 7x, so side offset alone left their
        # discs covering 69.5% of frame 0 (planets, Mac 69.2%).
        # Incoming neighbours also recede in -y, shrinking their
        # discs while the active rung (s = 0) stays at the origin
        # at full fill. Outgoing rungs keep the original arc:
        # depth on the outgoing side clipped Gate B0's hero
        # (92 frames, planets) and +y depth pushed the incoming
        # star rung over the whole frame (91.7% occupancy).
        y = -0.16 * x * x - (1.35 * float(radius) * min(s, 2.6)
                             if s > 0 else 0.0)
        out.append((x, y, -0.045 * x * x))
    return out


def cross_dissolve_alpha(frame: int, intervals: list[tuple[int, int]],
                         fade_frames: int = CROSS_DISSOLVE_FRAMES,
                         n_frames: int | None = None) -> float:
    """Material alpha for one rung at one frame, 18-frame dissolves.

    Alpha ramps 0 to 1 across the first fade_frames of each visible
    interval and back across the last fade_frames, smoothstepped.
    Frame 0 of the film and the final frame stay full alpha when the
    interval touches them, so the hook frame and the end card never
    open half-faded. Outside every interval alpha is 0 and the
    runner also keys hide_render there, so a faded-out rung costs
    no render.
    """
    fade = max(int(fade_frames), 1)
    for start, end in intervals:
        if start <= frame <= end:
            alpha = 1.0
            if start > 0:
                alpha = min(alpha, _smoothstep((frame - start + 1) / fade))
            if n_frames is None or end < int(n_frames) - 1:
                alpha = min(alpha, _smoothstep((end - frame + 1) / fade)
                            if end - start + 1 > fade else 1.0)
            return max(0.0, min(1.0, alpha))
    return 0.0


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


def active_rung_index_at_frame(
    frame_idx: int,
    n_frames: int,
    n_rungs: int,
    *,
    staging: str = "concentric",
    radii: list[float] | None = None,
) -> int:
    """Return the 0-based active rung index at a given frame.

    For side_by_side_arc staging, the active rung is the rung closest to
    center stage (minimum |x| along the horizon arc; matches arc_positions).
    For concentric staging, time divides evenly across rungs.
    """
    n_rungs = max(1, int(n_rungs))
    n_frames = max(1, int(n_frames))
    f = min(max(0, int(frame_idx)), n_frames - 1)
    if n_rungs == 1:
        return 0
    if staging == "side_by_side_arc":
        u = f / max(n_frames - 1, 1)
        if radii is not None and len(radii) == n_rungs:
            positions = arc_positions(u, radii)
            return int(min(range(n_rungs), key=lambda i: abs(positions[i][0])))
        return int(min(n_rungs - 1, max(0, round(u * (n_rungs - 1)))))
    return int(min(n_rungs - 1, f * n_rungs // n_frames))


def compute_active_rung_schedule(
    names: list[str],
    n_frames: int,
    duration_sec: float,
    *,
    staging: str = "concentric",
    radii: list[float] | None = None,
) -> dict:
    """Per-frame active rung indices and contiguous timestamp windows.

    Written additively into truth_frames.npz and truth_summary.json during
    bake so ladder HUD cards bind dynamically to the real active rung rather
    than static hand-coded [u_start, u_end] windows.
    """
    n_frames = max(1, int(n_frames))
    duration = max(1e-9, float(duration_sec))
    n_rungs = len(names)
    if n_rungs == 0:
        return {"active_rung_index": [], "rung_windows": []}

    active_indices = [
        active_rung_index_at_frame(
            f, n_frames, n_rungs, staging=staging, radii=radii
        )
        for f in range(n_frames)
    ]

    windows: list[dict] = []
    run_idx = active_indices[0]
    run_start = 0
    for f in range(1, n_frames):
        if active_indices[f] != run_idx:
            windows.append({
                "index": int(run_idx),
                "name": str(names[run_idx]),
                "frame_start": int(run_start),
                "frame_end": int(f - 1),
                "u_start": round(run_start / n_frames, 6),
                "u_end": round(f / n_frames, 6),
                "t_start_sec": round(run_start / n_frames * duration, 4),
                "t_end_sec": round(f / n_frames * duration, 4),
            })
            run_idx = active_indices[f]
            run_start = f
    windows.append({
        "index": int(run_idx),
        "name": str(names[run_idx]),
        "frame_start": int(run_start),
        "frame_end": int(n_frames - 1),
        "u_start": round(run_start / n_frames, 6),
        "u_end": 1.0,
        "t_start_sec": round(run_start / n_frames * duration, 4),
        "t_end_sec": round(duration, 4),
    })

    return {
        "active_rung_index": active_indices,
        "rung_windows": windows,
    }
