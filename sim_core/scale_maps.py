"""Explicit sim_truth to scene_xyz scale mapping functions."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np


def galactic_neighborhood_v1(
    sun_gc_kpc: np.ndarray,
    bodies_gc_kpc: np.ndarray,
    galaxy_radius_units: float = 42.0,
    galaxy_radius_kpc: float = 15.0,
    local_bubble_exaggeration: float = 14.0,
    local_bubble_radius_kpc: float = 0.5,
    **_: Any,
) -> dict[str, Any]:
    """Map galactocentric kpc coordinates to 3D scene units with local neighborhood boost.

    The Sun follows linear galactic scaling (s_gal = galaxy_radius_units / galaxy_radius_kpc).
    Offsets relative to the Sun receive a smooth radial exaggeration that decays as
    1 / (1 + (r / local_bubble_radius_kpc)^2), keeping nearby stars separable while
    preserving far galactic positions.
    """
    sun = np.asarray(sun_gc_kpc, dtype=np.float64)
    bodies = np.asarray(bodies_gc_kpc, dtype=np.float64)
    s_gal = float(galaxy_radius_units) / float(galaxy_radius_kpc)

    sun_scene = sun * s_gal
    sun_exp = sun[..., None, :] if sun.ndim == 2 else sun[None, :]
    rel_kpc = bodies - sun_exp
    r_kpc = np.linalg.norm(rel_kpc, axis=-1, keepdims=True)
    boost = 1.0 + (float(local_bubble_exaggeration) - 1.0) / (
        1.0 + (r_kpc / float(local_bubble_radius_kpc)) ** 2
    )
    bodies_scene = sun_exp * s_gal + rel_kpc * (s_gal * boost)

    meta = {
        "scheme": "galactic_neighborhood_v1",
        "galaxy_radius_units": float(galaxy_radius_units),
        "galaxy_radius_kpc": float(galaxy_radius_kpc),
        "local_bubble_exaggeration": float(local_bubble_exaggeration),
        "local_bubble_radius_kpc": float(local_bubble_radius_kpc),
        "s_gal_units_per_kpc": s_gal,
    }
    return {
        "sun_scene_xyz": sun_scene,
        "bodies_scene_xyz": bodies_scene,
        "metadata": meta,
    }


def solar_system_log_v1(
    pos_au: np.ndarray,
    inner_scale: float = 4.0,
    log_base: float = 1.0,
    **_: Any,
) -> dict[str, Any]:
    """Radially compress AU coordinates via inner_scale * log1p(r_au / log_base)."""
    pos = np.asarray(pos_au, dtype=np.float64)
    r = np.linalg.norm(pos, axis=-1, keepdims=True)
    safe_r = np.where(r > 0.0, r, 1.0)
    unit_dir = np.where(r > 0.0, pos / safe_r, 0.0)
    r_scene = float(inner_scale) * np.log1p(r / float(log_base))
    scene_xyz = unit_dir * r_scene
    meta = {
        "scheme": "solar_system_log_v1",
        "inner_scale": float(inner_scale),
        "log_base": float(log_base),
    }
    return {
        "scene_xyz": scene_xyz,
        "metadata": meta,
    }


def linear_v1(
    pos: np.ndarray,
    units_per_phys: float = 1.0,
    **_: Any,
) -> dict[str, Any]:
    """Uniform linear scale map: scene_xyz = pos * units_per_phys."""
    arr = np.asarray(pos, dtype=np.float64)
    scale = float(units_per_phys)
    return {
        "scene_xyz": arr * scale,
        "metadata": {
            "scheme": "linear_v1",
            "units_per_phys": scale,
        },
    }


def gravity_sheet_v1(
    pos_au: np.ndarray,
    r_min_clear: float = 1.6,
    inner_scale: float = 2.9,
    log_base: float = 1.0,
    **_: Any,
) -> dict[str, Any]:
    """Project heliocentric AU positions onto the sheet plane.

    Azimuth is kept true; radius compresses as
    r_scene = r_min_clear + inner_scale * log1p(r_au / log_base).
    Mercury lands at about 2.55 units, Neptune at about 11.6.
    """
    pos = np.asarray(pos_au, dtype=np.float64)
    r_au = np.linalg.norm(pos, axis=-1, keepdims=True)
    azimuth = np.arctan2(pos[..., 1], pos[..., 0])
    r_scene = float(r_min_clear) + float(inner_scale) * np.log1p(r_au / float(log_base))
    scene_xyz = np.stack(
        [r_scene[..., 0] * np.cos(azimuth), r_scene[..., 0] * np.sin(azimuth),
         np.zeros_like(r_scene[..., 0])],
        axis=-1,
    )
    return {
        "scene_xyz": scene_xyz,
        "metadata": {
            "scheme": "gravity_sheet_v1",
            "r_min_clear": float(r_min_clear),
            "inner_scale": float(inner_scale),
            "log_base": float(log_base),
        },
    }


def cosmic_zoom_v1(
    pos_au: np.ndarray,
    log_field_radius_au: float | np.ndarray = 0.3,
    r_ref: float = 10.0,
    alpha: float = 1.0,
    **_: Any,
) -> dict[str, Any]:
    """Camera-relative log-shell map (Rig v3 Phase 3).

    Scene radius is r_ref * asinh(r_au / (alpha * 10**L)) where L is
    log10 of the current field radius in AU. Direction is preserved.
    Truth readouts always come from pos_au, never from scene units.
    """
    pos = np.asarray(pos_au, dtype=np.float64)
    r = np.linalg.norm(pos, axis=-1, keepdims=True)
    safe_r = np.where(r > 0.0, r, 1.0)
    unit_dir = np.where(r > 0.0, pos / safe_r, 0.0)
    field = np.power(10.0, np.asarray(log_field_radius_au, dtype=np.float64))
    if field.ndim:
        field = field.reshape(field.shape + (1,) * (pos.ndim - field.ndim))
    r_scene = float(r_ref) * np.arcsinh(r / (float(alpha) * field))
    meta = {
        "scheme": "cosmic_zoom_v1",
        "r_ref": float(r_ref),
        "alpha": float(alpha),
        "disclosure": "Log-shell display compression. Readouts show true physical values.",
    }
    return {"scene_xyz": unit_dir * r_scene, "metadata": meta}


# Ladder rung scene radii: log-compressed into this band. A galaxy
# ladder spans 18,750x in true width and a black-hole ladder about
# 6e9x in shadow width, so true relative radii cannot share a frame.
# Ordering and equal log steps are honest; exact sizes and ratios
# stay in the readouts and summary truth, never in the drawn radius.
SCALE_JOURNEY_R_MIN = 1.5
SCALE_JOURNEY_R_MAX = 11.0
SCALE_JOURNEY_DISCLOSURE = (
    "Rung radii are log-compressed for visibility. "
    "Readouts show true sizes and ratios."
)


def scale_journey_radii(
    sizes: Any,
    r_min: float = SCALE_JOURNEY_R_MIN,
    r_max: float = SCALE_JOURNEY_R_MAX,
) -> np.ndarray:
    """Scene radius per ladder rung, log-normalized from true size.

    radius = r_min + (r_max - r_min) * (log10(size) - log10(min)) /
    (log10(max) - log10(min)). The smallest rung draws at r_min and
    the largest at r_max whatever the true ratio is. Equal sizes
    fall back to even index spacing across the band. This is the
    formula the Blender runner applies per rung
    (``1.5 + 9.5 * frac``); a test pins the two together.
    """
    arr = np.asarray(sizes, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("scale_journey_radii needs a non-empty 1D size list")
    if not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
        raise ValueError(f"rung sizes must be positive and finite: {arr.tolist()}")
    lo_r, hi_r = float(r_min), float(r_max)
    if not hi_r > lo_r > 0.0:
        raise ValueError(f"bad radius band r_min={lo_r} r_max={hi_r}")
    log_sizes = np.log10(arr)
    lo, hi = float(log_sizes.min()), float(log_sizes.max())
    if hi > lo:
        frac = (log_sizes - lo) / (hi - lo)
    elif arr.size > 1:
        frac = np.arange(arr.size, dtype=np.float64) / (arr.size - 1)
    else:
        frac = np.zeros(1, dtype=np.float64)
    return lo_r + (hi_r - lo_r) * frac


def scale_journey_v1(
    pos: np.ndarray,
    units_per_phys: float = 1.0,
    **_: Any,
) -> dict[str, Any]:
    """Scale-journey display map (Rig v3 Phase 4).

    Rung radii are log-compressed into the 1.5 to 11 scene-unit band
    by :func:`scale_journey_radii`; they are not true relative size.
    Readouts and summary truth carry the true sizes and ratios.
    Positions passed through this map scale linearly by
    ``units_per_phys``; ladder rungs sit concentric at the origin, so
    the radius band, not position, carries the journey.
    """
    out = linear_v1(pos, units_per_phys=units_per_phys)
    out["metadata"] = {
        "scheme": "scale_journey_v1",
        "units_per_phys": float(units_per_phys),
        "rung_radius_band": [SCALE_JOURNEY_R_MIN, SCALE_JOURNEY_R_MAX],
        "rung_radius_scale": "log10-normalized from true rung size",
        "disclosure": SCALE_JOURNEY_DISCLOSURE,
    }
    return out


AU_PER_KPC = 1000.0 * 206264.80624709636


def _smoothstep(x: np.ndarray) -> np.ndarray:
    x = np.clip(np.asarray(x, dtype=np.float64), 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def multiscale_handoff_v1(
    bodies_gc_kpc: np.ndarray,
    sun_gc_kpc: np.ndarray | None = None,
    u: np.ndarray | float | None = None,
    r_ref: float = 2.0,
    r_ref_end: float | None = None,
    log_field_start_au: float = 2.0,
    log_field_end_au: float | None = None,
    handoff_u: tuple[float, float] = (0.45, 0.65),
    **_: Any,
) -> dict[str, Any]:
    """AU-to-Galactic log-asinh scale map with origin handoff (Rig v7 P3).

    Scene radius is ``r_ref(u) * asinh(|r - c(u)| / 10**L(u))`` with
    distances in AU. The origin ``c(u)`` blends smoothly from the
    Sun (u at or below ``handoff_u[0]``) to the Galactic centre
    (u at or above ``handoff_u[1]``), and the log field scale
    ``L(u)`` tracks the zoom envelope from ``10**log_field_start_au``
    AU (default 100 AU, probe scale) to ``10**log_field_end_au`` AU
    (default 30 kpc, Galactic scale). ``r_ref`` may grow to
    ``r_ref_end`` across the same blend so the late Galactic frame
    fills the shot instead of collapsing to the asinh core; both
    ends are declared display parameters, disclosed in SCRIPT.md.
    Direction from the moving origin is preserved exactly. Every
    on-screen number still reads from physical truth, never from
    scene units.

    ``bodies_gc_kpc`` is (frames, bodies, 3) or (bodies, 3);
    ``sun_gc_kpc`` is (frames, 3) or (3,); ``u`` is per-frame film
    fraction. Returns bodies_scene_xyz, sun_scene_xyz (the Sun
    through the same map), gc_scene_xyz (the Galactic centre
    through the same map, the camera handoff target), the origin
    blend weight and field scale per frame, and metadata.
    """
    bodies = np.asarray(bodies_gc_kpc, dtype=np.float64)
    single = bodies.ndim == 2
    if single:
        bodies = bodies[None, :, :]
    if bodies.ndim != 3 or bodies.shape[-1] != 3:
        raise ValueError("bodies_gc_kpc must be (frames, bodies, 3)")
    n_frames = bodies.shape[0]
    if sun_gc_kpc is None:
        sun = np.zeros((n_frames, 3), dtype=np.float64)
    else:
        sun = np.asarray(sun_gc_kpc, dtype=np.float64)
        if sun.ndim == 1:
            sun = np.repeat(sun[None, :], n_frames, axis=0)
    if u is None:
        u_arr = np.linspace(0.0, 1.0, n_frames)
    else:
        u_arr = np.asarray(u, dtype=np.float64).reshape(-1)
        if len(u_arr) == 1:
            u_arr = np.repeat(u_arr, n_frames)
        if len(u_arr) != n_frames:
            raise ValueError("u must be scalar or one value per frame")
    u0, u1 = float(handoff_u[0]), float(handoff_u[1])
    if not 0.0 <= u0 < u1 <= 1.0:
        raise ValueError(f"handoff_u must satisfy 0 <= u0 < u1 <= 1, got {handoff_u}")
    log_end = (float(np.log10(30.0 * AU_PER_KPC))
               if log_field_end_au is None else float(log_field_end_au))
    blend = _smoothstep((u_arr - u0) / (u1 - u0))
    # Field scale follows the whole film zoom, not only the origin
    # blend: probes leave the 100 AU field long before u 0.45.
    log_field = float(log_field_start_au) + (
        log_end - float(log_field_start_au)) * _smoothstep(u_arr)
    field_au = np.power(10.0, log_field)
    r_ref_arr = float(r_ref) + (
        (float(r_ref_end) if r_ref_end is not None else float(r_ref))
        - float(r_ref)) * blend
    origin_kpc = sun * (1.0 - blend)[:, None]  # GC is kpc origin

    def _map(points_kpc: np.ndarray) -> np.ndarray:
        rel_au = (points_kpc - origin_kpc[:, None, :]) * AU_PER_KPC
        r_au = np.linalg.norm(rel_au, axis=-1, keepdims=True)
        safe = np.where(r_au > 0.0, r_au, 1.0)
        unit = np.where(r_au > 0.0, rel_au / safe, 0.0)
        r_scene = r_ref_arr[:, None, None] * np.arcsinh(
            r_au / field_au[:, None, None])
        return unit * r_scene

    bodies_scene = _map(bodies)
    sun_scene = _map(sun[:, None, :])[:, 0, :]
    gc_scene = _map(np.zeros((n_frames, 1, 3)))[:, 0, :]
    meta = {
        "scheme": "multiscale_handoff_v1",
        "r_ref": float(r_ref),
        "r_ref_end": float(r_ref_end) if r_ref_end is not None else float(r_ref),
        "log_field_start_au": float(log_field_start_au),
        "log_field_end_au": log_end,
        "handoff_u": [u0, u1],
        "disclosure": (
            "Log-asinh display compression with a Sun-to-Galactic-centre "
            "origin handoff. Readouts show true physical values."),
    }
    out = {
        "bodies_scene_xyz": bodies_scene[0] if single else bodies_scene,
        "scene_xyz": bodies_scene[0] if single else bodies_scene,
        "sun_scene_xyz": sun_scene,
        "gc_scene_xyz": gc_scene,
        "origin_blend": blend,
        "field_au": field_au,
        "r_ref_frame": r_ref_arr,
        "metadata": meta,
    }
    return out


AVAILABLE_SCALE_MAPS: dict[str, Callable[..., dict[str, Any]]] = {
    "galactic_neighborhood_v1": galactic_neighborhood_v1,
    "solar_system_log_v1": solar_system_log_v1,
    "linear_v1": linear_v1,
    "gravity_sheet_v1": gravity_sheet_v1,
    "cosmic_zoom_v1": cosmic_zoom_v1,
    "scale_journey_v1": scale_journey_v1,
    "multiscale_handoff_v1": multiscale_handoff_v1,
}


def apply_scale_map(scheme: str, **kwargs: Any) -> dict[str, Any]:
    """Dispatch a registered scale map by scheme name."""
    if scheme not in AVAILABLE_SCALE_MAPS:
        raise KeyError(
            f"Unknown scale_map scheme '{scheme}'. Available: {sorted(AVAILABLE_SCALE_MAPS)}"
        )
    return AVAILABLE_SCALE_MAPS[scheme](**kwargs)
