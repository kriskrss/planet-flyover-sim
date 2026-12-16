"""Composable v2 actor-and-layer physics bake engine."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import astropy.units as u
import numpy as np
from astropy.coordinates import Galactocentric, SkyCoord
from astropy.time import Time

from sim_core.catalogues import HYGCatalogue, JPLEphemeris, sun_galactocentric_state
from sim_core.constants import DAYS_PER_JULIAN_YR, G_AU_YR_MSUN, PC_TO_LY, PLANET_MASSES_MSUN
from sim_core.integrators import (
    MilkyWayPotential,
    PrimaryPhysics,
    integrate_adaptive_at_times,
    integrate_galactic_orbits,
    integrate_nbody_at_times,
)
from sim_core.particles import (
    export_particles_npz,
    integrate_test_particles,
    sample_comet_shell,
    sample_lagrange_cloud,
    sample_resonant_belt,
    sample_roche_rubble,
    sample_tidal_envelope,
)
from sim_core.milkyway import (
    CameraAnchorInterpolator,
    LocalGalacticFrame,
    build_frame_manifest,
    load_hyg_slice,
    write_frame_manifest,
)
from sim_core.scale_maps import apply_scale_map
from sim_core.scene_package import build_scene_package, write_scene_package
from sim_core.spec_schema import FilmSpec
from sim_core.time_curves import build_time_curve


_DEFAULT_BODY_RADII: dict[str, float] = {
    "sun": 0.55,
    "mercury": 0.13,
    "venus": 0.20,
    "earth": 0.21,
    "moon": 0.12,
    "mars": 0.16,
    "jupiter": 0.50,
    "saturn": 0.44,
    "uranus": 0.28,
    "neptune": 0.27,
    "pluto": 0.18,
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _solve_kepler_e(mean_anom: np.ndarray, ecc: float) -> np.ndarray:
    e_arr = np.asarray(mean_anom, dtype=np.float64)
    ecc_f = float(ecc)
    if ecc_f < 1e-10:
        return e_arr
    ea = e_arr + ecc_f * np.sin(e_arr)
    for _ in range(12):
        f = ea - ecc_f * np.sin(ea) - e_arr
        fp = 1.0 - ecc_f * np.cos(ea)
        ea = ea - f / np.maximum(fp, 1e-12)
    return ea


def _kepler_elements_to_xyz(
    t_yr: np.ndarray,
    semi_major_au: float,
    ecc: float,
    period_yr: float,
    inc_deg: float = 0.0,
    node_deg: float = 0.0,
    arg_peri_deg: float = 0.0,
    m0_deg: float = 0.0,
) -> np.ndarray:
    n_rad_yr = 2.0 * math.pi / max(float(period_yr), 1e-9)
    m_arr = math.radians(float(m0_deg)) + n_rad_yr * (t_yr - t_yr[0])
    ea = _solve_kepler_e(m_arr, float(ecc))
    a = float(semi_major_au)
    b = a * math.sqrt(max(1.0 - float(ecc) ** 2, 1e-12))
    x_orb = a * (np.cos(ea) - float(ecc))
    y_orb = b * np.sin(ea)

    inc = math.radians(float(inc_deg))
    node = math.radians(float(node_deg))
    argp = math.radians(float(arg_peri_deg))
    cn, sn = math.cos(node), math.sin(node)
    ci, si = math.cos(inc), math.sin(inc)
    cw, sw = math.cos(argp), math.sin(argp)

    px = cn * cw - sn * sw * ci
    py = sn * cw + cn * sw * ci
    pz = sw * si
    qx = -cn * sw - sn * cw * ci
    qy = -sn * sw + cn * cw * ci
    qz = cw * si

    return np.column_stack(
        [
            px * x_orb + qx * y_orb,
            py * x_orb + qy * y_orb,
            pz * x_orb + qz * y_orb,
        ]
    )


def _ecliptic_to_icrf(vec: np.ndarray) -> np.ndarray:
    """Rotate ecliptic J2000 coordinates into ICRF by +obliquity around X."""
    obl = math.radians(23.4392911)
    ce, se = math.cos(obl), math.sin(obl)
    rot = np.array([[1.0, 0.0, 0.0], [0.0, ce, -se], [0.0, se, ce]], dtype=np.float64)
    v = np.asarray(vec, dtype=np.float64)
    return v @ rot.T


def _kepler_state_vel_au_yr(
    a_au: float,
    ecc: float,
    inc_deg: float,
    node_deg: float,
    argp_deg: float,
    m0_deg: float,
    period_yr: float,
    dt_yr: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute orbital position (AU) and velocity (AU/yr) from Keplerian elements."""
    per = max(float(period_yr), 1e-9)
    n_rad = 2.0 * math.pi / per
    m_val = math.radians(float(m0_deg)) + n_rad * float(dt_yr)
    ea = float(_solve_kepler_e(np.array([m_val], dtype=np.float64), float(ecc))[0])
    a = float(a_au)
    e = float(ecc)
    b = a * math.sqrt(max(1.0 - e * e, 1e-12))
    cos_e, sin_e = math.cos(ea), math.sin(ea)
    edot = n_rad / max(1.0 - e * cos_e, 1e-12)
    x_orb = a * (cos_e - e)
    y_orb = b * sin_e
    vx_orb = -a * sin_e * edot
    vy_orb = b * cos_e * edot

    inc = math.radians(float(inc_deg))
    node = math.radians(float(node_deg))
    argp = math.radians(float(argp_deg))
    cn, sn = math.cos(node), math.sin(node)
    ci, si = math.cos(inc), math.sin(inc)
    cw, sw = math.cos(argp), math.sin(argp)
    p_vec = np.array([cn * cw - sn * sw * ci, sn * cw + cn * sw * ci, sw * si], dtype=np.float64)
    q_vec = np.array([-cn * sw - sn * cw * ci, -sn * sw + cn * cw * ci, cw * si], dtype=np.float64)
    return p_vec * x_orb + q_vec * y_orb, p_vec * vx_orb + q_vec * vy_orb


def _build_v2_timeline(spec: FilmSpec) -> dict[str, Any]:
    n_frames = int(round(spec.duration_sec * spec.fps))
    t_sec = np.arange(n_frames, dtype=np.float64) / float(spec.fps)
    tl = spec.timeline
    if tl is None or (tl.kind == "integrated_clock" and (tl.clock_schedule or spec.epoch is not None)):
        sched = tl.clock_schedule if (tl is not None and tl.clock_schedule) else spec.epoch.clock_schedule  # type: ignore[union-attr]
        start_yr = tl.start_yr if tl is not None else spec.epoch.start_yr  # type: ignore[union-attr]
        tc = build_time_curve(spec.duration_sec, spec.fps, start_yr, sched)
        tc["timeline_kind"] = "integrated_clock"
        return tc

    if tl.kind == "calendar_utc":
        t0 = Time(tl.start_utc or "2025-01-01T00:00:00", scale="utc")
        t1 = Time(tl.end_utc or "2026-01-01T00:00:00", scale="utc")
        jd0 = float(t0.jd)
        jd1 = float(t1.jd)
        jd_arr = np.linspace(jd0, jd1, n_frames, dtype=np.float64)
        t_yr = float(tl.start_yr) + (jd_arr - jd0) / DAYS_PER_JULIAN_YR
        span_yr = max(0.0, (jd1 - jd0) / DAYS_PER_JULIAN_YR)
        rate = np.full(n_frames, span_yr / max(spec.duration_sec, 1e-9), dtype=np.float64)
        lbl = tl.label or f"UTC {t0.iso[:10]} -> {t1.iso[:10]}"
        return {
            "frame": np.arange(n_frames, dtype=np.int64),
            "t_sec": t_sec,
            "t_yr": t_yr,
            "jd": jd_arr,
            "rate_yr_per_sec": rate,
            "clock_labels": [lbl] * n_frames,
            "timeline_kind": "calendar_utc",
        }

    if tl.kind == "parameter_sweep":
        p0 = float(tl.param_start if tl.param_start is not None else 0.0)
        p1 = float(tl.param_end if tl.param_end is not None else 1.0)
        p_vals = np.linspace(p0, p1, n_frames, dtype=np.float64)
        lbl = tl.label or (tl.param_name or "PARAMETER SWEEP")
        return {
            "frame": np.arange(n_frames, dtype=np.int64),
            "t_sec": t_sec,
            "t_yr": np.full(n_frames, float(tl.start_yr), dtype=np.float64),
            "param_value": p_vals,
            "rate_yr_per_sec": np.zeros(n_frames, dtype=np.float64),
            "clock_labels": [lbl] * n_frames,
            "timeline_kind": "parameter_sweep",
        }

    lbl = tl.label or "STATIC COMPARISON"
    return {
        "frame": np.arange(n_frames, dtype=np.int64),
        "t_sec": t_sec,
        "t_yr": np.full(n_frames, float(tl.start_yr), dtype=np.float64),
        "rate_yr_per_sec": np.zeros(n_frames, dtype=np.float64),
        "clock_labels": [lbl] * n_frames,
        "timeline_kind": "static_comparison",
    }


_POSITION_SCALE_MAPS = (
    "solar_system_log_v1", "linear_v1", "gravity_sheet_v1",
    "cosmic_zoom_v1", "scale_journey_v1",
)


def _map_positions(scheme: str, pos_au: np.ndarray, scale_params: dict[str, Any]) -> np.ndarray:
    """Map physical positions to scene units through the declared scale map.

    Every position-mappable scheme dispatches through
    ``sim_core.scale_maps`` with the spec parameters. An unknown or
    non-position scheme (for example galactic_neighborhood_v1, which
    maps galactocentric kpc through the star-field path) fails loud
    instead of silently passing raw AU through as scene units while
    the summary claims the map was applied.
    """
    if scheme not in _POSITION_SCALE_MAPS:
        raise ValueError(
            f"scale_map scheme {scheme!r} cannot map body positions; "
            f"position schemes: {sorted(_POSITION_SCALE_MAPS)}"
        )
    return np.asarray(
        apply_scale_map(scheme, pos_au=pos_au, pos=pos_au, **scale_params)["scene_xyz"],
        dtype=np.float64,
    )


def _open_ephemeris(resolved_data: Path, kernel: str) -> JPLEphemeris:
    if kernel == "de440s" and (resolved_data / "de440s.bsp").exists():
        return JPLEphemeris(resolved_data / "de440s.bsp")
    return JPLEphemeris(resolved_data / "de421.bsp")


def _find_local_minima_events(
    dist_arr: np.ndarray,
    t_sec: np.ndarray,
    kind: str,
    body_label: str,
    min_rel_variation: float = 0.02,
) -> list[dict[str, Any]]:
    """Detect interior local distance minima as physical milestone events."""
    if len(dist_arr) < 3:
        return []
    d_min = float(np.min(dist_arr))
    d_max = float(np.max(dist_arr))
    if d_max <= 1e-12 or (d_max - d_min) / d_max <= min_rel_variation:
        return []
    out: list[dict[str, Any]] = []
    for i in range(1, len(dist_arr) - 1):
        if dist_arr[i] < dist_arr[i - 1] and dist_arr[i] <= dist_arr[i + 1]:
            out.append(
                {
                    "kind": kind,
                    "body": body_label,
                    "t_sec": float(t_sec[i]),
                    "dist_au": float(dist_arr[i]),
                }
            )
    return out


def _register_body_anchor(
    anchor_map: dict[str, np.ndarray],
    vel_map: dict[str, np.ndarray],
    name: str,
    scene_xyz: np.ndarray,
    vel_xyz: np.ndarray | None = None,
) -> None:
    anchor_map[name] = scene_xyz
    anchor_map[name.lower()] = scene_xyz
    if vel_xyz is not None:
        vel_map[name.lower()] = vel_xyz


# Declared display fallback when no heliocentric geometry is baked
# (interior cutaway, magnetosphere, scale ladder): sunlight comes from
# +X in scene space. Declared in the summary and scene package, never
# silent, so a fallback terminator is never read as a true one.
SUN_FALLBACK_DIRECTION = (1.0, 0.0, 0.0)
BG_STARS_RADIUS_UNITS = 900.0
BG_STARS_DEFAULT_COUNT = 1600


def _unit_rows(vec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Row-normalize an (n, 3) array; return (unit, valid_mask)."""
    v = np.asarray(vec, dtype=np.float64)
    norms = np.linalg.norm(v, axis=-1)
    valid = norms > 1e-9
    unit = np.zeros_like(v)
    unit[valid] = v[valid] / norms[valid, None]
    return unit, valid


def _sun_dir_scene(
    n_frames: int,
    anchor_map: dict[str, np.ndarray],
    phys_pos_map: dict[str, np.ndarray],
    sun_scene_xyz: np.ndarray,
    preferred: list[str],
) -> tuple[np.ndarray, str]:
    """Per-frame unit vector toward the Sun in scene space (Rig v6 P1).

    ``sun_dir_scene[f]`` points from the subject toward the Sun, the
    same convention as ``materials`` ``sun_direction`` (NdotL > 0 is
    day). Sources, in order: scene-space Sun anchor minus the subject
    anchor (true heliocentric geometry, Sun drawn or not: ephemeris /
    Kepler / trajectory / n-body subjects sit at heliocentric scene
    positions with the Sun at the origin); the subject's heliocentric
    physical position negated (radial scale maps preserve direction);
    the declared +X fallback. The source string is recorded in the
    summary and scene package.
    """
    fallback = np.tile(np.asarray(SUN_FALLBACK_DIRECTION, dtype=np.float64), (n_frames, 1))
    sun_scene = np.asarray(sun_scene_xyz, dtype=np.float64)
    if sun_scene.shape != (n_frames, 3):
        sun_scene = np.zeros((n_frames, 3), dtype=np.float64)

    candidates: list[str] = []
    for name in preferred:
        key = str(name).strip().lower()
        if key and key != "sun" and key not in candidates:
            candidates.append(key)
    for key in ("earth", "saturn", "jupiter", "mars", "venus", "mercury",
                "uranus", "neptune", "moon", "europa", "titan"):
        if key not in candidates:
            candidates.append(key)
    candidates.extend(k for k in sorted(phys_pos_map) if k != "sun" and k not in candidates)

    for key in candidates:
        anchor = anchor_map.get(key)
        if anchor is not None:
            anchor = np.asarray(anchor, dtype=np.float64)
            if anchor.shape == (n_frames, 3):
                unit, valid = _unit_rows(sun_scene - anchor)
                if bool(np.all(valid)):
                    return unit, f"scene_anchor:{key}"
        phys = phys_pos_map.get(key)
        if phys is not None:
            phys = np.asarray(phys, dtype=np.float64)
            if phys.shape == (n_frames, 3):
                # Heliocentric physical position: Sun is at the origin.
                unit, valid = _unit_rows(-phys)
                if bool(np.all(valid)):
                    return unit, f"heliocentric_phys:{key}"
    return fallback, "fallback_declared"


def _starfield_enabled(spec: FilmSpec) -> tuple[bool, str]:
    """HYG starfield default-on for space films (Rig v6 Phase 1).

    Auto-disabled only for a matte-grey potential sheet, where stars
    would fight the sheet read. ``look.starfield: false`` always wins.
    """
    if not bool(getattr(spec.look, "starfield", True)):
        return False, "look.starfield=false"
    for actor in spec.actors:
        if actor.kind == "potential_sheet" and getattr(actor, "palette", "") == "matte_grey":
            return False, "matte_grey_potential_sheet"
    return True, "default_on"


def _write_default_bg_stars(
    spec: FilmSpec,
    out_path: Path,
    resolved_data: Path,
    summary: dict[str, Any],
) -> None:
    """Emit bg_stars_hyg.npz on a far celestial sphere by default.

    A star_field_6d actor that already wrote the file keeps its own
    slice. Otherwise HYG directions are placed at R=900 scene units
    (inside the runner camera clip_end) with catalogue mag / B-V.
    """
    bg_path = out_path / "bg_stars_hyg.npz"
    enabled, reason = _starfield_enabled(spec)
    summary["starfield_enabled"] = bool(enabled)
    summary["starfield_reason"] = reason
    if bg_path.exists():
        summary["bg_stars_source"] = "star_field_6d" if enabled else "star_field_6d_disabled_by_look"
        return
    if not enabled:
        summary["bg_stars_source"] = "none"
        return
    hyg_path = resolved_data / "hyg_v44.csv.gz"
    if not hyg_path.exists():
        raise FileNotFoundError(
            f"look.starfield is on but HYG catalogue is missing: {hyg_path}; "
            "bootstrap data or set look.starfield: false")
    hyg_slice = load_hyg_slice(
        HYGCatalogue(hyg_path), max_dist_ly=2000.0, max_absmag=1.5,
        max_stars=BG_STARS_DEFAULT_COUNT)
    pos_pc = np.asarray(hyg_slice["pos_pc"], dtype=np.float64)
    unit, valid = _unit_rows(pos_pc)
    keep = valid & np.isfinite(np.asarray(hyg_slice["mag"], dtype=np.float64))
    if not bool(np.any(keep)):
        raise ValueError("HYG slice returned no usable background stars")
    out_path.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        bg_path,
        hyg_id=np.asarray(hyg_slice["hyg_id"])[keep],
        scene_xyz=(unit[keep] * BG_STARS_RADIUS_UNITS).astype(np.float32),
        dist_ly=np.asarray(hyg_slice["dist_ly"], dtype=np.float32)[keep],
        mag=np.asarray(hyg_slice["mag"], dtype=np.float32)[keep],
        absmag=np.asarray(hyg_slice["absmag"], dtype=np.float32)[keep],
        ci=np.asarray(hyg_slice["ci"], dtype=np.float32)[keep],
    )
    summary["bg_stars_source"] = "hyg_default"
    summary["bg_stars_count"] = int(np.count_nonzero(keep))
    summary["bg_stars_radius_units"] = BG_STARS_RADIUS_UNITS
    if "Star data: HYG Database (Astronexus), CC BY-SA 4.0." not in summary["credits"]:
        summary["credits"].append("Star data: HYG Database (Astronexus), CC BY-SA 4.0.")


TRAIL_PREROLL_CAP_FRAMES = 1800
TRAIL_PREROLL_DEFAULT_SEC = 3.0


def _preroll_plan(spec: FilmSpec, rate_yr_per_sec: float) -> dict[str, Any]:
    """Frame count for trail pre-roll from declared years/seconds.

    trail_preroll_yr is sim years before frame 0 at the frame-0 clock
    rate; trail_preroll_sec is screen seconds. Both given: the larger
    wins. Neither given in payoff mode: 3 screen seconds. Capped at
    TRAIL_PREROLL_CAP_FRAMES, declared in the summary, never silent.
    """
    fps = float(spec.fps)
    rate = abs(float(rate_yr_per_sec))
    req_yr = float(spec.hook_opening.trail_preroll_yr)
    req_sec = float(spec.hook_opening.trail_preroll_sec)
    frames_from_yr = int(round(req_yr * fps / rate)) if req_yr > 0 and rate > 0 else 0
    frames_from_sec = int(round(req_sec * fps)) if req_sec > 0 else 0
    requested = max(frames_from_yr, frames_from_sec)
    if requested <= 0:
        requested = int(round(TRAIL_PREROLL_DEFAULT_SEC * fps))
    n_pre = min(requested, TRAIL_PREROLL_CAP_FRAMES)
    return {
        "frames": n_pre,
        "frames_requested": requested,
        "cap_frames": TRAIL_PREROLL_CAP_FRAMES,
        "capped": requested > TRAIL_PREROLL_CAP_FRAMES,
        "requested_yr": req_yr,
        "requested_sec": req_sec,
        "clock_rate_yr_per_sec": rate,
        "covered_yr": (n_pre / fps * rate) if fps > 0 else 0.0,
        "covered_sec": (n_pre / fps) if fps > 0 else 0.0,
    }


def _stumpff(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    c = np.empty_like(z)
    s_ = np.empty_like(z)
    pos = z > 1e-6
    neg = z < -1e-6
    mid = ~(pos | neg)
    if np.any(pos):
        sz = np.sqrt(z[pos])
        c[pos] = (1.0 - np.cos(sz)) / z[pos]
        s_[pos] = (sz - np.sin(sz)) / sz ** 3
    if np.any(neg):
        sz = np.sqrt(-z[neg])
        c[neg] = (np.cosh(sz) - 1.0) / (-z[neg])
        s_[neg] = (np.sinh(sz) - sz) / sz ** 3
    if np.any(mid):
        c[mid] = 0.5 - z[mid] / 24.0 + z[mid] ** 2 / 720.0
        s_[mid] = 1.0 / 6.0 - z[mid] / 120.0 + z[mid] ** 2 / 5040.0
    return c, s_


def _kepler_propagate_state(
    r0: np.ndarray, v0: np.ndarray, dt_yr: np.ndarray, mu: float = 4.0 * math.pi ** 2
) -> np.ndarray:
    """Analytic two-body continuation of a state vector to dt_yr offsets.

    Universal-variable Kepler propagation, exact for a Kepler orbit
    about the origin. Used where the actor kind has no direct past
    recompute (catalogue kepler, n-body): the frame-0 baked state is
    continued, not polynomially extrapolated.
    """
    r0 = np.asarray(r0, dtype=np.float64)
    v0 = np.asarray(v0, dtype=np.float64)
    dt = np.asarray(dt_yr, dtype=np.float64)
    r0n = float(np.linalg.norm(r0))
    if r0n < 1e-12:
        return np.repeat(r0[None, :], len(dt), axis=0)
    vr0 = float(np.dot(r0, v0)) / r0n
    alpha = 2.0 / r0n - float(np.dot(v0, v0)) / mu
    sqrt_mu = math.sqrt(mu)
    chi = sqrt_mu * abs(alpha) * dt if abs(alpha) > 1e-9 else sqrt_mu * dt / r0n
    chi = np.where(np.abs(chi) < 1e-12, np.sign(dt + 1e-30) * 1e-12, chi)
    for _ in range(60):
        z = alpha * chi ** 2
        c, s_ = _stumpff(z)
        f_val = ((r0n * vr0 / sqrt_mu) * chi ** 2 * c
                 + (1.0 - alpha * r0n) * chi ** 3 * s_
                 + r0n * chi - sqrt_mu * dt)
        df = ((r0n * vr0 / sqrt_mu) * chi * (1.0 - z * s_)
              + (1.0 - alpha * r0n) * chi ** 2 * c + r0n)
        step = f_val / np.where(np.abs(df) < 1e-14, 1e-14, df)
        chi = chi - step
        if float(np.max(np.abs(step))) < 1e-12:
            break
    z = alpha * chi ** 2
    c, s_ = _stumpff(z)
    f_lag = 1.0 - chi ** 2 / r0n * c
    g_lag = dt - chi ** 3 * s_ / sqrt_mu
    return f_lag[:, None] * r0[None, :] + g_lag[:, None] * v0[None, :]


def bake_composable_film(
    spec: FilmSpec,
    out_path: Path,
    resolved_data: Path,
) -> dict[str, Any]:
    """Run Pass 1 composable physics bake for a schema_version=2 spec."""
    tc = _build_v2_timeline(spec)
    t_sec: np.ndarray = tc["t_sec"]
    t_yr: np.ndarray = tc["t_yr"]
    n_frames = len(t_yr)

    npz_payload: dict[str, Any] = {
        "frame": tc["frame"],
        "t_sec": t_sec,
        "t_yr": t_yr,
        "rate_yr_per_sec": tc["rate_yr_per_sec"],
        "clock_labels": np.asarray(tc["clock_labels"]),
    }
    if "param_value" in tc:
        npz_payload["param_value"] = tc["param_value"]
    if "jd" in tc:
        npz_payload["jd"] = tc["jd"]

    summary: dict[str, Any] = {
        "slug": spec.slug,
        "schema_version": int(spec.schema_version),
        "template": spec.template,
        "timeline_kind": tc["timeline_kind"],
        "duration_sec": spec.duration_sec,
        "fps": spec.fps,
        "num_frames": n_frames,
        "start_yr": float(t_yr[0]),
        "end_yr": float(t_yr[-1]),
        "scale_map_spec": spec.scale_map.model_dump(),
        "credits": [],
    }

    scale_params = spec.scale_map.model_dump()
    scheme = scale_params.pop("scheme")

    anchor_map: dict[str, np.ndarray] = {"origin": np.zeros((n_frames, 3), dtype=np.float64)}
    vel_map: dict[str, np.ndarray] = {}
    phys_pos_map: dict[str, np.ndarray] = {}
    # Frame of each phys_pos_map entry: DE ephemeris is ICRF equatorial,
    # conic trajectory bodies are ecliptic. Sky-dome reads this.
    phys_frame_map: dict[str, str] = {}
    phys_vel_map: dict[str, np.ndarray] = {}
    phys_mass_map: dict[str, float] = {}
    phys_physics_map: dict[str, PrimaryPhysics] = {}
    body_jd_map: dict[str, np.ndarray] = {}
    body_rot_map: dict[str, np.ndarray] = {}
    actors_meta: list[dict[str, Any]] = []
    sun_scene_xyz = np.zeros((n_frames, 3), dtype=np.float64)
    tracked_stars_all: list[str] = []
    integrated_particle_swarms: dict[str, dict[str, Any]] = {}
    truth_events: list[dict[str, Any]] = []
    rot_sign = 1.0
    omega_gal = 0.0
    r0_kpc = 8.178

    for actor in spec.actors:
        aid = actor.id
        prefix = f"actor_{aid}"
        if actor.kind == "ephemeris_bodies":
            jpl = _open_ephemeris(resolved_data, actor.kernel)
            try:
                jd_arr = tc["jd"] if "jd" in tc else (actor.epoch_jd + (t_yr - t_yr[0]) * DAYS_PER_JULIAN_YR)
                b_names = list(actor.bodies)
                raw_pos_au = np.zeros((n_frames, len(b_names), 3), dtype=np.float64)
                raw_vel_au_yr = np.zeros((n_frames, len(b_names), 3), dtype=np.float64)
                earth_helio_au = np.zeros((n_frames, 3), dtype=np.float64)
                earth_in_list = any(b.strip().lower() == "earth" for b in b_names)
                for f_idx, jd_val in enumerate(jd_arr):
                    sun_p, sun_v = jpl.state_ssb("Sun", jd=float(jd_val))
                    if actor.orientation == "iau_2018" and not earth_in_list:
                        ep, _ = jpl.state_ssb("Earth", jd=float(jd_val))
                        earth_helio_au[f_idx] = ep - sun_p
                    for b_idx, b_name in enumerate(b_names):
                        bp, bv = jpl.state_ssb(b_name, jd=float(jd_val))
                        raw_pos_au[f_idx, b_idx] = bp - sun_p
                        raw_vel_au_yr[f_idx, b_idx] = bv - sun_v
                        if b_name.strip().lower() == "earth":
                            earth_helio_au[f_idx] = raw_pos_au[f_idx, b_idx]
            finally:
                jpl.close()

            scene_xyz = _map_positions(scheme, raw_pos_au, scale_params)
            npz_payload[f"{prefix}_names"] = np.asarray(b_names)
            npz_payload[f"{prefix}_pos_au"] = raw_pos_au
            npz_payload[f"{prefix}_scene_xyz"] = scene_xyz
            npz_payload[f"{prefix}_jd"] = np.asarray(jd_arr, dtype=np.float64)

            mass_lookup = {k.lower(): float(v) for k, v in PLANET_MASSES_MSUN.items()}
            for b_idx, b_name in enumerate(b_names):
                _register_body_anchor(anchor_map, vel_map, b_name, scene_xyz[:, b_idx, :])
                phys_pos_map[b_name.lower()] = raw_pos_au[:, b_idx, :]
                phys_frame_map[b_name.lower()] = "equatorial"
                phys_vel_map[b_name.lower()] = raw_vel_au_yr[:, b_idx, :]
                if b_name.strip().lower() in mass_lookup:
                    phys_mass_map[b_name.strip().lower()] = mass_lookup[b_name.strip().lower()]
                body_jd_map[b_name.lower()] = np.asarray(jd_arr, dtype=np.float64)
                if b_name.strip().lower() == "sun":
                    sun_scene_xyz = scene_xyz[:, b_idx, :]

            eff_spin_mode = actor.spin_mode or spec.frame.spin_mode
            quat_keys: dict[str, str] = {}
            if actor.orientation == "iau_2018":
                from sim_core import orientation as iau_orient

                subsolar_lat_arr = np.full((n_frames, len(b_names)), np.nan, dtype=np.float64)
                subsolar_lon_arr = np.full((n_frames, len(b_names)), np.nan, dtype=np.float64)
                ring_open_arr = np.full((n_frames, len(b_names)), np.nan, dtype=np.float64)
                sidereal_rot_arr = np.zeros((n_frames, len(b_names)), dtype=np.float64)
                solar_days_arr = np.zeros((n_frames, len(b_names)), dtype=np.float64)
                damped_rate = spec.frame.damped_spin_rev_per_sec if eff_spin_mode == "damped_visual" else None

                for b_idx, b_name in enumerate(b_names):
                    b_low = b_name.strip().lower()
                    if b_low not in iau_orient.IAU_ELEMENTS:
                        continue
                    r_seq = iau_orient.rotation_matrices_sequence(
                        b_name,
                        jd_arr,
                        spin_mode=eff_spin_mode,
                        max_rev_per_frame=iau_orient.MAX_VISUAL_REV_PER_FRAME,
                        damped_spin_rev_per_sec=damped_rate,
                        fps=float(spec.fps),
                    )
                    q_seq = iau_orient.rotation_quaternions_sequence(
                        b_name,
                        jd_arr,
                        spin_mode=eff_spin_mode,
                        max_rev_per_frame=iau_orient.MAX_VISUAL_REV_PER_FRAME,
                        damped_spin_rev_per_sec=damped_rate,
                        fps=float(spec.fps),
                    )
                    q_key = f"{prefix}_quat_wxyz_{b_name}"
                    npz_payload[q_key] = q_seq
                    quat_keys[b_name] = q_key
                    body_rot_map[b_low] = r_seq

                    sid_p = iau_orient.sidereal_period_days(b_name)
                    sidereal_rot_arr[:, b_idx] = (jd_arr - jd_arr[0]) / sid_p
                    if b_low in iau_orient.ORBITAL_PERIOD_DAYS:
                        sol_p = iau_orient.solar_day_days(b_name, iau_orient.ORBITAL_PERIOD_DAYS[b_low])
                        solar_days_arr[:, b_idx] = (jd_arr - jd_arr[0]) / sol_p
                    else:
                        solar_days_arr[:, b_idx] = sidereal_rot_arr[:, b_idx]

                    if b_low != "sun":
                        for f_idx, jd_val in enumerate(jd_arr):
                            sun_v = -raw_pos_au[f_idx, b_idx]
                            if float(np.linalg.norm(sun_v)) > 1e-12:
                                subsolar_lat_arr[f_idx, b_idx] = iau_orient.subsolar_lat_deg(b_name, float(jd_val), sun_v)
                                subsolar_lon_arr[f_idx, b_idx] = iau_orient.subsolar_lon_deg(b_name, float(jd_val), sun_v)
                            earth_v = earth_helio_au[f_idx] - raw_pos_au[f_idx, b_idx]
                            if float(np.linalg.norm(earth_v)) > 1e-12:
                                ring_open_arr[f_idx, b_idx] = iau_orient.ring_opening_deg(b_name, float(jd_val), earth_v)

                    npz_payload[f"{prefix}_subsolar_lat_deg_{b_name}"] = subsolar_lat_arr[:, b_idx]
                    npz_payload[f"{prefix}_subsolar_lon_deg_{b_name}"] = subsolar_lon_arr[:, b_idx]
                    npz_payload[f"{prefix}_ring_earth_opening_deg_{b_name}"] = ring_open_arr[:, b_idx]
                    npz_payload[f"{prefix}_sidereal_rotations_{b_name}"] = sidereal_rot_arr[:, b_idx]
                    npz_payload[f"{prefix}_solar_days_{b_name}"] = solar_days_arr[:, b_idx]

                npz_payload[f"{prefix}_subsolar_lat_deg"] = subsolar_lat_arr
                npz_payload[f"{prefix}_subsolar_lon_deg"] = subsolar_lon_arr
                npz_payload[f"{prefix}_ring_earth_opening_deg"] = ring_open_arr
                npz_payload[f"{prefix}_sidereal_rotations"] = sidereal_rot_arr
                npz_payload[f"{prefix}_solar_days"] = solar_days_arr
                npz_payload["subsolar_lat_deg"] = subsolar_lat_arr
                npz_payload["subsolar_lon_deg"] = subsolar_lon_arr
                npz_payload["ring_earth_opening_deg"] = ring_open_arr
                npz_payload["sidereal_rotations"] = sidereal_rot_arr
                npz_payload["solar_days"] = solar_days_arr

            radii = {
                b: float(actor.radii_units.get(b, _DEFAULT_BODY_RADII.get(b.lower(), 0.22)))
                for b in b_names
            }
            actors_meta.append(
                {
                    "id": aid,
                    "kind": "ephemeris_bodies",
                    "names": b_names,
                    "names_key": f"{prefix}_names",
                    "pos_key": f"{prefix}_scene_xyz",
                    "quat_keys": quat_keys,
                    "radii_units": radii,
                    "colors": dict(actor.colors),
                    "trails": bool(actor.trails),
                    "trail_px": float(actor.trail_px),
                    "orientation": actor.orientation,
                    "spin_mode": eff_spin_mode,
                    "kernel": actor.kernel,
                }
            )
            if "Ephemerides: NASA JPL." not in summary["credits"]:
                summary["credits"].append("Ephemerides: NASA JPL.")

        elif actor.kind == "kepler_bodies":
            k_names: list[str] = []
            k_pos_au = np.zeros((n_frames, len(actor.bodies), 3), dtype=np.float64)
            k_radii: dict[str, float] = {}
            k_colors: dict[str, str] = {}
            ellipses_scene: dict[str, str] = {}
            for idx, b_cfg in enumerate(actor.bodies):
                b_name = str(b_cfg.get("name", f"Body_{idx}"))
                k_names.append(b_name)
                a_au = float(b_cfg.get("semi_major_au", 1.0))
                ecc = float(b_cfg.get("eccentricity", 0.0))
                per_yr = float(b_cfg.get("period_yr", a_au ** 1.5))
                inc = float(b_cfg.get("inclination_deg", 0.0))
                node = float(b_cfg.get("node_deg", 0.0))
                argp = float(b_cfg.get("arg_peri_deg", 0.0))
                m0 = float(b_cfg.get("m0_deg", 0.0))

                # Allow optional catalogue resolution if B1 catalogues exist
                cat_kind = b_cfg.get("catalogue")
                if cat_kind and b_cfg.get("query"):
                    from sim_core import catalogues as _cat
                    q = str(b_cfg["query"])
                    if cat_kind == "sbdb" and hasattr(_cat, "SmallBodyCatalogue"):
                        rec = _cat.SmallBodyCatalogue(resolved_data / "jpl_sbdb_pinned.json").get(q)
                        a_au = float(rec["a_au"])
                        ecc = float(rec["e"])
                        per_yr = float(rec["period_yr"])
                        inc = float(rec["i_deg"])
                        node = float(rec["om_deg"])
                        argp = float(rec["w_deg"])
                        m0 = float(rec["ma_deg"])
                    elif cat_kind == "exoplanet" and hasattr(_cat, "ExoplanetCatalogue"):
                        rec = _cat.ExoplanetCatalogue(resolved_data / "exoplanets_pinned.npz").get(q)
                        a_au = float(rec["semi_major_au"])
                        ecc = float(rec["eccentricity"])
                        per_yr = float(rec["period_days"]) / DAYS_PER_JULIAN_YR
                        if "NASA Exoplanet Archive." not in summary["credits"]:
                            summary["credits"].append("Exoplanet data: NASA Exoplanet Archive.")
                    elif cat_kind == "satellite" and hasattr(_cat, "SatelliteCatalogue"):
                        rec = _cat.SatelliteCatalogue(resolved_data / "jpl_satellites_v1.npz").get(q, parent=b_cfg.get("parent"))
                        from sim_core.constants import AU_TO_KM
                        a_au = float(rec["a_km"]) / AU_TO_KM
                        ecc = float(rec["e"])
                        per_yr = float(rec["period_days"]) / DAYS_PER_JULIAN_YR
                        inc = float(rec["inc_deg"])
                        node = float(rec["node_deg"])
                        argp = float(rec["peri_deg"])
                        m0 = float(rec["M_deg"])

                xyz_au = _kepler_elements_to_xyz(t_yr, a_au, ecc, per_yr, inc, node, argp, m0)
                k_pos_au[:, idx, :] = xyz_au
                k_radii[b_name] = float(b_cfg.get("radius_units", 0.22))
                k_colors[b_name] = str(b_cfg.get("color_hex", "#FFD27D"))

                if b_cfg.get("orbit_ring", True) is False:
                    continue
                # Full closed ellipse sample for faint orbital ring
                t_orb = np.linspace(0.0, per_yr, 240, dtype=np.float64)
                ell_au = _kepler_elements_to_xyz(t_orb, a_au, ecc, per_yr, inc, node, argp, m0)
                ell_scene = _map_positions(scheme, ell_au, scale_params)
                ell_key = f"{prefix}_ellipse_{idx}_scene_xyz"
                npz_payload[ell_key] = ell_scene
                ellipses_scene[b_name] = ell_key

            scene_xyz = _map_positions(scheme, k_pos_au, scale_params)
            npz_payload[f"{prefix}_names"] = np.asarray(k_names)
            npz_payload[f"{prefix}_pos_au"] = k_pos_au
            npz_payload[f"{prefix}_scene_xyz"] = scene_xyz
            npz_payload[f"{prefix}_dist_au"] = np.linalg.norm(k_pos_au, axis=-1)
            for idx, b_name in enumerate(k_names):
                _register_body_anchor(anchor_map, vel_map, b_name, scene_xyz[:, idx, :])
                phys_pos_map[b_name.lower()] = k_pos_au[:, idx, :]
                # Kepler element frame depends on catalogue; untagged
                # on purpose so sky_dome fails loud instead of guessing.
                phys_frame_map.pop(b_name.lower(), None)
                summary[f"{b_name.lower().replace(' ', '_')}_dist_au"] = float(
                    np.linalg.norm(k_pos_au[-1, idx]))
                b_cfg = actor.bodies[idx]
                # DART proof: real period minutes ride in the body config
                # because period_yr is display-scaled; only the ratio of
                # the scaled periods matches the real period ratio.
                if b_cfg.get("period_minutes") is not None:
                    summary[f"{b_name.lower().replace(' ', '_')}_period_min"] = float(
                        b_cfg["period_minutes"])
                if ("dimorphos_before_period_min" in summary
                        and "dimorphos_after_period_min" in summary):
                    summary["dimorphos_period_delta_min"] = float(
                        summary["dimorphos_before_period_min"]
                        - summary["dimorphos_after_period_min"])
                phys_mass_map[b_name.lower()] = float(b_cfg.get("mass_msun", 1e-9))
                if n_frames >= 2 and abs(float(t_yr[-1] - t_yr[0])) > 1e-12:
                    phys_vel_map[b_name.lower()] = np.gradient(
                        k_pos_au[:, idx, :], t_yr, axis=0, edge_order=1
                    )
                else:
                    phys_vel_map[b_name.lower()] = np.zeros((n_frames, 3), dtype=np.float64)
                truth_events.extend(
                    _find_local_minima_events(
                        np.linalg.norm(k_pos_au[:, idx, :], axis=-1),
                        t_sec,
                        kind="periastron",
                        body_label=b_name,
                    )
                )

            actors_meta.append(
                {
                    "id": aid,
                    "kind": "kepler_bodies",
                    "names": k_names,
                    "names_key": f"{prefix}_names",
                    "pos_key": f"{prefix}_scene_xyz",
                    "ellipse_keys": ellipses_scene,
                    "radii_units": k_radii,
                    "colors": k_colors,
                    "trails": bool(actor.trails),
                    "trail_px": float(actor.trail_px),
                }
            )

        elif actor.kind == "nbody_group":
            from sim_core import catalogues as _cat
            from sim_core.constants import AU_TO_KM

            jpl = _open_ephemeris(resolved_data, actor.kernel)
            extra_radii: dict[str, float] = {}
            extra_colors: dict[str, str] = {}
            perturber_decl = None
            perturber_meta: dict[str, Any] | None = None
            try:
                b_names = ["Sun"] + [b for b in actor.bodies if b.strip().lower() != "sun"]
                p0_list, v0_list, masses = [], [], []
                sun_p0, sun_v0 = jpl.state_ssb("Sun", jd=actor.epoch_jd)
                for b in b_names:
                    pa, va = jpl.state_ssb(b, jd=actor.epoch_jd)
                    p0_list.append(pa)
                    v0_list.append(va)
                    canon = next(k for k in PLANET_MASSES_MSUN if k.lower() == b.strip().lower())
                    masses.append(PLANET_MASSES_MSUN[canon])

                for eb_idx, eb in enumerate(actor.extra_bodies):
                    eb_name = str(eb.get("name") or eb.get("query") or f"Extra_{eb_idx}")
                    if "radius_units" in eb:
                        extra_radii[eb_name] = float(eb["radius_units"])
                    if "color_hex" in eb:
                        extra_colors[eb_name] = str(eb["color_hex"])
                    mass_val = float(eb.get("mass_msun", 1e-18))

                    if "pos_au" in eb and "vel_au_yr" in eb:
                        pa = np.asarray(eb["pos_au"], dtype=np.float64)
                        va = np.asarray(eb["vel_au_yr"], dtype=np.float64)
                        if str(eb.get("frame", "heliocentric")).strip().lower() != "ssb":
                            pa = sun_p0 + pa
                            va = sun_v0 + va
                    elif eb.get("catalogue") == "sbdb":
                        rec = _cat.SmallBodyCatalogue(resolved_data / "jpl_sbdb_pinned.json").get(
                            str(eb.get("query", eb_name))
                        )
                        dt_yr = (float(actor.epoch_jd) - float(rec["epoch_jd"])) / DAYS_PER_JULIAN_YR
                        hp, hv = _kepler_state_vel_au_yr(
                            a_au=float(rec["a_au"]),
                            ecc=float(rec["e"]),
                            inc_deg=float(rec["i_deg"]),
                            node_deg=float(rec["om_deg"]),
                            argp_deg=float(rec["w_deg"]),
                            m0_deg=float(rec["ma_deg"]),
                            period_yr=float(rec["period_yr"]),
                            dt_yr=dt_yr,
                        )
                        pa = sun_p0 + _ecliptic_to_icrf(hp)
                        va = sun_v0 + _ecliptic_to_icrf(hv)
                    elif eb.get("catalogue") == "satellite":
                        sat_cat = _cat.SatelliteCatalogue(resolved_data / "jpl_satellites_v1.npz")
                        rec = sat_cat.get(str(eb.get("query", eb_name)), parent=eb.get("parent"))
                        dt_yr = (float(actor.epoch_jd) - sat_cat.epoch_jd) / DAYS_PER_JULIAN_YR
                        pp, pv = _kepler_state_vel_au_yr(
                            a_au=float(rec["a_km"]) / AU_TO_KM,
                            ecc=float(rec["e"]),
                            inc_deg=float(rec["inc_deg"]),
                            node_deg=float(rec["node_deg"]),
                            argp_deg=float(rec["peri_deg"]),
                            m0_deg=float(rec["M_deg"]),
                            period_yr=float(rec["period_days"]) / DAYS_PER_JULIAN_YR,
                            dt_yr=dt_yr,
                        )
                        parent_p, parent_v = jpl.state_ssb(str(rec["parent"]), jd=actor.epoch_jd)
                        pa = parent_p + _ecliptic_to_icrf(pp)
                        va = parent_v + _ecliptic_to_icrf(pv)
                        if "mass_msun" not in eb and float(rec.get("gm_km3_s2", 0.0)) > 0.0:
                            mass_val = float(rec["gm_km3_s2"]) / 1.32712440018e11
                    elif "semi_major_au" in eb:
                        a_au = float(eb["semi_major_au"])
                        per_yr = float(eb.get("period_yr", a_au ** 1.5))
                        hp, hv = _kepler_state_vel_au_yr(
                            a_au=a_au,
                            ecc=float(eb.get("eccentricity", 0.0)),
                            inc_deg=float(eb.get("inclination_deg", 0.0)),
                            node_deg=float(eb.get("node_deg", 0.0)),
                            argp_deg=float(eb.get("arg_peri_deg", 0.0)),
                            m0_deg=float(eb.get("m0_deg", 0.0)),
                            period_yr=per_yr,
                            dt_yr=0.0,
                        )
                        if str(eb.get("coord_frame", "ecliptic")).strip().lower() == "ecliptic":
                            hp = _ecliptic_to_icrf(hp)
                            hv = _ecliptic_to_icrf(hv)
                        pa = sun_p0 + hp
                        va = sun_v0 + hv
                    else:
                        raise ValueError(
                            f"nbody_group[{aid}] extra_bodies[{eb_idx}] must provide explicit "
                            "pos_au/vel_au_yr, semi_major_au, or catalogue in ('sbdb', 'satellite')"
                        )

                    b_names.append(eb_name)
                    p0_list.append(pa)
                    v0_list.append(va)
                    masses.append(mass_val)

                # Rig v6 Phase 4 part A: declarative pulsar perturber.
                # Heliocentric declaration, appended as a real body so
                # the group integration feels it; escape truth below
                # is computed from the integrated states.
                if getattr(actor, "perturber", None) is not None:
                    from sim_core.pulsar_perturber import (
                        PerturberDeclaration,
                    )

                    perturber_decl = PerturberDeclaration.from_mapping(
                        actor.perturber.model_dump())
                    known = {nm.strip().lower() for nm in b_names}
                    if perturber_decl.name.strip().lower() in known:
                        raise ValueError(
                            f"nbody_group[{aid}] perturber name "
                            f"{perturber_decl.name!r} collides with a body")
                    for tracked_name in perturber_decl.tracked_bodies:
                        if tracked_name.strip().lower() not in known:
                            raise ValueError(
                                f"nbody_group[{aid}] perturber tracked "
                                f"body {tracked_name!r} is not in the "
                                f"group {b_names}")
                    p_rel, v_rel = perturber_decl.state_relative_primary()
                    extra_radii[perturber_decl.name] = float(
                        perturber_decl.radius_units)
                    extra_colors[perturber_decl.name] = str(
                        perturber_decl.color_hex)
                    b_names.append(perturber_decl.name)
                    p0_list.append(sun_p0 + p_rel)
                    v0_list.append(sun_v0 + v_rel)
                    masses.append(float(perturber_decl.mass_msun))
            finally:
                jpl.close()
            physics_map: dict[int, PrimaryPhysics] = {}
            if actor.primary_physics:
                name_to_idx = {nm.strip().lower(): i for i, nm in enumerate(b_names)}
                for body_key, pcfg in actor.primary_physics.items():
                    b_low = body_key.strip().lower()
                    if b_low not in name_to_idx:
                        raise ValueError(
                            f"nbody_group[{aid}] primary_physics references unknown body '{body_key}'"
                        )
                    b_i = name_to_idx[b_low]
                    physics_map[b_i] = PrimaryPhysics(
                        j2=float(pcfg.get("j2", 0.0)),
                        radius=float(pcfg.get("radius_au", pcfg.get("radius", 0.0))),
                        pn1=bool(pcfg.get("pn1", False)),
                    )

            pos0_arr = np.stack(p0_list, axis=0)
            vel0_arr = np.stack(v0_list, axis=0)
            masses_arr = np.asarray(masses, dtype=np.float64)
            dt_grid = t_yr - t_yr[0]
            if actor.method in ("ias15", "dop853"):
                sim = integrate_adaptive_at_times(
                    pos0_arr,
                    vel0_arr,
                    masses_arr,
                    dt_grid,
                    method=actor.method,
                    physics=physics_map or None,
                    rtol=float(actor.rtol),
                    atol=float(actor.atol),
                )
            else:
                sim = integrate_nbody_at_times(
                    pos0_arr,
                    vel0_arr,
                    masses_arr,
                    dt_grid,
                    max_dt_yr=actor.max_dt_yr,
                    method=actor.method,
                )
            helio_au = sim["pos"] - sim["pos"][:, 0:1, :]
            helio_vel = sim["vel"] - sim["vel"][:, 0:1, :]
            scene_xyz = _map_positions(scheme, helio_au, scale_params)
            npz_payload[f"{prefix}_names"] = np.asarray(b_names)
            npz_payload[f"{prefix}_pos_au"] = helio_au
            npz_payload[f"{prefix}_scene_xyz"] = scene_xyz
            npz_payload["energy_drift_max"] = np.asarray(sim["max_energy_drift"], dtype=np.float64)
            npz_payload["angmom_drift_max"] = np.asarray(sim["max_angmom_drift"], dtype=np.float64)
            summary["energy_drift_max"] = float(sim["max_energy_drift"])
            summary["angmom_drift_max"] = float(sim["max_angmom_drift"])
            if "n_steps" in sim:
                summary[f"nbody_{aid}_n_steps"] = float(sim["n_steps"])
                summary[f"nbody_{aid}_min_step_yr"] = float(sim["min_step"])
                summary[f"nbody_{aid}_max_step_yr"] = float(sim["max_step"])
            if perturber_decl is not None:
                # Escape truth from the integrated SSB states (primary
                # is index 0, the Sun). The per-body 1D eccentricity
                # keys are the later sparkline truth_key targets; the
                # threshold scalar is its escape line at e = 1.
                from sim_core.pulsar_perturber import (
                    atnf_truth_summary,
                    escape_truth,
                    load_atnf_record,
                )

                name_to_idx = {
                    nm.strip().lower(): i for i, nm in enumerate(b_names)}
                tracked_idx = [
                    name_to_idx[b.strip().lower()]
                    for b in perturber_decl.tracked_bodies]
                esc = escape_truth(
                    sim["pos"], sim["vel"], masses_arr, b_names,
                    primary_index=0, tracked_indices=tracked_idx)
                npz_payload[f"{prefix}_eccentricity"] = esc["eccentricity"]
                npz_payload[f"{prefix}_specific_energy"] = \
                    esc["specific_energy"]
                npz_payload[f"{prefix}_escaped"] = esc["escaped"]
                npz_payload[f"{prefix}_escape_count_live"] = \
                    esc["escape_count_live"]
                npz_payload[f"{prefix}_escape_count_cumulative"] = \
                    esc["escape_count_cumulative"]
                npz_payload[f"{prefix}_eccentricity_tracked_names"] = \
                    np.asarray(esc["tracked_names"])
                npz_payload[f"{prefix}_eccentricity_escape_threshold"] = \
                    np.asarray(
                        esc["eccentricity_escape_threshold"],
                        dtype=np.float64)
                ecc_keys: dict[str, str] = {}
                for j, tracked_name in enumerate(esc["tracked_names"]):
                    slug = tracked_name.strip().lower().replace(" ", "_")
                    key = f"{prefix}_eccentricity_{slug}"
                    npz_payload[key] = esc["eccentricity"][:, j]
                    ecc_keys[tracked_name] = key
                esc_summary = esc["summary"]
                summary[f"nbody_{aid}_perturber_name"] = perturber_decl.name
                summary[f"nbody_{aid}_perturber_mass_msun"] = float(
                    perturber_decl.mass_msun)
                summary[f"nbody_{aid}_perturber_hypothetical"] = True
                summary[f"nbody_{aid}_perturber_card1_text"] = \
                    perturber_decl.card1_text
                summary[f"nbody_{aid}_escape_count_live_final"] = \
                    esc_summary["escape_count_live_final"]
                summary[f"nbody_{aid}_escape_count_live_max"] = \
                    esc_summary["escape_count_live_max"]
                summary[f"nbody_{aid}_escape_count_cumulative_final"] = \
                    esc_summary["escape_count_cumulative_final"]
                summary[f"nbody_{aid}_escaped_final"] = \
                    esc_summary["escaped_final"]
                summary[f"nbody_{aid}_ever_escaped"] = \
                    esc_summary["ever_escaped"]
                summary[f"nbody_{aid}_first_escape_frame"] = \
                    esc_summary["first_escape_frame"]
                summary[f"nbody_{aid}_eccentricity_escape_threshold"] = \
                    esc_summary["eccentricity_escape_threshold"]
                for tracked_name in esc["tracked_names"]:
                    slug = tracked_name.strip().lower().replace(" ", "_")
                    for suffix in ("initial", "final", "max"):
                        summary[
                            f"nbody_{aid}_eccentricity_{slug}_{suffix}"] = \
                            esc_summary[f"eccentricity_{suffix}"][
                                tracked_name]
                atnf_path = Path(resolved_data) / "atnf_pulsar_pinned.json"
                summary.update(atnf_truth_summary(
                    load_atnf_record(atnf_path)
                    if atnf_path.exists() else None))
                perturber_meta = {
                    "name": perturber_decl.name,
                    "mass_msun": float(perturber_decl.mass_msun),
                    "hypothetical": True,
                    "card1_text": perturber_decl.card1_text,
                    "tracked_bodies": list(perturber_decl.tracked_bodies),
                    "eccentricity_escape_threshold":
                        esc["eccentricity_escape_threshold"],
                    "eccentricity_keys": ecc_keys,
                    "escape_count_live_key":
                        f"{prefix}_escape_count_live",
                    "escape_count_cumulative_key":
                        f"{prefix}_escape_count_cumulative",
                }
                credit = (
                    "Pulsar data: ATNF Pulsar Catalogue "
                    f"v{summary['atnf_catalogue_version']} "
                    "(Manchester et al. 2005).")
                if credit not in summary["credits"]:
                    summary["credits"].append(credit)
            for idx, b_name in enumerate(b_names):
                _register_body_anchor(anchor_map, vel_map, b_name, scene_xyz[:, idx, :])
                phys_pos_map[b_name.lower()] = helio_au[:, idx, :]
                # N-body seeds are ICRF equatorial (state_ssb).
                phys_frame_map[b_name.lower()] = "equatorial"
                phys_vel_map[b_name.lower()] = helio_vel[:, idx, :]
                phys_mass_map[b_name.lower()] = float(masses_arr[idx])
                if idx in physics_map:
                    phys_physics_map[b_name.lower()] = physics_map[idx]
                if b_name.lower() == "sun":
                    sun_scene_xyz = scene_xyz[:, idx, :]
                else:
                    truth_events.extend(
                        _find_local_minima_events(
                            np.linalg.norm(helio_au[:, idx, :], axis=-1),
                            t_sec,
                            kind="periastron",
                            body_label=b_name,
                        )
                    )
            for i in range(1, len(b_names)):
                for j in range(i + 1, len(b_names)):
                    pair_dist = np.linalg.norm(helio_au[:, i, :] - helio_au[:, j, :], axis=-1)
                    d_min = float(np.min(pair_dist))
                    d_max = float(np.max(pair_dist))
                    if d_max > 1e-12 and d_min < 0.25 * d_max:
                        truth_events.extend(
                            _find_local_minima_events(
                                pair_dist,
                                t_sec,
                                kind="closest_approach",
                                body_label=f"{b_names[i]}-{b_names[j]}",
                            )
                        )
            radii = {
                b: extra_radii.get(b, _DEFAULT_BODY_RADII.get(b.lower(), 0.22))
                for b in b_names
            }
            nbody_meta: dict[str, Any] = {
                "id": aid,
                "kind": "nbody_group",
                "method": actor.method,
                "names": b_names,
                "names_key": f"{prefix}_names",
                "pos_key": f"{prefix}_scene_xyz",
                "radii_units": radii,
                "colors": extra_colors,
                "trails": bool(actor.trails),
            }
            if perturber_meta is not None:
                nbody_meta["perturber"] = perturber_meta
            actors_meta.append(nbody_meta)
            if "Ephemerides: NASA JPL." not in summary["credits"]:
                summary["credits"].append("Ephemerides: NASA JPL.")

        elif actor.kind == "particle_swarm":
            rng = np.random.default_rng(int(actor.seed))
            cnt = int(actor.count)
            if actor.distribution == "ring":
                ang = rng.uniform(0.0, 2.0 * math.pi, size=cnt)
                rad = rng.uniform(actor.inner_radius_units, actor.outer_radius_units, size=cnt)
                z_off = rng.normal(0.0, 0.04 * actor.outer_radius_units, size=cnt)
                offsets = np.column_stack([rad * np.cos(ang), rad * np.sin(ang), z_off]).astype(np.float32)
                parent_xyz = anchor_map.get(actor.parent_body.lower(), np.zeros((n_frames, 3), dtype=np.float64))
                npz_payload[f"{prefix}_offsets_xyz"] = offsets
                npz_payload[f"{prefix}_parent_xyz"] = parent_xyz.astype(np.float32)
                actors_meta.append(
                    {
                        "id": aid,
                        "kind": "particle_swarm",
                        "distribution": "ring",
                        "count": cnt,
                        "seed": int(actor.seed),
                        "offsets_key": f"{prefix}_offsets_xyz",
                        "parent_key": f"{prefix}_parent_xyz",
                        "color_hex": actor.color_hex,
                    }
                )
            else:
                mass_lookup = {k.lower(): float(v) for k, v in PLANET_MASSES_MSUN.items()}
                req_bodies: list[str] = []
                if actor.massive_bodies:
                    req_bodies.extend(actor.massive_bodies)
                else:
                    if "sun" in phys_pos_map and actor.parent_body.strip().lower() != "sun":
                        req_bodies.append("Sun")
                    req_bodies.append(actor.parent_body)
                    if actor.secondary_body:
                        req_bodies.append(actor.secondary_body)
                m_names: list[str] = []
                seen_m: set[str] = set()
                for b_nm in req_bodies:
                    b_low = b_nm.strip().lower()
                    if b_low not in seen_m:
                        seen_m.add(b_low)
                        m_names.append(b_nm.strip())
                m_names = m_names[:16]

                pos_m_list, vel_m_list, mass_m_list = [], [], []
                physics_m: dict[int, PrimaryPhysics] = {}
                for m_i, b_nm in enumerate(m_names):
                    b_low = b_nm.lower()
                    if b_low in phys_pos_map:
                        pos_m_list.append(phys_pos_map[b_low][0])
                    elif b_low == "sun":
                        pos_m_list.append(np.zeros(3, dtype=np.float64))
                    else:
                        raise ValueError(
                            f"particle_swarm[{aid}] references unknown massive body '{b_nm}'"
                        )
                    if b_low in phys_vel_map:
                        vel_m_list.append(phys_vel_map[b_low][0])
                    elif b_low == "sun":
                        vel_m_list.append(np.zeros(3, dtype=np.float64))
                    else:
                        vel_m_list.append(np.zeros(3, dtype=np.float64))
                    mass_m_list.append(
                        phys_mass_map.get(b_low, mass_lookup.get(b_low, 1.0 if b_low == "sun" else 1e-9))
                    )
                    if b_low in phys_physics_map:
                        physics_m[m_i] = phys_physics_map[b_low]

                pos_m0 = np.stack(pos_m_list, axis=0)
                vel_m0 = np.stack(vel_m_list, axis=0)
                masses_m = np.asarray(mass_m_list, dtype=np.float64)
                p_low = actor.parent_body.strip().lower()
                p_idx = next(i for i, nm in enumerate(m_names) if nm.lower() == p_low)
                if actor.secondary_body:
                    s_low = actor.secondary_body.strip().lower()
                    s_idx = next(i for i, nm in enumerate(m_names) if nm.lower() == s_low)
                else:
                    s_idx = 1 if len(m_names) > 1 else 0

                mu_p = G_AU_YR_MSUN * float(masses_m[p_idx])
                if actor.distribution == "roche_ellipsoid":
                    ppos0, pvel0 = sample_roche_rubble(
                        rng,
                        cnt,
                        pos_m0[p_idx],
                        pos_m0[s_idx],
                        vel_m0[s_idx],
                        float(masses_m[p_idx]),
                        float(masses_m[s_idx]),
                        dispersion=float(actor.dispersion),
                    )
                elif actor.distribution == "tidal_envelope":
                    ppos0, pvel0 = sample_tidal_envelope(
                        rng,
                        cnt,
                        pos_m0[p_idx],
                        vel_m0[p_idx],
                        radius=float(actor.radius_au),
                        stretch=float(actor.stretch),
                        dispersion=float(actor.dispersion),
                    )
                elif actor.distribution == "resonant_belt":
                    a_c = (
                        float(actor.a_center_au)
                        if actor.a_center_au is not None
                        else 0.5 * (float(actor.inner_radius_units) + float(actor.outer_radius_units))
                    )
                    e_mx = float(actor.e_max) if actor.e_max is not None else 0.15
                    ppos0, pvel0 = sample_resonant_belt(
                        rng,
                        cnt,
                        mu_p,
                        a_center=a_c,
                        a_rel_width=float(actor.a_rel_width),
                        e_max=e_mx,
                        incl_max_deg=float(actor.incl_max_deg),
                    )
                    ppos0 = ppos0 + pos_m0[p_idx][None, :]
                    pvel0 = pvel0 + vel_m0[p_idx][None, :]
                elif actor.distribution == "lagrange":
                    ppos0, pvel0 = sample_lagrange_cloud(
                        rng,
                        cnt,
                        pos_m0[p_idx],
                        vel_m0[p_idx],
                        pos_m0[s_idx],
                        vel_m0[s_idx],
                        side=int(actor.lagrange_side),
                        spread_frac=float(actor.spread_frac),
                    )
                elif actor.distribution == "shell":
                    q_mn = float(actor.q_min_au) if actor.q_min_au is not None else float(actor.inner_radius_units)
                    q_mx = (
                        float(actor.q_max_au)
                        if actor.q_max_au is not None
                        else max(float(actor.outer_radius_units), q_mn + 0.1)
                    )
                    e_mn = float(actor.e_min) if actor.e_min is not None else 0.9
                    e_mx = float(actor.e_max) if actor.e_max is not None else 0.999
                    ppos0, pvel0 = sample_comet_shell(
                        rng, cnt, mu_p, q_min=q_mn, q_max=q_mx, e_min=e_mn, e_max=e_mx
                    )
                    ppos0 = ppos0 + pos_m0[p_idx][None, :]
                    pvel0 = pvel0 + vel_m0[p_idx][None, :]
                else:
                    raise ValueError(f"Unsupported particle_swarm distribution '{actor.distribution}'")

                p_sim = integrate_test_particles(
                    pos_m0,
                    vel_m0,
                    masses_m,
                    ppos0,
                    pvel0,
                    t_yr - t_yr[0],
                    method=actor.method,
                    softening=float(actor.softening_au),
                    physics=physics_m or None,
                    substeps_per_interval=int(actor.substeps_per_interval),
                )
                p_helio = p_sim["pos"]
                if m_names[0].lower() == "sun":
                    p_helio = p_helio - p_sim["massive_pos"][:, 0:1, :]
                p_scene = _map_positions(scheme, p_helio, scale_params)
                p_fname = f"particles_{aid}.npz"
                export_particles_npz(
                    out_path / p_fname, p_scene, pos_dtype=actor.pos_dtype
                )
                integrated_particle_swarms[aid] = {
                    "scene_pos": p_scene,
                    "pos_dtype": actor.pos_dtype,
                    "path": out_path / p_fname,
                }
                actors_meta.append(
                    {
                        "id": aid,
                        "kind": "particle_swarm",
                        "distribution": actor.distribution,
                        "count": cnt,
                        "seed": int(actor.seed),
                        "particles_file": p_fname,
                        "point_radius": float(actor.point_radius),
                        "emission_strength": float(actor.emission_strength),
                        "color_hex": actor.color_hex,
                    }
                )

        elif actor.kind == "star_field_6d":
            hyg = HYGCatalogue(resolved_data / "hyg_v44.csv.gz")
            r0_kpc = float(actor.r0_kpc)
            if actor.tracked_stars:
                sun_p0, sun_v0, _ = sun_galactocentric_state(r0_kpc=r0_kpc)
                recs = [hyg.get_star(name, r0_kpc=r0_kpc, source=actor.source) for name in actor.tracked_stars]
                pos0 = np.stack([sun_p0] + [r.gc_pos_kpc for r in recs], axis=0)
                vel0 = np.stack([sun_v0] + [r.gc_vel_kpc_myr for r in recs], axis=0)
                pot = MilkyWayPotential()
                gal_sim = integrate_galactic_orbits(pos0, vel0, (t_yr - t_yr[0]) / 1e6, potential=pot, max_dt_myr=0.02, method="verlet")
                mapped = apply_scale_map(scheme, sun_gc_kpc=gal_sim["pos_kpc"][:, 0, :], bodies_gc_kpc=gal_sim["pos_kpc"][:, 1:, :], **scale_params)
                npz_payload[f"{prefix}_names"] = np.asarray(actor.tracked_stars)
                npz_payload[f"{prefix}_scene_xyz"] = mapped["bodies_scene_xyz"]
                npz_payload[f"{prefix}_sun_scene_xyz"] = mapped["sun_scene_xyz"]
                npz_payload["tracked_names"] = npz_payload[f"{prefix}_names"]
                npz_payload["tracked_scene_xyz"] = mapped["bodies_scene_xyz"]
                npz_payload["energy_drift_max"] = np.asarray(gal_sim["max_energy_drift"], dtype=np.float64)
                npz_payload["angmom_drift_max"] = np.asarray(gal_sim["max_lz_drift"], dtype=np.float64)
                sun_scene_xyz = mapped["sun_scene_xyz"]
                _register_body_anchor(anchor_map, vel_map, "sun", sun_scene_xyz)
                for idx, sname in enumerate(actor.tracked_stars):
                    _register_body_anchor(anchor_map, vel_map, sname, mapped["bodies_scene_xyz"][:, idx, :])
                tracked_stars_all.extend(actor.tracked_stars)
                local_frame = LocalGalacticFrame(r0_pc=r0_kpc * 1000.0)
                omega_gal = local_frame.angular_rate_rad_per_myr()

            if actor.max_bg_stars > 0:
                hyg_slice = load_hyg_slice(hyg, max_dist_ly=2000.0, max_absmag=1.5, max_stars=int(actor.max_bg_stars))
                bg_pos = hyg_slice["pos_pc"]
                if len(bg_pos) > 0:
                    bg_icrs = SkyCoord(x=bg_pos[:, 0] * u.pc, y=bg_pos[:, 1] * u.pc, z=bg_pos[:, 2] * u.pc, representation_type="cartesian", frame="icrs")
                    bg_gc = bg_icrs.transform_to(Galactocentric(galcen_distance=r0_kpc * u.kpc)).cartesian.xyz.to(u.kpc).value.T
                    bg_scene = apply_scale_map(scheme, sun_gc_kpc=np.zeros((1, 3)), bodies_gc_kpc=bg_gc[None, :, :], **scale_params)["bodies_scene_xyz"][0]
                else:
                    bg_scene = np.zeros((0, 3), dtype=np.float64)
                np.savez_compressed(
                    out_path / "bg_stars_hyg.npz",
                    hyg_id=hyg_slice["hyg_id"],
                    scene_xyz=bg_scene.astype(np.float32),
                    dist_ly=hyg_slice["dist_ly"].astype(np.float32),
                    mag=hyg_slice["mag"].astype(np.float32),
                    absmag=hyg_slice["absmag"].astype(np.float32),
                    ci=hyg_slice["ci"].astype(np.float32),
                )
            actors_meta.append(
                {
                    "id": aid,
                    "kind": "star_field_6d",
                    "tracked_stars": list(actor.tracked_stars),
                    "names_key": f"{prefix}_names" if actor.tracked_stars else None,
                    "pos_key": f"{prefix}_scene_xyz" if actor.tracked_stars else None,
                    "source": actor.source,
                }
            )
            if actor.binaries:
                from sim_core.catalogues import BinaryStarCatalogue

                bin_cat = BinaryStarCatalogue(resolved_data / "binaries_pinned.json")
                for b_query in actor.binaries:
                    rec = bin_cat.get(b_query)
                    rel_au = bin_cat.relative_orbit_au(b_query, t_yr - t_yr[0])
                    m_a = float(rec["mass_a_msun"])
                    m_b = float(rec["mass_b_msun"])
                    m_tot = max(m_a + m_b, 1e-12)
                    pos_a_au = -(m_b / m_tot) * rel_au
                    pos_b_au = (m_a / m_tot) * rel_au
                    pair_au = np.stack([pos_a_au, pos_b_au], axis=1)
                    if scheme in ("solar_system_log_v1", "linear_v1", "gravity_sheet_v1"):
                        bin_scene = _map_positions(scheme, pair_au, scale_params)
                    else:
                        base_bary = anchor_map.get(
                            b_query.strip().lower(),
                            anchor_map.get(rec["primary"].strip().lower(), np.zeros((n_frames, 3), dtype=np.float64)),
                        )
                        bin_scene = base_bary[:, None, :] + pair_au * 0.1
                    b_slug = "".join(c if c.isalnum() else "_" for c in b_query.lower()).strip("_")
                    b_names_pair = [str(rec["primary"]), str(rec["secondary"])]
                    b_names_key = f"{prefix}_binary_{b_slug}_names"
                    b_pos_key = f"{prefix}_binary_{b_slug}_scene_xyz"
                    npz_payload[b_names_key] = np.asarray(b_names_pair)
                    npz_payload[f"{prefix}_binary_{b_slug}_rel_au"] = rel_au
                    npz_payload[b_pos_key] = bin_scene
                    _register_body_anchor(anchor_map, vel_map, b_names_pair[0], bin_scene[:, 0, :])
                    _register_body_anchor(anchor_map, vel_map, b_names_pair[1], bin_scene[:, 1, :])
                    _register_body_anchor(anchor_map, vel_map, b_query, 0.5 * (bin_scene[:, 0, :] + bin_scene[:, 1, :]))
                    phys_pos_map[b_names_pair[0].lower()] = pos_a_au
                    phys_pos_map[b_names_pair[1].lower()] = pos_b_au
                    phys_frame_map.pop(b_names_pair[0].lower(), None)
                    phys_frame_map.pop(b_names_pair[1].lower(), None)
                    actors_meta.append(
                        {
                            "id": f"{aid}_binary_{b_slug}",
                            "kind": "star_field_6d",
                            "names": b_names_pair,
                            "names_key": b_names_key,
                            "pos_key": b_pos_key,
                            "radii_units": {b_names_pair[0]: 0.30, b_names_pair[1]: 0.24},
                            "trails": True,
                            "source": actor.source,
                        }
                    )
            if "Star data: HYG Database (Astronexus), CC BY-SA 4.0." not in summary["credits"]:
                summary["credits"].append("Star data: HYG Database (Astronexus), CC BY-SA 4.0.")

        elif actor.kind == "potential_sheet":
            wells_meta: list[dict[str, Any]] = []
            u_ramp = np.linspace(0.0, 1.0, n_frames, dtype=np.float64)
            for w_idx, w in enumerate(actor.wells):
                wname = str(w.get("name", f"well_{w_idx}"))
                w0 = float(w.get("W_start", w.get("W", 2.0)))
                w1 = float(w.get("W_end", w0))
                e0 = float(w.get("eps_start", w.get("eps", 1.0)))
                e1 = float(w.get("eps_end", e0))
                rcut = float(w.get("r_cut", 8.0))
                x0 = float(w.get("x", 0.0))
                y0 = float(w.get("y", 0.0))
                w_arr = w0 + (w1 - w0) * u_ramp
                e_arr = e0 + (e1 - e0) * u_ramp
                npz_payload[f"well_W_{wname}"] = w_arr
                npz_payload[f"well_eps_{wname}"] = e_arr
                npz_payload[f"well_rcut_{wname}"] = np.full(n_frames, rcut, dtype=np.float64)
                wells_meta.append(
                    {
                        "name": wname,
                        "x": x0,
                        "y": y0,
                        "W": w0,
                        "eps": e0,
                        "r_cut": rcut,
                        "W_key": f"well_W_{wname}",
                        "eps_key": f"well_eps_{wname}",
                        "rcut_key": f"well_rcut_{wname}",
                    }
                )
            actors_meta.append(
                {
                    "id": aid,
                    "kind": "potential_sheet",
                    "palette": actor.palette,
                    "grid_lines": bool(actor.grid_lines),
                    "contour_lines": bool(actor.contour_lines),
                    "grid_res": int(actor.grid_res),
                    "half_extent_units": float(actor.half_extent_units),
                    "wells": wells_meta,
                }
            )

        elif actor.kind == "reference_geometry":
            c_xyz = anchor_map.get((actor.center_body or "origin").lower(), np.zeros((n_frames, 3), dtype=np.float64))
            npz_payload[f"{prefix}_center_xyz"] = c_xyz
            tgt_key = None
            if actor.target_body and actor.target_body.lower() in anchor_map:
                npz_payload[f"{prefix}_target_xyz"] = anchor_map[actor.target_body.lower()]
                tgt_key = f"{prefix}_target_xyz"
            actors_meta.append(
                {
                    "id": aid,
                    "kind": "reference_geometry",
                    "geom_type": actor.geom_type,
                    "center_key": f"{prefix}_center_xyz",
                    "target_key": tgt_key,
                    "radius_units": float(actor.radius_units),
                    "color_hex": actor.color_hex,
                    "alpha": float(actor.alpha),
                    "dash_length": float(actor.dash_length),
                    "gap_length": float(actor.gap_length),
                    "angle_start_deg": float(actor.angle_start_deg),
                    "angle_end_deg": float(actor.angle_end_deg),
                    "label": actor.label,
                }
            )

        elif actor.kind == "body_vectors":
            from sim_core import orientation as iau_orient

            b_low = actor.body.strip().lower()
            b_xyz = anchor_map.get(b_low, np.zeros((n_frames, 3), dtype=np.float64))
            jd_vec = body_jd_map.get(
                b_low,
                tc["jd"] if "jd" in tc else (2451545.0 + (t_yr - t_yr[0]) * DAYS_PER_JULIAN_YR),
            )
            dirs = np.zeros((n_frames, 3), dtype=np.float64)
            vkind = actor.vector_kind
            if actor.custom_vec is not None or vkind == "custom":
                v = np.asarray(actor.custom_vec if actor.custom_vec is not None else (0.0, 0.0, 1.0), dtype=np.float64)
                dirs[:] = v / max(float(np.linalg.norm(v)), 1e-12)
            elif vkind == "spin_pole":
                if b_low in iau_orient.IAU_ELEMENTS:
                    for f_idx, jd_val in enumerate(jd_vec):
                        dirs[f_idx] = iau_orient.spin_vector(actor.body, float(jd_val))
                else:
                    dirs[:, 2] = 1.0
            elif vkind == "meridian":
                if b_low in body_rot_map:
                    dirs[:] = body_rot_map[b_low][:, :, 0]
                elif b_low in iau_orient.IAU_ELEMENTS:
                    for f_idx, jd_val in enumerate(jd_vec):
                        dirs[f_idx] = iau_orient.rotation_matrix(actor.body, float(jd_val))[:, 0]
                else:
                    dirs[:, 0] = 1.0
            elif vkind == "subsolar":
                raw_vecs = -phys_pos_map[b_low] if b_low in phys_pos_map else (sun_scene_xyz - b_xyz)
                norms = np.linalg.norm(raw_vecs, axis=-1, keepdims=True)
                dirs = np.where(norms > 1e-12, raw_vecs / np.maximum(norms, 1e-12), np.array([1.0, 0.0, 0.0]))
            elif vkind == "velocity":
                if b_low in phys_vel_map:
                    raw_vel = phys_vel_map[b_low]
                elif n_frames >= 2 and abs(float(t_sec[-1] - t_sec[0])) > 1e-12:
                    raw_vel = np.gradient(b_xyz, t_sec, axis=0, edge_order=1)
                else:
                    raw_vel = np.tile(np.array([1.0, 0.0, 0.0]), (n_frames, 1))
                norms = np.linalg.norm(raw_vel, axis=-1, keepdims=True)
                dirs = np.where(norms > 1e-12, raw_vel / np.maximum(norms, 1e-12), np.array([1.0, 0.0, 0.0]))
            elif actor.target_body and actor.target_body.lower() in anchor_map:
                diff = anchor_map[actor.target_body.lower()] - b_xyz
                norms = np.maximum(np.linalg.norm(diff, axis=-1, keepdims=True), 1e-12)
                dirs = diff / norms
            else:
                dirs[:, 2] = 1.0
            npz_payload[f"{prefix}_origin_xyz"] = b_xyz
            npz_payload[f"{prefix}_dir_xyz"] = dirs
            actors_meta.append(
                {
                    "id": aid,
                    "kind": "body_vectors",
                    "body": actor.body,
                    "vector_kind": actor.vector_kind,
                    "origin_key": f"{prefix}_origin_xyz",
                    "dir_key": f"{prefix}_dir_xyz",
                    "length_units": float(actor.length_units),
                    "color_hex": actor.color_hex,
                    "label": actor.label,
                }
            )

        elif actor.kind == "trajectory_bodies":
            from sim_core.trajectory import conic_state, interpolate_state, load_pinned_trajectory

            t_names: list[str] = []
            t_pos_au = np.zeros((n_frames, len(actor.bodies), 3), dtype=np.float64)
            t_radii: dict[str, float] = {}
            t_colors: dict[str, str] = {}
            t_frames: dict[str, str] = {}
            mu_sun = 4.0 * np.pi ** 2  # AU^3 / yr^2
            for idx, b_cfg in enumerate(actor.bodies):
                b_name = str(b_cfg.get("name", f"Body_{idx}"))
                t_names.append(b_name)
                if b_cfg.get("pinned_path"):
                    table = load_pinned_trajectory(resolved_data / str(b_cfg["pinned_path"]))
                    meta_frame = str(table.get("meta", {}).get("frame", "") or "")
                    spec_frame = str(b_cfg.get("pinned_frame", "") or "")
                    if meta_frame and spec_frame and meta_frame != spec_frame:
                        raise ValueError(
                            f"pinned table frame {meta_frame!r} conflicts "
                            f"with spec pinned_frame {spec_frame!r} for "
                            f"{b_name}")
                    t_frames[b_name] = spec_frame or meta_frame or "equatorial"
                    jd_arr = tc["jd"] if "jd" in tc else (
                        float(b_cfg.get("epoch_jd", 2451545.0)) + (t_yr - t_yr[0]) * DAYS_PER_JULIAN_YR)
                    from sim_core.constants import AU_TO_KM as _AU_KM
                    for f_idx, jd_val in enumerate(jd_arr):
                        pos_km, _vel = interpolate_state(table, float(jd_val))
                        t_pos_au[f_idx, idx, :] = np.asarray(pos_km) / _AU_KM
                else:
                    a_au = float(b_cfg.get("semi_major_au", 1.0))
                    ecc = float(b_cfg.get("eccentricity", 0.0))
                    mu = float(b_cfg.get("mu_au3_yr2", mu_sun))
                    n_rad_yr = np.sqrt(mu / abs(a_au) ** 3)
                    m0 = np.radians(float(b_cfg.get("m0_deg", 0.0)))
                    mean_anom = m0 + n_rad_yr * (t_yr - t_yr[0])
                    for f_idx, m_val in enumerate(mean_anom):
                        pos, _vel = conic_state(
                            a_au, ecc,
                            float(b_cfg.get("inclination_deg", 0.0)),
                            float(b_cfg.get("node_deg", 0.0)),
                            float(b_cfg.get("arg_peri_deg", 0.0)),
                            float(m_val), mu)
                        t_pos_au[f_idx, idx, :] = np.asarray(pos)
                t_radii[b_name] = float(b_cfg.get("radius_units", 0.22))
                t_colors[b_name] = str(b_cfg.get("color_hex", "#FFD27D"))
            # Parent bodies (Rig v5 review fix): a body with `parent`
            # names an earlier body in this actor; its conic is the
            # offset from the parent (Cassini around Saturn, not a
            # second heliocentric conic 11 AU from Saturn). Truth
            # positions are parent plus offset. `display_orbit_units`
            # redraws the scene offset at a declared display radius,
            # because the log scale map crushes a real Saturn orbit
            # to invisibility; direction stays the baked direction.
            parent_offsets: dict[int, tuple[int, Any]] = {}
            for idx, b_cfg in enumerate(actor.bodies):
                parent_name = b_cfg.get("parent")
                if not parent_name:
                    continue
                if str(parent_name) not in t_names:
                    raise ValueError(
                        f"trajectory body {t_names[idx]!r} parent "
                        f"{parent_name!r} must be an earlier body in "
                        f"the same actor; have {t_names}")
                p_idx = t_names.index(str(parent_name))
                if b_cfg.get("pinned_path"):
                    raise ValueError(
                        f"trajectory body {t_names[idx]!r} has parent and "
                        "pinned_path; pinned positions are absolute, not "
                        "parent offsets")
                parent_cfg = actor.bodies[p_idx]
                if parent_cfg.get("pinned_path") and t_frames.get(
                        str(parent_name), "equatorial") != "ecliptic":
                    raise ValueError(
                        f"conic child {t_names[idx]!r} is ecliptic but "
                        f"parent {parent_name!r} pinned frame is "
                        f"{t_frames.get(str(parent_name))!r}; frames "
                        "must match")
                offset = t_pos_au[:, idx, :].copy()
                parent_offsets[idx] = (p_idx, offset)
                t_pos_au[:, idx, :] = t_pos_au[:, p_idx, :] + offset
                dists = np.linalg.norm(offset, axis=-1)
                key = t_names[idx].lower().replace(" ", "_")
                summary[f"{key}_parent_dist_au"] = float(dists[-1])
                summary[f"{key}_parent_dist_max_au"] = float(dists.max())
                summary[f"{key}_parent"] = str(parent_name)
            scene_xyz = _map_positions(scheme, t_pos_au, scale_params)
            for idx, (p_idx, offset) in parent_offsets.items():
                disp = actor.bodies[idx].get("display_orbit_units")
                if disp:
                    norms = np.maximum(
                        np.linalg.norm(offset, axis=-1, keepdims=True), 1e-12)
                    scene_xyz[:, idx, :] = (
                        scene_xyz[:, p_idx, :]
                        + offset / norms * float(disp))
            npz_payload[f"{prefix}_names"] = np.asarray(t_names)
            npz_payload[f"{prefix}_pos_au"] = t_pos_au
            npz_payload[f"{prefix}_scene_xyz"] = scene_xyz
            npz_payload[f"{prefix}_dist_au"] = np.linalg.norm(t_pos_au, axis=-1)
            for idx, b_name in enumerate(t_names):
                _register_body_anchor(anchor_map, vel_map, b_name, scene_xyz[:, idx, :])
                phys_pos_map[b_name.lower()] = t_pos_au[:, idx, :]
                phys_frame_map[b_name.lower()] = (
                    t_frames.get(b_name, "equatorial")
                    if actor.bodies[idx].get("pinned_path") else "ecliptic")
                summary[f"{b_name.lower().replace(' ', '_')}_dist_au"] = float(
                    np.linalg.norm(t_pos_au[-1, idx]))
                # Probes proof: conic perihelion/speed truth keys so cards
                # and claims check the drawn orbit, not mission-page copy.
                b_cfg = actor.bodies[idx]
                if not b_cfg.get("pinned_path") and b_cfg.get("semi_major_au") is not None:
                    from sim_core.constants import AU_TO_KM as _AU_KM2
                    a_au = float(b_cfg["semi_major_au"])
                    ecc = float(b_cfg.get("eccentricity", 0.0))
                    peri_au = a_au * (1.0 - ecc)
                    key = b_name.lower().replace(' ', '_')
                    if b_cfg.get("parent"):
                        summary[f"{key}_periapsis_parent_au"] = float(peri_au)
                        summary[f"{key}_apoapsis_parent_au"] = float(
                            a_au * (1.0 + ecc))
                    else:
                        summary[f"{key}_perihelion_au"] = float(peri_au)
                        summary[f"{key}_aphelion_au"] = float(
                            a_au * (1.0 + ecc))
                    if "parker" in key:
                        summary["parker_perihelion_above_surface_km"] = float(
                            peri_au * _AU_KM2 - 695700.0)
                        mu_km = 1.32712440018e11
                        summary["parker_perihelion_speed_km_s"] = float(
                            (mu_km * (2.0 / (peri_au * _AU_KM2)
                                      - 1.0 / (a_au * _AU_KM2))) ** 0.5)
            actors_meta.append({
                "id": aid, "kind": "trajectory_bodies", "names": t_names,
                "names_key": f"{prefix}_names", "pos_key": f"{prefix}_scene_xyz",
                "radii_units": t_radii, "colors": t_colors,
                "trails": bool(actor.trails), "trail_px": float(actor.trail_px),
            })

        elif actor.kind == "curve_cloud":
            from sim_core.curve_cloud import curve_cloud_polylines

            polylines = curve_cloud_polylines(actor.curves)
            flat = np.vstack(polylines) if polylines else np.zeros((0, 3))
            npz_payload[f"{prefix}_points_xyz"] = flat
            npz_payload[f"{prefix}_curve_lengths"] = np.asarray(
                [len(pl) for pl in polylines], dtype=np.int64)
            actors_meta.append({
                "id": aid, "kind": "curve_cloud", "curves": actor.curves,
                "color_hex": actor.color_hex,
                "points_key": f"{prefix}_points_xyz",
            })

        elif actor.kind == "fov_frame":
            from sim_core.curve_cloud import validate_fov_frame

            try:
                validate_fov_frame(actor.model_dump())
            except ValueError as exc:
                raise ValueError(f"fov_frame {aid}: {exc}") from exc
            summary.setdefault("credits", []).append(f"{actor.agency} / {actor.instrument}: {actor.credit}")
            actors_meta.append({
                "id": aid, "kind": "fov_frame",
                "image_path": actor.image_path, "fov_deg": float(actor.fov_deg),
                "agency": actor.agency, "instrument": actor.instrument,
                "credit": actor.credit,
            })

        elif actor.kind == "cosmic_structure":
            from sim_core.cosmic_structures import disclosure_text, load_cosmic_structures

            pinned = load_cosmic_structures()
            disclosure = actor.disclosure or disclosure_text(actor.structure)
            summary.setdefault("disclosures", []).append(
                {"actor": aid, "structure": actor.structure, "text": disclosure})

            def _pinned_required(structure: str, key: str) -> float:
                # No invented fallbacks: a missing pinned value is a
                # data defect and the bake fails naming the key,
                # instead of summary truth quietly asserting a
                # hard-coded 25000/50000/121 the catalogue never said.
                try:
                    return float(pinned["structures"][structure][key])
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(
                        f"pinned cosmic data missing structures.{structure}.{key}"
                    ) from exc

            if actor.structure == "galactic_structure":
                summary["fermi_lobe_height_ly"] = _pinned_required(
                    "fermi_bubbles", "lobe_height_ly")
                summary["fermi_total_span_ly"] = _pinned_required(
                    "fermi_bubbles", "total_span_ly")
                summary["erosita_lobe_height_ly"] = _pinned_required(
                    "erosita_bubbles", "lobe_height_ly")
                summary["erosita_total_span_ly"] = _pinned_required(
                    "erosita_bubbles", "total_span_ly")
            if actor.structure == "heliosphere_shell":
                summary["heliopause_au"] = _pinned_required(
                    "heliosphere", "heliopause_au")
            member_names: list[str] = []
            if actor.structure == "local_group_field":
                # True members only: nearby groups (Centaurus A, M81, M87)
                # stay in the pinned catalogue but out of the field.
                # A catalogue row without name/distance fails loud;
                # a default distance of 0 would silently admit it.
                for g in pinned.get("local_group", []):
                    if "name" not in g or "distance_ly" not in g:
                        raise ValueError(
                            f"pinned local_group row missing name/distance_ly: {g!r}")
                    if float(g["distance_ly"]) <= 5_000_000.0:
                        member_names.append(str(g["name"]))
                summary["local_group_member_count"] = len(member_names)
                summary["local_group_members"] = member_names
            summary.setdefault("cosmic_scene_radii", {})[aid] = float(actor.scene_radius)
            actors_meta.append({
                "id": aid, "kind": "cosmic_structure",
                "structure": actor.structure,
                "visible_span_au": actor.visible_span_au,
                "scene_radius": actor.scene_radius,
                "member_names": member_names,
                "disclosure": disclosure,
            })

        elif actor.kind == "scale_journey":
            from sim_core.scale_journey import ladder_rungs, rung_size

            rungs = ladder_rungs(actor.ladder)
            if actor.rungs:
                by_name = {r["name"]: r for r in rungs}
                unknown = [n for n in actor.rungs if n not in by_name]
                if unknown:
                    raise ValueError(
                        f"scale_journey {aid}: unknown {actor.ladder} "
                        f"rung(s) {unknown}; available: {sorted(by_name)}")
                if len(set(actor.rungs)) != len(actor.rungs):
                    raise ValueError(
                        f"scale_journey {aid}: duplicate rung(s) in {actor.rungs}")
                rungs = [by_name[n] for n in actor.rungs]
            names = [r["name"] for r in rungs]
            # rung_size knows each ladder's native unit: galaxies size_ly,
            # black holes mass_msun (proportional to shadow width), stars
            # radius_km. Reading size_ly/size_km directly gave BH and star
            # ladders all-1.0 sizes and a false 1.0 ratio.
            sizes = np.asarray([rung_size(r) for r in rungs], dtype=np.float64)
            # Rungs sit concentric at origin; the runner log-normalizes
            # scene radii from these sizes and sequences visibility by
            # rung window. Exact ratios stay in summary truth.
            pos = np.zeros((n_frames, len(rungs), 3), dtype=np.float64)
            npz_payload[f"{prefix}_names"] = np.asarray(names)
            npz_payload[f"{prefix}_scene_xyz"] = pos
            npz_payload[f"{prefix}_sizes"] = sizes
            summary[f"{actor.ladder}_rung_count"] = len(rungs)
            summary[f"{actor.ladder}_size_ratio"] = float(sizes.max() / sizes.min())
            # Drawn radii are log-compressed (scale_maps band 1.5-11);
            # the true ratio above is readout truth, not drawn size.
            from sim_core.scale_maps import SCALE_JOURNEY_DISCLOSURE

            summary.setdefault("disclosures", []).append(
                {"actor": aid, "structure": "scale_journey",
                 "text": SCALE_JOURNEY_DISCLOSURE})
            summary[f"{actor.ladder}_first_rung_size"] = float(sizes[0])
            summary[f"{actor.ladder}_last_rung_size"] = float(sizes[-1])
            summary[f"{actor.ladder}_first_rung_name"] = names[0]
            summary[f"{actor.ladder}_last_rung_name"] = names[-1]
            if actor.ladder == "black_holes":
                # Shadow diameter = 2 * 2.598 r_s, r_s = 2GM/c^2.
                # Constants match verify.verify_bh_shadow.
                rs_km_per_msun = 2.0 * 6.67430e-11 * 1.98847e30 / 299792458.0**2 / 1000.0
                shadow_diam = 2.0 * (3.0 * float(np.sqrt(3.0)) / 2.0) * rs_km_per_msun
                summary["black_holes_first_shadow_diameter_km"] = float(shadow_diam * sizes[0])
                summary["black_holes_last_shadow_diameter_km"] = float(shadow_diam * sizes[-1])
            from sim_core.scale_maps import scale_journey_radii as _radii_fn

            actors_meta.append({
                "id": aid, "kind": "scale_journey", "ladder": actor.ladder,
                "names": names, "names_key": f"{prefix}_names",
                "pos_key": f"{prefix}_scene_xyz",
                "sizes": [float(v) for v in sizes],
                # Single source: radii computed here, runner reads data.
                "radii": [float(v) for v in _radii_fn(sizes)],
                "sizes_key": f"{prefix}_sizes",
                "morphology": [str(r.get("morphology", "")) for r in rungs],
                "teff_k": [float(r.get("teff_k", 0.0) or 0.0) for r in rungs],
                "is_home": [bool(r.get("is_home", False)) for r in rungs],
                "display_range_text": [str(r.get("display_range_text", "")) for r in rungs],
                "home_reference": actor.home_reference,
                "trails": False,
            })
        elif actor.kind == "interior":
            from sim_core.interior import get_model

            model = get_model(actor.body)
            fracs = model.fractions()
            summary[f"interior_{aid}_layer_count"] = len(model.layers)
            summary[f"interior_{aid}_body_radius_km"] = float(model.radius_km)
            for layer, frac in zip(model.layers, fracs):
                key = layer.kind.replace(" ", "_")
                summary[f"interior_{aid}_{key}_r_km"] = float(layer.r_outer_km)
                summary[f"interior_{aid}_{key}_frac"] = float(frac)
            summary.setdefault("disclosures", []).append(
                {"actor": aid, "structure": "interior",
                 "text": model.disclosure()})
            actors_meta.append({
                "id": aid, "kind": "interior", "body": actor.body,
                "wedge_deg": float(actor.wedge_deg),
                "radius_units": float(actor.radius_units),
                "layers": [{"name": l.name, "kind": l.kind,
                            "r_outer_km": float(l.r_outer_km)}
                           for l in model.layers],
                "body_radius_km": float(model.radius_km),
            })
        elif actor.kind == "eclipse":
            from sim_core.eclipse import disclosure as _ec_dis
            from sim_core.eclipse import earth_eclipse, ground_track_width_km

            cone = earth_eclipse(float(actor.moon_distance_km),
                                 float(actor.sun_distance_km))
            summary[f"eclipse_{aid}_umbra_radius_km"] = float(cone.umbra_radius_km)
            summary[f"eclipse_{aid}_penumbra_radius_km"] = float(cone.penumbra_radius_km)
            summary[f"eclipse_{aid}_path_width_km"] = float(
                ground_track_width_km(cone))
            summary[f"eclipse_{aid}_total"] = bool(cone.total)
            summary.setdefault("disclosures", []).append(
                {"actor": aid, "structure": "eclipse", "text": _ec_dis()})
            # Scene anchors so the runner draws the cone from the
            # Moon toward Earth, not at the origin (Rig v5 review).
            moon_scene = anchor_map.get("moon")
            earth_scene = anchor_map.get("earth")
            # Log scale crushes Moon-Earth scene separation to about
            # 0.004 units. Display Moon sits at a declared distance
            # along the true baked Moon direction from Earth.
            moon_display = None
            if moon_scene is not None and earth_scene is not None:
                _dir = moon_scene[0] - earth_scene[0]
                _n = float(np.linalg.norm(_dir))
                if _n > 1e-12:
                    moon_display = earth_scene[0] + _dir / _n * 2.2
            actors_meta.append({
                "id": aid, "kind": "eclipse",
                "moon_distance_km": float(actor.moon_distance_km),
                "umbra_radius_km": float(cone.umbra_radius_km),
                "penumbra_radius_km": float(cone.penumbra_radius_km),
                "moon_scene_xyz": ([float(v) for v in moon_scene[0]]
                                   if moon_scene is not None else None),
                "earth_scene_xyz": ([float(v) for v in earth_scene[0]]
                                    if earth_scene is not None else None),
                "moon_display_xyz": ([float(v) for v in moon_display]
                                     if moon_display is not None else None),
                "display_moon_distance_units": 2.2,
                "display_umbra_units": 0.16,
                "display_penumbra_units": 0.42,
            })
        elif actor.kind == "magnetosphere":
            from sim_core.magnetosphere import (
                auroral_oval_latitude_deg, dynamic_pressure_npa, shue98)

            p_dyn = dynamic_pressure_npa(float(actor.density_cm3),
                                         float(actor.speed_km_s))
            r0, alpha = shue98(p_dyn, float(actor.bz_nt))
            summary[f"magnetosphere_{aid}_p_dyn_npa"] = float(p_dyn)
            summary[f"magnetosphere_{aid}_r0_re"] = float(r0)
            summary[f"magnetosphere_{aid}_alpha"] = float(alpha)
            summary[f"magnetosphere_{aid}_oval_lat_deg"] = float(
                auroral_oval_latitude_deg(p_dyn, float(actor.bz_nt)))
            summary.setdefault("disclosures", []).append(
                {"actor": aid, "structure": "magnetosphere",
                 "text": "Magnetopause from Shue et al. 1998 for the "
                         "stated solar-wind pressure and IMF Bz. "
                         "Auroral oval latitude is a declared empirical "
                         "approximation."})
            actors_meta.append({
                "id": aid, "kind": "magnetosphere",
                "p_dyn_npa": float(p_dyn), "r0_re": float(r0),
                "alpha": float(alpha), "bz_nt": float(actor.bz_nt),
            })


    # Sky-dome readout (Rig v5): observer alt-az truth from baked
    # heliocentric positions. Cards and claims read these arrays.
    if getattr(spec, "sky_dome", None) is not None:
        from datetime import datetime, timezone

        from sim_core.sky_dome import heliocentric_to_alt_az

        sd = spec.sky_dome
        target_pos = phys_pos_map.get(sd.target.lower())
        earth_pos = phys_pos_map.get("earth")
        if target_pos is None or earth_pos is None:
            raise ValueError(
                f"sky_dome target {sd.target!r} needs baked positions for "
                f"{sd.target!r} and 'Earth'; have {sorted(phys_pos_map)}")
        def _sky_frame(name: str) -> str:
            frame = phys_frame_map.get(name.lower())
            if frame is None:
                raise ValueError(
                    f"sky_dome body {name!r} has no tagged position "
                    "frame (kepler/binary sources are untagged); "
                    "refusing to guess ecliptic and rotate wrongly")
            return frame

        jd_arr = tc["jd"] if "jd" in tc else None
        alt = np.zeros(n_frames)
        az = np.zeros(n_frames)
        ra = np.zeros(n_frames)
        dec = np.zeros(n_frames)
        for i in range(n_frames):
            if jd_arr is not None:
                when = datetime.fromtimestamp(
                    (float(jd_arr[i]) - 2440587.5) * 86400.0, tz=timezone.utc)
            else:
                when = datetime.fromtimestamp(
                    float(t_sec[i]), tz=timezone.utc)
            got = heliocentric_to_alt_az(
                np.asarray(target_pos[i], dtype=float),
                np.asarray(earth_pos[i], dtype=float),
                float(sd.lat_deg), float(sd.lon_deg), when,
                target_frame=_sky_frame(sd.target),
                earth_frame=_sky_frame("Earth"))
            alt[i], az[i] = got["alt_deg"], got["az_deg"]
            ra[i], dec[i] = got["ra_deg"], got["dec_deg"]
        npz_payload["sky_alt_deg"] = alt
        npz_payload["sky_az_deg"] = az
        npz_payload["sky_ra_deg"] = ra
        npz_payload["sky_dec_deg"] = dec
        summary["sky_alt_first_deg"] = float(alt[0])
        summary["sky_alt_last_deg"] = float(alt[-1])
        summary["sky_target"] = sd.target

    # Mission segment timing (Rig v5): validated segments drive the
    # per-frame segment truth array the runner and cards read.
    if getattr(spec, "mission_segments", None):
        from sim_core.mission_segments import MissionSegment, validate_segments

        segs = validate_segments(
            [MissionSegment(label=s.label, color_hex=s.color_hex,
                            t_end_sec=s.t_end_sec)
             for s in spec.mission_segments],
            duration_sec=float(spec.duration_sec))
        idx = np.zeros(n_frames, dtype=np.int64)
        for i, t in enumerate(t_sec):
            for j, seg in enumerate(segs):
                if seg.t_end_sec is not None and float(t) <= seg.t_end_sec:
                    idx[i] = j
                    break
            else:
                idx[i] = len(segs) - 1
        npz_payload["mission_segment_index"] = idx
        npz_payload["mission_segment_labels"] = np.asarray(
            [s.label for s in segs])
        summary["mission_segment_count"] = len(segs)
        summary["mission_first_segment"] = segs[0].label
        summary["mission_last_segment"] = segs[-1].label

    # Apply co-rotating frame transform when requested on v2 spec (A4 hooks in here)
    if spec.frame.kind == "corotating":
        if spec.frame.blend_start_sec is not None:
            truth_events.append(
                {
                    "kind": "corotating_blend_start",
                    "t_sec": float(spec.frame.blend_start_sec),
                }
            )
        from sim_core.frames import (
            _matrix_from_quat,
            _quat_from_matrix,
            blend_inertial_to_corotating,
            transform_vectors_with_rotations,
        )

        p_key = spec.frame.primary.strip().lower()
        s_key = spec.frame.secondary.strip().lower()
        if p_key in phys_pos_map and s_key in phys_pos_map:
            rp = phys_pos_map[p_key]
            rs = phys_pos_map[s_key]
            if p_key in phys_vel_map:
                vp = phys_vel_map[p_key]
            elif n_frames >= 2 and abs(float(t_yr[-1] - t_yr[0])) > 1e-12:
                vp = np.gradient(rp, t_yr, axis=0, edge_order=1)
            else:
                vp = np.zeros_like(rp)
            if s_key in phys_vel_map:
                vs = phys_vel_map[s_key]
            elif n_frames >= 2 and abs(float(t_yr[-1] - t_yr[0])) > 1e-12:
                vs = np.gradient(rs, t_yr, axis=0, edge_order=1)
            else:
                vs = np.zeros_like(rs)

            b_start = float(spec.frame.blend_start_sec) if spec.frame.blend_start_sec is not None else 0.0
            b_end = float(spec.frame.blend_end_sec) if spec.frame.blend_end_sec is not None else 0.0
            op_scene = anchor_map.get(p_key, np.zeros((n_frames, 3), dtype=np.float64))
            os_scene = anchor_map.get(s_key, np.zeros((n_frames, 3), dtype=np.float64))
            mass_lookup = {k.lower(): float(v) for k, v in PLANET_MASSES_MSUN.items()}
            m_p = mass_lookup.get(p_key, 1.0)
            m_s = mass_lookup.get(s_key, 0.0)

            base_xf = blend_inertial_to_corotating(
                np.zeros((n_frames, 3), dtype=np.float64),
                r_primary=rp,
                r_secondary=rs,
                v_primary=vp,
                v_secondary=vs,
                t_sec=t_sec,
                blend_start_sec=b_start,
                blend_end_sec=b_end,
                origin_mode=spec.frame.origin_mode,
                scale_positions=False,
                origin_primary=op_scene,
                origin_secondary=os_scene,
                mass_primary=m_p,
                mass_secondary=m_s,
            )
            frame_rots = base_xf["rotations"]
            frame_origins = base_xf["origins"]
            frame_blend = base_xf["blend"]
            npz_payload["frame_blend"] = frame_blend

            for am in actors_meta:
                aid_m = am.get("id")
                if am.get("pos_key") and am["pos_key"] in npz_payload:
                    arr = npz_payload[am["pos_key"]]
                    transformed = blend_inertial_to_corotating(
                        arr,
                        r_primary=rp,
                        r_secondary=rs,
                        v_primary=vp,
                        v_secondary=vs,
                        t_sec=t_sec,
                        blend_start_sec=b_start,
                        blend_end_sec=b_end,
                        origin_mode=spec.frame.origin_mode,
                        scale_positions=False,
                        origin_primary=op_scene,
                        origin_secondary=os_scene,
                        mass_primary=m_p,
                        mass_secondary=m_s,
                    )
                    npz_payload[am["pos_key"]] = transformed["pos_out"]
                    if "names" in am:
                        for i, nm in enumerate(am["names"]):
                            pos_b = transformed["pos_out"][:, i, :] if transformed["pos_out"].ndim == 3 else transformed["pos_out"]
                            anchor_map[nm] = pos_b
                            anchor_map[nm.lower()] = pos_b
                            if nm.strip().lower() == "sun":
                                sun_scene_xyz = pos_b
                            q_key = f"actor_{aid_m}_quat_wxyz_{nm}"
                            if q_key in npz_payload:
                                q_arr = npz_payload[q_key].astype(np.float64)
                                q_out = np.zeros_like(q_arr)
                                for f_idx in range(n_frames):
                                    m_body = frame_rots[f_idx].T @ _matrix_from_quat(q_arr[f_idx])
                                    q_new = _quat_from_matrix(m_body)
                                    if f_idx > 0 and float(np.dot(q_new, q_out[f_idx - 1])) < 0.0:
                                        q_new = -q_new
                                    q_out[f_idx] = q_new
                                npz_payload[q_key] = q_out

                for ell_key in (am.get("ellipse_keys") or {}).values():
                    if ell_key in npz_payload:
                        ell_pts = npz_payload[ell_key].astype(np.float64)
                        ref_idx = 0 if frame_blend[0] >= 0.5 else n_frames - 1
                        npz_payload[ell_key] = (ell_pts - frame_origins[ref_idx][None, :]) @ frame_rots[ref_idx]

                if am.get("kind") == "body_vectors":
                    okey = am.get("origin_key")
                    dkey = am.get("dir_key")
                    if okey and okey in npz_payload:
                        orig_pts = npz_payload[okey].astype(np.float64)
                        orig_xf = np.zeros_like(orig_pts)
                        for f_idx in range(n_frames):
                            orig_xf[f_idx] = (orig_pts[f_idx] - frame_origins[f_idx]) @ frame_rots[f_idx]
                        npz_payload[okey] = orig_xf
                    if dkey and dkey in npz_payload:
                        npz_payload[dkey] = transform_vectors_with_rotations(
                            npz_payload[dkey], frame_rots
                        )

                if am.get("kind") == "reference_geometry":
                    for kname in ("center_key", "target_key"):
                        rkey = am.get(kname)
                        if rkey and rkey in npz_payload:
                            rpts = npz_payload[rkey].astype(np.float64)
                            r_xf = np.zeros_like(rpts)
                            for f_idx in range(n_frames):
                                r_xf[f_idx] = (rpts[f_idx] - frame_origins[f_idx]) @ frame_rots[f_idx]
                            npz_payload[rkey] = r_xf

                if am.get("kind") == "particle_swarm":
                    if aid_m in integrated_particle_swarms:
                        sw_info = integrated_particle_swarms[aid_m]
                        p_scene = sw_info["scene_pos"]
                        p_xf = np.zeros_like(p_scene)
                        for f_idx in range(n_frames):
                            p_xf[f_idx] = (p_scene[f_idx] - frame_origins[f_idx][None, :]) @ frame_rots[f_idx]
                        export_particles_npz(
                            sw_info["path"], p_xf, pos_dtype=sw_info["pos_dtype"]
                        )
                    else:
                        pkey = am.get("parent_key")
                        if pkey and pkey in npz_payload:
                            ppts = npz_payload[pkey].astype(np.float64)
                            p_xf = np.zeros_like(ppts)
                            for f_idx in range(n_frames):
                                p_xf[f_idx] = (ppts[f_idx] - frame_origins[f_idx]) @ frame_rots[f_idx]
                            npz_payload[pkey] = p_xf.astype(np.float32)

            if "frame_blend" not in npz_payload:
                npz_payload["frame_blend"] = np.ones(n_frames, dtype=np.float64)


    # Rig v3 frame-0 trail pre-roll: real past states where the actor
    # kind allows recompute (kepler elements, trajectory conics and
    # pinned tables, JPL ephemeris), analytic two-body continuation of
    # the frame-0 state otherwise. Frame count comes from the declared
    # trail_preroll_yr/sec at the frame-0 clock rate, capped and
    # declared in the summary. Past clock rate is held at frame-0 rate.
    if (spec.hook_opening.mode == "payoff_frame_zero"
            or spec.hook_opening.trail_preroll_yr > 0
            or spec.hook_opening.trail_preroll_sec > 0):
        rate0 = float(tc["rate_yr_per_sec"][0]) if len(tc["rate_yr_per_sec"]) else 0.0
        if rate0 == 0.0 and n_frames >= 2:
            rate0 = float(t_yr[1] - t_yr[0]) * float(spec.fps)
        plan = _preroll_plan(spec, rate0)
        n_pre = int(plan["frames"])
        dt_yr_frame = (abs(rate0) / float(spec.fps)) if spec.fps else 0.0
        # Past sim times, oldest first, ending one frame before frame 0.
        t_pre = float(t_yr[0]) - dt_yr_frame * np.arange(n_pre, 0, -1, dtype=np.float64)
        dt_pre = t_pre - float(t_yr[0])
        spec_actors = {a.id: a for a in spec.actors}
        methods: dict[str, str] = {}
        for am in actors_meta:
            pos_key = am.get("pos_key")
            if not pos_key or pos_key not in npz_payload:
                continue
            if not am.get("trails"):
                continue
            arr = npz_payload[pos_key].astype(np.float64)
            if arr.ndim != 3 or arr.shape[0] < 1:
                continue
            actor = spec_actors.get(am["id"])
            kind = am.get("kind", "")
            prefix = f"actor_{am['id']}"
            pre_scene: np.ndarray | None = None
            method = ""
            if dt_yr_frame <= 0.0:
                pre_scene = np.repeat(arr[0][None, :, :], n_pre, axis=0)
                method = "static_repeat"
            elif kind == "kepler_bodies" and actor is not None and not any(
                    b.get("catalogue") for b in actor.bodies):
                pre_au = np.zeros((n_pre, len(actor.bodies), 3), dtype=np.float64)
                # Epoch trick: _kepler_elements_to_xyz measures from
                # t[0], so lead with frame-0 time and drop that row.
                t_eval = np.concatenate([[float(t_yr[0])], t_pre])
                for idx, b_cfg in enumerate(actor.bodies):
                    a_au = float(b_cfg.get("semi_major_au", 1.0))
                    pre_au[:, idx, :] = _kepler_elements_to_xyz(
                        t_eval, a_au, float(b_cfg.get("eccentricity", 0.0)),
                        float(b_cfg.get("period_yr", a_au ** 1.5)),
                        float(b_cfg.get("inclination_deg", 0.0)),
                        float(b_cfg.get("node_deg", 0.0)),
                        float(b_cfg.get("arg_peri_deg", 0.0)),
                        float(b_cfg.get("m0_deg", 0.0)))[1:]
                pre_scene = _map_positions(scheme, pre_au, scale_params)
                method = "kepler_elements_recompute"
            elif kind == "trajectory_bodies" and actor is not None:
                from sim_core.constants import AU_TO_KM as _AU_KM
                from sim_core.trajectory import (
                    conic_state, interpolate_state, load_pinned_trajectory)

                pre_au = np.zeros((n_pre, len(actor.bodies), 3), dtype=np.float64)
                body_methods = []
                for idx, b_cfg in enumerate(actor.bodies):
                    done = False
                    if b_cfg.get("pinned_path"):
                        table = load_pinned_trajectory(
                            resolved_data / str(b_cfg["pinned_path"]))
                        jd0 = float(tc["jd"][0]) if "jd" in tc else float(
                            b_cfg.get("epoch_jd", 2451545.0))
                        jd_pre = jd0 + dt_pre * DAYS_PER_JULIAN_YR
                        if (jd_pre.min() >= float(table["jd_tdb"][0])
                                and jd_pre.max() <= float(table["jd_tdb"][-1])):
                            for f_idx, jd_val in enumerate(jd_pre):
                                pos_km, _vel = interpolate_state(table, float(jd_val))
                                pre_au[f_idx, idx, :] = np.asarray(pos_km) / _AU_KM
                            body_methods.append("pinned_table_recompute")
                            done = True
                    if not done and float(b_cfg.get("eccentricity", 0.0)) != 1.0 \
                            and not b_cfg.get("pinned_path"):
                        a_au = float(b_cfg.get("semi_major_au", 1.0))
                        ecc = float(b_cfg.get("eccentricity", 0.0))
                        mu = float(b_cfg.get("mu_au3_yr2", 4.0 * np.pi ** 2))
                        n_rad_yr = np.sqrt(mu / abs(a_au) ** 3)
                        mean_anom = (np.radians(float(b_cfg.get("m0_deg", 0.0)))
                                     + n_rad_yr * dt_pre)
                        pos, _vel = conic_state(
                            a_au, ecc,
                            float(b_cfg.get("inclination_deg", 0.0)),
                            float(b_cfg.get("node_deg", 0.0)),
                            float(b_cfg.get("arg_peri_deg", 0.0)),
                            mean_anom, mu)
                        pre_au[:, idx, :] = np.asarray(pos)
                        body_methods.append("conic_recompute")
                        done = True
                    if not done:
                        body_methods.append("analytic_state_kepler")
                if "analytic_state_kepler" in body_methods:
                    pos_au_key = f"{prefix}_pos_au"
                    if pos_au_key in npz_payload:
                        phys = npz_payload[pos_au_key].astype(np.float64)
                        vel = np.gradient(phys, t_yr, axis=0, edge_order=1)
                        for idx, bm in enumerate(body_methods):
                            if bm == "analytic_state_kepler":
                                pre_au[:, idx, :] = _kepler_propagate_state(
                                    phys[0, idx], vel[0, idx], dt_pre)
                pre_scene = _map_positions(scheme, pre_au, scale_params)
                method = "+".join(sorted(set(body_methods)))
            elif kind == "ephemeris_bodies" and actor is not None:
                jd0 = float(tc["jd"][0]) if "jd" in tc else float(actor.epoch_jd)
                jd_pre = jd0 + dt_pre * DAYS_PER_JULIAN_YR
                pre_au = np.zeros((n_pre, len(actor.bodies), 3), dtype=np.float64)
                jpl = _open_ephemeris(resolved_data, actor.kernel)
                try:
                    for f_idx, jd_val in enumerate(jd_pre):
                        sun_p, _sun_v = jpl.state_ssb("Sun", jd=float(jd_val))
                        for b_idx, b_name in enumerate(actor.bodies):
                            bp, _bv = jpl.state_ssb(b_name, jd=float(jd_val))
                            pre_au[f_idx, b_idx] = bp - sun_p
                finally:
                    jpl.close()
                pre_scene = _map_positions(scheme, pre_au, scale_params)
                method = "ephemeris_recompute"
            if pre_scene is None:
                pos_au_key = f"{prefix}_pos_au"
                if pos_au_key in npz_payload and n_frames >= 2:
                    phys = npz_payload[pos_au_key].astype(np.float64)
                    if phys.ndim == 3 and phys.shape[1] == arr.shape[1]:
                        vel = np.gradient(phys, t_yr, axis=0, edge_order=1)
                        pre_au = np.stack([
                            _kepler_propagate_state(phys[0, idx], vel[0, idx], dt_pre)
                            for idx in range(phys.shape[1])], axis=1)
                        pre_scene = _map_positions(scheme, pre_au, scale_params)
                        method = "analytic_state_kepler"
            if pre_scene is None:
                if arr.shape[0] < 3:
                    continue
                v0 = arr[1] - arr[0]
                acc = arr[2] - 2.0 * arr[1] + arr[0]
                steps = np.arange(n_pre, 0, -1, dtype=np.float64)
                pre_scene = (arr[0][None, None, :]
                             - steps[:, None, None] * v0[None, :, :]
                             + 0.5 * (steps ** 2)[:, None, None] * acc[None, :, :])
                method = "quadratic_scene_fallback"
            # Co-rotating films: bring past points into the frame-0
            # co-rotating frame so trails join frame 0 without a jump.
            if spec.frame.kind == "corotating" and "frame_rots" in locals() \
                    and method != "quadratic_scene_fallback":
                pre_scene = (pre_scene - frame_origins[0][None, None, :]) @ frame_rots[0]
                method += "+corotating_frame0"
            pre_key = f"actor_{am['id']}_trail_preroll_scene_xyz"
            npz_payload[pre_key] = pre_scene
            am["trail_preroll_key"] = pre_key
            methods[am["id"]] = method
        summary["trail_preroll_frames"] = n_pre
        summary["trail_preroll"] = {**plan, "methods": methods}

    # Rig v6 Phase 1 lighting truth: per-frame unit vector toward the
    # Sun in scene space, exported even when the Sun is not a drawn
    # body so scene_runner always lights the scene from the true
    # heliocentric direction (declared +X fallback otherwise).
    _preferred_subjects: list[str] = []
    for _kf in getattr(spec.camera, "keyframes", []) or []:
        _target = getattr(_kf, "target", None)
        if _target:
            _preferred_subjects.append(str(_target))
    _shot = getattr(spec.camera, "shot", None)
    if _shot is not None:
        _preferred_subjects.extend(
            [str(getattr(_shot, "hero", "")), str(getattr(_shot, "secondary", "") or "")])
    _preferred_subjects.extend([str(spec.frame.secondary), str(spec.frame.primary)])
    sun_dir_scene, sun_dir_source = _sun_dir_scene(
        n_frames, anchor_map, phys_pos_map, sun_scene_xyz, _preferred_subjects)
    npz_payload["sun_dir_scene"] = sun_dir_scene
    summary["sun_dir_source"] = sun_dir_source
    summary["sun_dir_fallback"] = sun_dir_source == "fallback_declared"
    summary["sun_fallback_direction"] = list(SUN_FALLBACK_DIRECTION)

    # Default HYG starfield (before packaging so bg_stars_file is set).
    _write_default_bg_stars(spec, out_path, resolved_data, summary)

    # Evaluate camera rig
    cam_interp = CameraAnchorInterpolator.from_camera_spec(
        spec.camera, width=spec.resolution[0], height=spec.resolution[1]
    )
    camera_poses = cam_interp.evaluate_sequence(t_sec, anchor_map)
    cam_settings = {
        "dist_interp": spec.camera.dist_interp,
        "sensor_fit": spec.camera.sensor_fit,
        "fov_x_deg": spec.camera.fov_x_deg,
        "lens_mm": float(cam_interp.rig.lens_mm),
        "lens_mm_spec": float(spec.camera.lens_mm),
        "motion_blur": bool(spec.camera.motion_blur),
        "motion_blur_shutter": float(spec.camera.motion_blur_shutter),
        "max_ang_vel_deg_s": float(spec.camera.max_ang_vel_deg_s),
    }

    manifest = build_frame_manifest(
        slug=spec.slug,
        template=spec.template,
        mode=spec.mode,
        width=spec.resolution[0],
        height=spec.resolution[1],
        fps=spec.fps,
        duration_sec=spec.duration_sec,
        hook_lines=spec.hook.lines if spec.hook else [""],
        hook_color=spec.hook.color if spec.hook else "#A8E6CF",
        hud_cfg=spec.hud.model_dump(),
        scale_map_cfg=spec.scale_map.model_dump(),
        sun_galactic_cfg={"r0_kpc": r0_kpc, "v_circ_kms": 232.0, "z_amp_pc": 68.0, "z_period_myr": 64.0},
        tracked_stars=tracked_stars_all,
        t_sec=t_sec,
        t_yr=t_yr,
        rate_yr_per_sec=tc["rate_yr_per_sec"],
        schedule_labels=tc["clock_labels"],
        sun_scene_xyz=sun_scene_xyz,
        camera_poses=camera_poses,
        galaxy_rotation_sign=rot_sign,
        omega_gal_rad_per_myr=omega_gal,
        camera_keyframes=[kf.model_dump() for kf in spec.camera.keyframes],
        camera_settings=cam_settings,
    )
    manifest_path = write_frame_manifest(manifest, out_path / "frame_manifest.json")
    summary["frame_manifest_path"] = str(manifest_path)
    summary["actors_count"] = len(actors_meta)

    npz_path = out_path / "truth_frames.npz"
    np.savez_compressed(npz_path, **npz_payload)
    summary["truth_frames_sha256"] = _sha256_file(npz_path)
    summary["truth_frames_bytes"] = npz_path.stat().st_size

    pkg = build_scene_package(
        spec,
        out_path,
        npz_payload,
        summary,
        data_dir=resolved_data,
        actors_meta=actors_meta,
        camera_settings=cam_settings,
    )
    # Lighting contract for scene_runner (Rig v6 Phase 1): SunLight is
    # always present, oriented from sun_dir_scene; the fallback is
    # declared here so a fallback terminator is never read as true.
    pkg["lighting"] = {
        "sun_dir_key": "sun_dir_scene",
        "sun_dir_source": sun_dir_source,
        "sun_fallback_direction": list(SUN_FALLBACK_DIRECTION),
        "starfield": bool(summary.get("starfield_enabled", True)),
        "bg_stars_source": summary.get("bg_stars_source", "none"),
    }
    pkg_path = write_scene_package(pkg, out_path / "scene_package.json")
    summary["scene_package_path"] = str(pkg_path)

    truth_events.sort(key=lambda ev: float(ev["t_sec"]))
    summary["events"] = truth_events

    # Rig v3 outputs: packaging truth, edit cues, telemetry, variant packages.
    if int(spec.schema_version) >= 3:
        summary["packaging"] = spec.packaging.model_dump()
        summary["hook_mode"] = spec.hook_opening.mode
        summary["loop_seamless"] = bool(spec.loop.seamless)
        summary["series_id"] = spec.series_id or spec.packaging.series_id
        summary["scale_map_applied"] = spec.scale_map.model_dump()
        try:
            from audio_kit.edit_cues import build_edit_cues, write_edit_cues
            from tools.ledger import telemetry_manifest

            spec_dict = spec.model_dump()
            from sim_core.variants import variant_package as _vp

            def _cues_for(dur):
                # Cues come from the retimed variant cards, so cue
                # times and variant_package.json cannot disagree.
                pkg = _vp(spec_dict, float(dur))
                retimed = dict(spec_dict)
                retimed["hud"] = dict(spec_dict.get("hud") or {})
                retimed["hud"]["cards"] = pkg["cards_timed"]
                return pkg, build_edit_cues(retimed, float(dur), fps=spec.fps)

            _pkg0, cues = _cues_for(spec.duration_sec)
            write_edit_cues(out_path, cues)
            _master = out_path / "master.mp4"
            manifest = telemetry_manifest(
                spec_dict, f"{spec.duration_sec:g}s",
                master_sha256=_sha256_file(_master) if _master.exists() else None,
            )
            (out_path / "telemetry_manifest.json").write_text(
                json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            summary["edit_cues"] = cues
            if spec.variants:
                from sim_core.variants import plan_variant_renders, variant_package

                plan = plan_variant_renders(spec.variants, fps=spec.fps)
                summary["variant_render_plan"] = plan
                for dur in spec.variants:
                    vdir = out_path / f"{int(dur)}s"
                    vdir.mkdir(parents=True, exist_ok=True)
                    pkg_v = variant_package(spec_dict, float(dur))
                    (vdir / "variant_package.json").write_text(
                        json.dumps(pkg_v, indent=2, default=str) + "\n", encoding="utf-8")
                    _pkg_v, cues_v = _cues_for(float(dur))
                    write_edit_cues(vdir, cues_v)
                    _vmaster = vdir / "master.mp4"
                    vmanifest = telemetry_manifest(
                        spec_dict, f"{float(dur):g}s",
                        master_sha256=_sha256_file(_vmaster) if _vmaster.exists() else None,
                    )
                    (vdir / "telemetry_manifest.json").write_text(
                        json.dumps(vmanifest, indent=2) + "\n", encoding="utf-8")
        except Exception as exc:
            raise RuntimeError(f"Rig v3 bake outputs failed for {spec.slug}: {exc}") from exc

    (out_path / "truth_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
