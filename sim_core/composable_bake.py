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


# DE440s carries no Mars-centre segment (4, 499): the Mars system
# barycentre segment (0, 4) is the state, Phobos/Deimos mass being
# negligible at film scale. DE421 has the centre segment and is
# used as-is. The fallback is declared in the summary, never silent.
_EPHEMERIS_FALLBACKS: dict[str, tuple[int, int]] = {"mars": (0, 4)}


def _state_ssb(jpl: Any, body: str, jd: float,
               fallbacks: set[str] | None = None):
    """SSB state (AU, AU/yr) with the DE440s Mars-segment fallback."""
    try:
        result = jpl.state_ssb(body, jd=float(jd))
        if fallbacks is not None:
            fallbacks.update(getattr(jpl, "used_fallbacks", set()))
        return result
    except KeyError:
        seg = _EPHEMERIS_FALLBACKS.get(str(body).strip().lower())
        spk = getattr(jpl, "_spk", None)
        if seg is None or spk is None or seg not in spk.pairs:
            raise
        from sim_core.constants import AU_TO_KM

        pos_km, vel_km_day = spk[seg].compute_and_differentiate(float(jd))
        if fallbacks is not None:
            fallbacks.add(
                f"{body}: kernel has no centre segment, "
                "system barycentre segment used")
        return (np.asarray(pos_km, dtype=np.float64) / AU_TO_KM,
                np.asarray(vel_km_day, dtype=np.float64) / AU_TO_KM
                * DAYS_PER_JULIAN_YR)


def _phase6_decls(spec: FilmSpec) -> dict[str, Any]:
    """Phase 6 declarations from every carrier, normalized to dicts.

    scale_map.phase6 blocks, limb/horizon actor kinds, packaging
    script shape / caption essay. One place reads them so bake
    truth, actor records and disclosures agree.
    """
    out: dict[str, Any] = {}
    phase6 = getattr(spec.scale_map, "phase6", None)
    if phase6 is not None:
        for key in ("limb_foreground", "horizon_landmark",
                    "script_shape", "reference_grid"):
            decl = getattr(phase6, key, None)
            if decl is not None:
                out[key] = decl.model_dump()
        if phase6.foreground_parallax:
            out["foreground_parallax"] = phase6.model_dump()
    for actor in spec.actors:
        if actor.kind in ("limb_foreground", "horizon_landmark"):
            out[actor.kind] = actor.model_dump()
    if getattr(spec.packaging, "script_shape", None) is not None:
        out.setdefault(
            "script_shape", spec.packaging.script_shape.model_dump())
    if getattr(spec.packaging, "caption_essay", None) is not None:
        out["caption_essay"] = spec.packaging.caption_essay.model_dump()
    return out


def _horizon_truth(decl: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """phase6_* truth keys + checked rows for a horizon declaration."""
    from sim_core.horizon_landmark import (
        body_angular_diameter_deg, get_landmark, horizon_truth_table,
        moon_widths)

    dist = float(decl.get("centre_distance_km") or 384400.0)
    bodies = [str(b) for b in decl.get("bodies") or []]
    rows = horizon_truth_table(
        bodies, dist,
        sun_engulfment_reveal=bool(decl.get("sun_engulfment_reveal")))
    truth: dict[str, Any] = {
        "phase6_centre_distance_km": dist,
        "phase6_horizon_rows": rows,
    }
    for row in rows:
        key = str(row["body"]).strip().lower().replace(" ", "_")
        if row.get("angular_diameter_deg") is not None:
            truth[f"phase6_{key}_angular_diameter_deg"] = float(
                row["angular_diameter_deg"])
            truth[f"phase6_{key}_moon_widths"] = float(row["moon_widths"])
        if row.get("mode") == "engulfment_reveal":
            truth[f"phase6_{key}_engulfment_depth_centre_km"] = float(
                row["engulfment_depth_centre_km"])
            truth[f"phase6_{key}_engulfment_depth_surface_km"] = float(
                row["engulfment_depth_surface_km"])
    # Saturn rings are the ring claim beside the Saturn globe row.
    if any(b.strip().lower() == "saturn" for b in bodies):
        rings = body_angular_diameter_deg("Saturn Rings", dist)
        truth["phase6_saturn_rings_angular_diameter_deg"] = float(rings)
        truth["phase6_saturn_rings_moon_widths"] = float(
            moon_widths(rings, dist))
    landmark = get_landmark(str(decl["landmark"]))
    truth["phase6_landmark"] = landmark.id
    truth["phase6_landmark_angular_height_deg"] = float(
        landmark.angular_height_deg)
    truth["phase6_landmark_height_m"] = float(landmark.height_m)
    truth["phase6_landmark_observer_distance_m"] = float(
        landmark.observer_distance_m)
    return truth, rows


def _limb_truth(decl: dict[str, Any]) -> dict[str, Any]:
    """phase6_* truth keys for a limb foreground declaration."""
    from sim_core.horizon_landmark import (
        MEAN_LUNAR_DISTANCE_KM, body_angular_diameter_deg, moon_widths)
    from sim_core.limb_foreground import (
        dem_claim_allowed, vertical_exaggeration_disclosure)

    earth = body_angular_diameter_deg("Earth", MEAN_LUNAR_DISTANCE_KM)
    return {
        "phase6_earth_angular_diameter_deg": float(earth),
        "phase6_earth_moon_widths": float(moon_widths(earth)),
        "phase6_moon_angular_diameter_deg": float(
            body_angular_diameter_deg("Moon", MEAN_LUNAR_DISTANCE_KM)),
        "phase6_limb_camera_altitude_km": float(
            decl.get("camera_altitude_km") or 18.0),
        "phase6_limb_vertical_exaggeration": float(
            decl.get("vertical_exaggeration") or 1.0),
        "phase6_limb_claim_real_topography": bool(
            decl.get("claim_real_topography")),
        "phase6_limb_dem_claim_allowed": bool(dem_claim_allowed()),
        "phase6_limb_disclosure": vertical_exaggeration_disclosure(
            float(decl.get("vertical_exaggeration") or 1.0)),
    }


def _resample_frame_series(values: np.ndarray, n_frames: int) -> np.ndarray:
    """Nearest-frame resample a per-frame series to the film frame count."""
    arr = np.asarray(values)
    if len(arr) == int(n_frames):
        return arr.copy()
    if len(arr) == 0:
        raise ValueError("cannot resample an empty frame series")
    idx = np.rint(np.linspace(0, len(arr) - 1, int(n_frames))).astype(int)
    return arr[idx].copy()


def _limb_actor_record(
    decl: dict[str, Any], aid: str, prefix: str,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Bake record, NPZ arrays and truth for a limb declaration.

    The DEM product is unpinned, so the patch is the analytical sphere
    patch. No invented relief is drawn and no real-topography claim is
    made. The declaration and disclosure ride the actor record.
    """
    from sim_core.limb_foreground import (
        MOON_RADIUS_KM, limb_patch_mesh, limb_pov_waypoints)

    truth = _limb_truth(decl)
    patch = limb_patch_mesh(
        height_m=None,
        centre_lat_deg=float(decl.get("centre_lat_deg") or 0.0),
        centre_lon_deg=float(decl.get("centre_lon_deg") or 0.0),
        sector_deg=float(decl.get("sector_deg") or 35.0),
        grid_n=int(decl.get("grid_n") or 160),
        body_radius_km=float(decl.get("body_radius_km") or MOON_RADIUS_KM),
        scene_radius_units=float(decl.get("scene_radius_units") or 6.0),
        vertical_exaggeration=float(
            decl.get("vertical_exaggeration") or 1.0),
    )
    arrays = {
        f"{prefix}_verts": np.asarray(patch["verts"], dtype=np.float32),
        f"{prefix}_faces": np.asarray(patch["faces"], dtype=np.int64),
        f"{prefix}_uvs": np.asarray(patch["uvs"], dtype=np.float32),
    }
    record = {
        "id": aid,
        "kind": "limb_foreground",
        "declaration": decl,
        "verts_key": f"{prefix}_verts",
        "faces_key": f"{prefix}_faces",
        "uvs_key": f"{prefix}_uvs",
        "grid_n": int(patch["grid_n"]),
        "scene_radius_units": float(decl.get("scene_radius_units") or 6.0),
        "camera_altitude_km": float(decl.get("camera_altitude_km") or 18.0),
        "waypoints": limb_pov_waypoints(
            camera_altitude_km=float(decl.get("camera_altitude_km") or 18.0),
            elev_start_deg=float(decl.get("elev_start_deg") or 3.5),
            lift_u=float(decl.get("lift_u") or 0.42),
            zoom_ratio=float(decl.get("zoom_ratio") or 4.6)),
        "dem_claim_allowed": bool(truth["phase6_limb_dem_claim_allowed"]),
        "disclosure": truth["phase6_limb_disclosure"],
        "truth": truth,
    }
    return record, arrays, truth


def _horizon_actor_record(
    decl: dict[str, Any], aid: str, n_frames: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Bake record and truth for a horizon landmark declaration."""
    from sim_core.horizon_landmark import (
        BODY_RADII_KM, disc_radius_units, landmark_plate_points)

    truth, rows = _horizon_truth(decl)
    plate_distance = float(decl.get("plate_distance_units") or 30.0)
    plate_width = float(decl.get("plate_width_units") or 20.0)
    disc_distance = float(decl.get("disc_distance_units") or plate_distance * 0.87)
    points = landmark_plate_points(
        str(decl["landmark"]), plate_width, plate_distance)
    discs: list[dict[str, Any]] = []
    reveal = None
    # Each declared body owns an equal visibility slot. A body
    # repeated in consecutive slots holds the stage for the whole
    # run: the repeats merge into one window and one disc, so a
    # film can dwell on its payoff body without a second copy of
    # the disc fighting the first for the same frames. A body that
    # returns after another body gets its own later window.
    slots: list[tuple[dict[str, Any], int, int]] = []
    for idx, row in enumerate(rows):
        if slots and slots[-1][0]["body"] == row["body"] \
                and slots[-1][0].get("mode") == row.get("mode"):
            slots[-1] = (slots[-1][0], slots[-1][1], idx)
        else:
            slots.append((row, idx, idx))
    for row, first_slot, last_slot in slots:
        start = int(round(first_slot * n_frames / max(len(rows), 1)))
        end = int(round((last_slot + 1) * n_frames
                        / max(len(rows), 1))) - 1
        window = {"start_frame": start, "end_frame": max(start, end)}
        if row.get("mode") == "engulfment_reveal":
            centre_distance = float(row["centre_distance_km"])
            reveal = {
                "body": row["body"],
                "sun_radius_units": disc_distance * float(row["radius_km"])
                / centre_distance,
                "orbit_radius_units": disc_distance,
                "centre": [0.0, 0.0, disc_distance],
                **window,
            }
        else:
            discs.append({
                "body": row["body"],
                "angular_diameter_deg": float(row["angular_diameter_deg"]),
                "moon_widths": float(row["moon_widths"]),
                "disc_distance_units": disc_distance,
                # Drawn stage radius and orientation, recorded so
                # Gate B0 and the runner measure the same disc:
                # a flat sky disc that faces the camera, not the
                # hidden ephemeris body of the same name.
                "disc_radius_units": disc_radius_units(
                    float(row["angular_diameter_deg"]), disc_distance),
                "orientation": "face_camera",
                "centre": [0.0, 0.0, disc_distance],
                **window,
            })
            if str(row["body"]).strip().lower() == "saturn":
                discs.append({
                    "body": "Saturn Rings",
                    "angular_diameter_deg": float(
                        truth["phase6_saturn_rings_angular_diameter_deg"]),
                    "moon_widths": float(
                        truth["phase6_saturn_rings_moon_widths"]),
                    "disc_distance_units": disc_distance,
                    "disc_radius_units": disc_radius_units(
                        float(truth[
                            "phase6_saturn_rings_angular_diameter_deg"]),
                        disc_distance),
                    "orientation": "face_camera",
                    # Rings are an annulus in front of the globe
                    # disc, never a second solid coplanar disc.
                    "centre": [0.0, 0.0, disc_distance - 0.05],
                    "inner_angular_diameter_deg": float(
                        truth["phase6_saturn_angular_diameter_deg"]),
                    **window,
                })
    record = {
        "id": aid,
        "kind": "horizon_landmark",
        "declaration": decl,
        "plate_points_xy": [[float(x), float(y)] for x, y in points],
        "plate_distance_units": plate_distance,
        "plate_width_units": plate_width,
        "disc_distance_units": disc_distance,
        "rows": rows,
        "discs": discs,
        "sun_engulfment_reveal": reveal,
        "body_radii_km": {
            str(row["body"]): float(BODY_RADII_KM[str(row["body"])])
            for row in rows if str(row["body"]) in BODY_RADII_KM},
        "truth": truth,
    }
    return record, truth


def _meteor_stream_sample(
    rng: np.random.Generator,
    count: int,
    actor: Any,
    mu: float,
    parent_pos: np.ndarray,
    parent_vel: np.ndarray,
    orientation: tuple[float, float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Seeded parent-orbit stream sample in AU and AU/yr.

    Semi-major axis, eccentricity and perihelion use the declared
    ranges. Orientation stays near the parent body orbit when the
    film declares it. Mean anomaly is uniform, so grains spread
    along the stream instead of sitting in one clump.
    """
    from sim_core.particles import elements_to_state

    a_center = float(actor.a_center_au or 1.0)
    a = a_center * (1.0 + rng.uniform(
        -float(actor.a_rel_width), float(actor.a_rel_width), size=count))
    e_lo = float(actor.e_min if actor.e_min is not None else 0.0)
    e_hi = float(actor.e_max if actor.e_max is not None else 0.9)
    e = rng.uniform(e_lo, e_hi, size=count)
    q_lo = float(actor.q_min_au) if actor.q_min_au is not None else 0.0
    q_hi = float(actor.q_max_au) if actor.q_max_au is not None else np.inf
    # Rejection-resample only the rows outside the declared q band.
    for _ in range(200):
        q = a * (1.0 - e)
        bad = (q < q_lo) | (q > q_hi)
        if not np.any(bad):
            break
        n_bad = int(np.sum(bad))
        a[bad] = a_center * (1.0 + rng.uniform(
            -float(actor.a_rel_width), float(actor.a_rel_width),
            size=n_bad))
        e[bad] = rng.uniform(e_lo, e_hi, size=n_bad)
    else:
        raise ValueError("meteor_stream q band cannot be sampled from "
                         "the declared a/e ranges")
    if orientation is None:
        inc = np.radians(rng.uniform(
            0.0, float(actor.incl_max_deg), size=count))
        node = rng.uniform(0.0, 2.0 * math.pi, size=count)
        argp = rng.uniform(0.0, 2.0 * math.pi, size=count)
    else:
        inc0, node0, argp0 = (math.radians(float(v)) for v in orientation)
        inc = np.clip(inc0 + rng.normal(
            scale=math.radians(2.0), size=count), 0.0, math.pi)
        node = node0 + rng.normal(scale=math.radians(3.0), size=count)
        argp = argp0 + rng.normal(scale=math.radians(3.0), size=count)
    mean_anom = rng.uniform(0.0, 2.0 * math.pi, size=count)
    # Local Kepler solve keeps this helper independent of sampler
    # internals while using the shared elements-to-state conversion.
    ecc_anom = mean_anom + e * np.sin(mean_anom)
    for _ in range(50):
        step = ((ecc_anom - e * np.sin(ecc_anom) - mean_anom)
                / np.maximum(1.0 - e * np.cos(ecc_anom), 1e-12))
        ecc_anom = ecc_anom - step
        if float(np.max(np.abs(step))) < 1e-13:
            break
    true_anom = 2.0 * np.arctan2(
        np.sqrt(1.0 + e) * np.sin(ecc_anom / 2.0),
        np.sqrt(np.maximum(1.0 - e, 1e-15)) * np.cos(ecc_anom / 2.0))
    pos, vel = elements_to_state(
        a, e, inc, node, argp, true_anom, float(mu))
    return (pos + np.asarray(parent_pos, dtype=np.float64)[None, :],
            vel + np.asarray(parent_vel, dtype=np.float64)[None, :])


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


def _relative_trail_scene_xyz(
    names: list[str],
    pos_au: np.ndarray,
    scheme: str,
    scale_params: dict[str, Any],
    frame_body: str,
    scale: float,
) -> np.ndarray:
    """Per-body trail positions in another body's frame (Rig v7 P3).

    Linear maps plot r_body - r_frame at units_per_phys times the
    declared display scale. Log maps send the scaled relative AU
    through the same scale map as the bodies, so the rosette
    compresses with the scene instead of using a second law.
    """
    from sim_core.synodic_chords import relative_trail_xyz

    lowered = [str(n).strip().lower() for n in names]
    key = str(frame_body).strip().lower()
    if key not in lowered:
        raise ValueError(
            f"trail_frame_body {frame_body!r} is not one of the "
            f"actor bodies {names}")
    frame_idx = lowered.index(key)
    frame_pos = pos_au[:, frame_idx, :]
    out = np.zeros_like(pos_au, dtype=np.float64)
    for idx in range(len(names)):
        if scheme == "linear_v1":
            out[:, idx, :] = relative_trail_xyz(
                pos_au[:, idx, :], frame_pos,
                float(scale_params.get("units_per_phys", 1.0)),
                scale=float(scale))
        else:
            rel_au = (pos_au[:, idx, :] - frame_pos) * float(scale)
            out[:, idx, :] = _map_positions(scheme, rel_au, scale_params)
    return out


def _slug_key(name: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in str(name).lower()).strip("_")


def _quadratic_preroll(arr: np.ndarray, n_pre: int) -> np.ndarray:
    """Past scene positions from the first three frames, oldest first.

    ``arr`` is (frames, bodies, 3); the result is (n_pre, bodies, 3),
    the shape the runner and hook report read. The inline form this
    replaces broadcast frame 0 to (1, n_pre, bodies, 3), so both
    readers silently dropped the pre-roll and Gate B3 measured no
    frame-0 trail span on the Galactic probe film.
    """
    pos = np.asarray(arr, dtype=np.float64)
    if pos.ndim != 3 or pos.shape[0] < 3:
        raise ValueError("quadratic preroll needs (frames>=3, bodies, 3)")
    v0 = pos[1] - pos[0]
    acc = pos[2] - 2.0 * pos[1] + pos[0]
    steps = np.arange(int(n_pre), 0, -1, dtype=np.float64)
    return (pos[0][None, :, :]
            - steps[:, None, None] * v0[None, :, :]
            + 0.5 * (steps ** 2)[:, None, None] * acc[None, :, :])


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
    # Phase 6 declarations and unset optional scheme parameters are
    # not scale-map inputs; an explicit None would override a
    # scheme default (cosmic_zoom r_ref) and crash the map.
    scale_params.pop("phase6", None)
    scale_params = {k: v for k, v in scale_params.items() if v is not None}
    ephemeris_fallbacks: set[str] = set()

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
    ensemble_unit_au_map: dict[str, tuple[float, np.ndarray]] = {}
    nbody_init_states: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, dict[int, PrimaryPhysics] | None, str]] = {}
    actors_meta: list[dict[str, Any]] = []
    sun_scene_xyz = np.zeros((n_frames, 3), dtype=np.float64)
    tracked_stars_all: list[str] = []
    integrated_particle_swarms: dict[str, dict[str, Any]] = {}
    # Dense-refined tidal breach states keyed (donor, bh) lowercase.
    # A close encounter crosses the tidal radius between film
    # frames, so frame-sampled separations can miss the breach
    # entirely; the ensemble branch refines densely and hands the
    # breach state to the tidal swarm branch here.
    tidal_breach_hints: dict[tuple[str, str], dict[str, Any]] = {}
    truth_events: list[dict[str, Any]] = []
    rot_sign = 1.0
    omega_gal = 0.0
    r0_kpc = 8.178

    phase6_decls = _phase6_decls(spec)
    script_shape_decl = phase6_decls.get("script_shape") or {}
    for actor in spec.actors:
        aid = actor.id
        prefix = f"actor_{aid}"
        if actor.kind == "limb_foreground":
            record, arrays, truth = _limb_actor_record(
                actor.model_dump(), aid, prefix)
            npz_payload.update(arrays)
            summary.update(truth)
            actors_meta.append(record)
            summary.setdefault("disclosures", []).append({
                "actor": aid, "structure": "limb_foreground",
                "text": record["disclosure"]})
        elif actor.kind == "horizon_landmark":
            record, truth = _horizon_actor_record(
                actor.model_dump(), aid, n_frames)
            summary.update(truth)
            actors_meta.append(record)
        elif actor.kind == "orbit_event_trigger":
            # Sonification unit: phase crossings baked once here
            # drive the runner beat-marker line blink, the HUD Lissajous
            # inset and the audio drum stamps. One event list,
            # one timestamp per crossing, no later alignment.
            from sim_core.orbit_events import (
                OrbitEventBody, TempoSchedule, bake_orbit_events,
                lissajous_points)

            decl = actor.model_dump()
            tempo = TempoSchedule(
                speedup_start=float(actor.speedup_start),
                speedup_final=float(actor.speedup_final),
                hold_until_sec=float(actor.hold_until_sec),
                ramp_end_sec=float(actor.ramp_end_sec))
            bodies = [OrbitEventBody(
                name=b.name, period_days=float(b.period_days),
                orbit_radius_units=float(b.orbit_radius_units),
                radius_units=float(b.radius_units),
                color_hex=b.color_hex,
                phase0_cycles=float(b.phase0_cycles),
                mass_ratio_to_primary=float(
                    b.mass_ratio_to_primary))
                for b in actor.bodies]
            baked = bake_orbit_events(
                primary_name=actor.primary_name, bodies=bodies,
                tempo=tempo, t_sec=t_sec, fps=int(spec.fps),
                duration_sec=float(spec.duration_sec),
                trigger_phase_cycles=float(
                    actor.trigger_phase_cycles),
                drum_max_rate_hz=float(actor.drum_max_rate_hz),
                hit_decay_sec=float(actor.hit_decay_sec),
                lissajous_pairs=actor.lissajous_pairs,
                lissajous_fade_start_sec=(
                    actor.lissajous_fade_start_sec),
                lissajous_fade_end_sec=(
                    actor.lissajous_fade_end_sec))
            summary.update(baked.truth)
            event_dicts = [ev.to_dict() for ev in baked.events]
            summary["orbit_events"] = event_dicts
            npz_payload[f"{prefix}_names"] = np.asarray(baked.names)
            npz_payload[f"{prefix}_scene_xyz"] = baked.scene_xyz
            npz_payload[f"{prefix}_phase_cycles"] = \
                baked.phase_cycles
            npz_payload[f"{prefix}_rate_hz"] = baked.rate_hz
            npz_payload[f"{prefix}_speedup"] = baked.speedup
            npz_payload[f"{prefix}_hit_strength"] = \
                baked.hit_strength
            npz_payload[f"{prefix}_marker_line_xyz"] = \
                baked.marker_line_xyz
            npz_payload[f"{prefix}_marker_blink"] = \
                baked.marker_blink
            npz_payload[f"{prefix}_dot_alpha"] = baked.dot_alpha
            npz_payload[f"{prefix}_lissajous_alpha"] = \
                baked.lissajous_alpha
            npz_payload[f"{prefix}_event_t_sec"] = np.array(
                [ev.t_sec for ev in baked.events], dtype=np.float64)
            npz_payload[f"{prefix}_event_body_index"] = np.array(
                [ev.body_index for ev in baked.events],
                dtype=np.int64)
            for idx, b_name in enumerate(baked.names):
                _register_body_anchor(
                    anchor_map, vel_map, b_name,
                    baked.scene_xyz[:, idx, :])
            # Barycentre anchor: the origin the primary wobbles
            # around. Camera lock targets the primary anchor; the
            # two differ by the baked sub-pixel offset.
            anchor_map["barycenter"] = np.zeros(
                (n_frames, 3), dtype=np.float64)
            anchor_map["barycentre"] = anchor_map["barycenter"]
            ellipses_scene: dict[str, str] = {}
            ring_ang = np.linspace(0.0, 2.0 * np.pi, 240,
                                   endpoint=False)
            for idx, body in enumerate(bodies):
                ring = np.column_stack([
                    body.orbit_radius_units * np.cos(ring_ang),
                    body.orbit_radius_units * np.sin(ring_ang),
                    np.zeros_like(ring_ang)])
                ell_key = f"{prefix}_ellipse_{idx}_scene_xyz"
                npz_payload[ell_key] = ring
                ellipses_scene[body.name] = ell_key
            by_name = {b.name: b for b in bodies}
            lissajous_curves = []
            for pair in actor.lissajous_pairs:
                pts = lissajous_points(
                    by_name[pair[0]], by_name[pair[1]], tempo)
                lissajous_curves.append({
                    "pair": [str(pair[0]), str(pair[1])],
                    "ratio": float(
                        by_name[pair[1]].period_seconds
                        / by_name[pair[0]].period_seconds),
                    "color_hex": by_name[pair[0]].color_hex,
                    "points": [[float(x), float(y)]
                               for x, y in pts],
                })
            radii_map = {actor.primary_name: float(
                actor.primary_radius_units)}
            colors_map = {actor.primary_name:
                          actor.primary_color_hex}
            for body in bodies:
                radii_map[body.name] = float(body.radius_units)
                colors_map[body.name] = body.color_hex
            actors_meta.append({
                "id": aid,
                "kind": "orbit_event_trigger",
                "names": baked.names,
                "names_key": f"{prefix}_names",
                "pos_key": f"{prefix}_scene_xyz",
                "ellipse_keys": ellipses_scene,
                "radii_units": radii_map,
                "colors": colors_map,
                "trails": bool(actor.trails),
                "trail_px": float(actor.trail_px),
                "primary_name": actor.primary_name,
                "declaration": decl,
                "orbit_events": {
                    "events": event_dicts,
                    "phase_key": f"{prefix}_phase_cycles",
                    "rate_key": f"{prefix}_rate_hz",
                    "speedup_key": f"{prefix}_speedup",
                    "hit_strength_key":
                        f"{prefix}_hit_strength",
                    "marker_style": "radial_line_slight_blink",
                    "marker_line_key":
                        f"{prefix}_marker_line_xyz",
                    "marker_blink_key":
                        f"{prefix}_marker_blink",
                    "dot_alpha_key": f"{prefix}_dot_alpha",
                    "lissajous_alpha_key":
                        f"{prefix}_lissajous_alpha",
                    "trigger_phase_cycles": float(
                        actor.trigger_phase_cycles),
                    "drum_max_rate_hz": float(
                        actor.drum_max_rate_hz),
                    "lissajous": lissajous_curves,
                },
            })
            summary.setdefault("disclosures", []).append({
                "actor": aid, "structure": "orbit_event_trigger",
                "text": (
                    "Orbit periods, phase crossings, drum rate "
                    "and final pitch are true values from the "
                    "declared periods. Body sizes and orbit radii "
                    "are display units scaled for visibility. "
                    "A radial line at the trigger phase marks "
                    "where each beat is generated and blinks "
                    "slightly as a moon reaches it. Moon dots "
                    "fade when the orbit rate passes what the "
                    "frame rate can sample; the phase and the "
                    "audio never slow down.")})
        elif actor.kind == "ephemeris_bodies" and (
                getattr(actor, "layout_mode", None) in (
                    "comparative_lineup", "vertical_solar_stack")
                or script_shape_decl.get("layout_mode")
                == "comparative_lineup"):
            # P6.2 spin race / Rig v7 P4 vertical stack: bodies stage
            # in the declared layout on one shared clock, not at
            # heliocentric positions. Truth rows come from
            # script_shapes; the runner builds the spheres from the
            # actor record.
            from sim_core.script_shapes import (
                comparative_lineup, spin_race_truth,
                vertical_solar_stack, vertical_stack_truth)

            layout_mode = getattr(actor, "layout_mode", None) \
                or "comparative_lineup"
            decls = _phase6_decls(spec)
            shape = decls.get("script_shape") or {}
            clock_h = float(shape.get("clock_hours_per_sec") or 6.0)
            if layout_mode == "vertical_solar_stack":
                rows = vertical_solar_stack(
                    clock_hours_per_sec=clock_h,
                    duration_sec=float(spec.duration_sec))
                if [r["body"] for r in rows] != list(actor.bodies):
                    raise ValueError(
                        f"vertical_solar_stack {aid}: bodies must be "
                        "Sun through Neptune in order")
                summary.update(vertical_stack_truth(
                    clock_hours_per_sec=clock_h,
                    duration_sec=float(spec.duration_sec)))
            else:
                rows = comparative_lineup(
                    list(actor.bodies), clock_hours_per_sec=clock_h,
                    duration_sec=float(spec.duration_sec))
                summary.update(spin_race_truth(
                    list(actor.bodies), clock_hours_per_sec=clock_h,
                    duration_sec=float(spec.duration_sec)))
            b_names = [r["body"] for r in rows]
            scene_xyz = np.zeros((n_frames, len(rows), 3), dtype=np.float64)
            for b_idx, row in enumerate(rows):
                scene_xyz[:, b_idx, :] = np.asarray(
                    row["position_units"], dtype=np.float64)
                _register_body_anchor(
                    anchor_map, vel_map, row["body"],
                    scene_xyz[:, b_idx, :])
            npz_payload[f"{prefix}_names"] = np.asarray(b_names)
            npz_payload[f"{prefix}_scene_xyz"] = scene_xyz
            radii = {
                r["body"]: float(actor.radii_units.get(
                    r["body"], r["display_radius_units"]))
                for r in rows}
            actors_meta.append({
                "id": aid,
                "kind": "ephemeris_bodies",
                "layout_mode": layout_mode,
                "names": b_names,
                "names_key": f"{prefix}_names",
                "pos_key": f"{prefix}_scene_xyz",
                "radii_units": radii,
                "colors": dict(actor.colors),
                "trails": False,
                "trail_px": float(actor.trail_px),
                "orientation": actor.orientation,
                "spin_mode": actor.spin_mode or spec.frame.spin_mode,
                "kernel": actor.kernel,
                "lineup_rows": [
                    {**r, "position_units": list(r["position_units"])}
                    for r in rows],
                "clock_hours_per_sec": clock_h,
                "reference_grid": decls.get("reference_grid"),
                "script_shape": shape or None,
            })
            summary.setdefault("disclosures", []).append({
                "actor": aid, "structure": layout_mode,
                "text": "Stack and lineup radii are log-compressed "
                        "for readability; spin periods and revolutions "
                        "are true IAU 2018 values on one shared clock. "
                        "Body sizes and distances on screen are not "
                        "to scale."})
        elif actor.kind == "ephemeris_bodies":
            jpl = _open_ephemeris(resolved_data, actor.kernel)
            try:
                jd_arr = tc["jd"] if "jd" in tc else (actor.epoch_jd + (t_yr - t_yr[0]) * DAYS_PER_JULIAN_YR)
                b_names = list(actor.bodies)
                raw_pos_au = np.zeros((n_frames, len(b_names), 3), dtype=np.float64)
                raw_vel_au_yr = np.zeros((n_frames, len(b_names), 3), dtype=np.float64)
                earth_helio_au = np.zeros((n_frames, 3), dtype=np.float64)
                earth_in_list = any(b.strip().lower() == "earth" for b in b_names)
                for f_idx, jd_val in enumerate(jd_arr):
                    sun_p, sun_v = _state_ssb(jpl, "Sun", float(jd_val), ephemeris_fallbacks)
                    if actor.orientation == "iau_2018" and not earth_in_list:
                        ep, _ = _state_ssb(jpl, "Earth", float(jd_val), ephemeris_fallbacks)
                        earth_helio_au[f_idx] = ep - sun_p
                    for b_idx, b_name in enumerate(b_names):
                        bp, bv = _state_ssb(jpl, b_name, float(jd_val), ephemeris_fallbacks)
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

                # Undefined entries are 0.0 placeholders ONLY where
                # the companion *_valid mask is False: the Sun has
                # no subsolar point, Earth's ring opening as seen
                # from Earth is undefined, and a body without IAU
                # elements has no column values. 0.0 deg is itself
                # physical (equinox / edge-on ring), so substituting
                # it silently corrupts truth semantics; the mask is
                # the declaration of undefined, and consumers must
                # check it. Placeholders stay finite because
                # verify_truth rejects non-finite arrays.
                subsolar_lat_arr = np.zeros((n_frames, len(b_names)), dtype=np.float64)
                subsolar_lon_arr = np.zeros((n_frames, len(b_names)), dtype=np.float64)
                ring_open_arr = np.zeros((n_frames, len(b_names)), dtype=np.float64)
                sidereal_rot_arr = np.zeros((n_frames, len(b_names)), dtype=np.float64)
                solar_days_arr = np.zeros((n_frames, len(b_names)), dtype=np.float64)
                subsolar_valid_arr = np.zeros((n_frames, len(b_names)), dtype=bool)
                ring_open_valid_arr = np.zeros((n_frames, len(b_names)), dtype=bool)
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
                                subsolar_valid_arr[f_idx, b_idx] = True
                            earth_v = earth_helio_au[f_idx] - raw_pos_au[f_idx, b_idx]
                            if float(np.linalg.norm(earth_v)) > 1e-12:
                                ring_open_arr[f_idx, b_idx] = iau_orient.ring_opening_deg(b_name, float(jd_val), earth_v)
                                ring_open_valid_arr[f_idx, b_idx] = True

                    npz_payload[f"{prefix}_subsolar_lat_deg_{b_name}"] = subsolar_lat_arr[:, b_idx]
                    npz_payload[f"{prefix}_subsolar_lon_deg_{b_name}"] = subsolar_lon_arr[:, b_idx]
                    npz_payload[f"{prefix}_ring_earth_opening_deg_{b_name}"] = ring_open_arr[:, b_idx]
                    npz_payload[f"{prefix}_subsolar_valid_{b_name}"] = subsolar_valid_arr[:, b_idx]
                    npz_payload[f"{prefix}_ring_earth_opening_valid_{b_name}"] = ring_open_valid_arr[:, b_idx]
                    npz_payload[f"{prefix}_sidereal_rotations_{b_name}"] = sidereal_rot_arr[:, b_idx]
                    npz_payload[f"{prefix}_solar_days_{b_name}"] = solar_days_arr[:, b_idx]

                npz_payload[f"{prefix}_subsolar_lat_deg"] = subsolar_lat_arr
                npz_payload[f"{prefix}_subsolar_lon_deg"] = subsolar_lon_arr
                npz_payload[f"{prefix}_ring_earth_opening_deg"] = ring_open_arr
                npz_payload[f"{prefix}_sidereal_rotations"] = sidereal_rot_arr
                npz_payload[f"{prefix}_solar_days"] = solar_days_arr
                npz_payload[f"{prefix}_subsolar_valid"] = subsolar_valid_arr
                npz_payload[f"{prefix}_ring_earth_opening_valid"] = ring_open_valid_arr
                npz_payload["subsolar_lat_deg"] = subsolar_lat_arr
                npz_payload["subsolar_lon_deg"] = subsolar_lon_arr
                npz_payload["ring_earth_opening_deg"] = ring_open_arr
                npz_payload["subsolar_valid"] = subsolar_valid_arr
                npz_payload["ring_earth_opening_valid"] = ring_open_valid_arr
                npz_payload["sidereal_rotations"] = sidereal_rot_arr
                npz_payload["solar_days"] = solar_days_arr

            radii = {
                b: float(actor.radii_units.get(b, _DEFAULT_BODY_RADII.get(b.lower(), 0.22)))
                for b in b_names
            }
            rel_trail_key = None
            if getattr(actor, "trail_frame_body", None):
                rel_xyz = _relative_trail_scene_xyz(
                    b_names, raw_pos_au, scheme, scale_params,
                    str(actor.trail_frame_body),
                    float(actor.trail_frame_scale))
                rel_trail_key = f"{prefix}_relative_trail_xyz"
                npz_payload[rel_trail_key] = rel_xyz
                summary.setdefault("disclosures", []).append({
                    "actor": aid, "structure": "relative_frame_trail",
                    "text": (
                        f"Relative trail plots each body in the "
                        f"{actor.trail_frame_body} frame at "
                        f"{float(actor.trail_frame_scale):g}x display "
                        "scale; readouts show true values.")})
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
                    "relative_trail_key": rel_trail_key,
                    "trail_frame_body": getattr(actor, "trail_frame_body", None),
                    "trail_frame_scale": float(
                        getattr(actor, "trail_frame_scale", 1.0)),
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
            k_rel_trail_key = None
            if getattr(actor, "trail_frame_body", None):
                k_rel_xyz = _relative_trail_scene_xyz(
                    k_names, k_pos_au, scheme, scale_params,
                    str(actor.trail_frame_body),
                    float(actor.trail_frame_scale))
                k_rel_trail_key = f"{prefix}_relative_trail_xyz"
                npz_payload[k_rel_trail_key] = k_rel_xyz
                summary.setdefault("disclosures", []).append({
                    "actor": aid, "structure": "relative_frame_trail",
                    "text": (
                        f"Relative trail plots each body in the "
                        f"{actor.trail_frame_body} frame at "
                        f"{float(actor.trail_frame_scale):g}x display "
                        "scale; readouts show true values.")})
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
                    "relative_trail_key": k_rel_trail_key,
                    "trail_frame_body": getattr(actor, "trail_frame_body", None),
                    "trail_frame_scale": float(
                        getattr(actor, "trail_frame_scale", 1.0)),
                }
            )

        elif actor.kind == "nbody_group" and \
                getattr(actor, "ensemble", None) is not None:
            # P6.4 selected chaotic encounter (T6.4): initial
            # conditions are the ledger's selected seed, integrated
            # with the declared PN order. The base rate rides the
            # summary so cards print k in n, never the hero alone.
            from sim_core.ensemble import (
                EnsembleConfig, initial_conditions, load_ledger)
            from sim_core.constants import AU_TO_KM

            ens = actor.ensemble
            ledger_path = Path(ens.ledger)
            if not ledger_path.is_absolute():
                candidates = []
                if getattr(spec, "_source_dir", None) is not None:
                    candidates.append(spec._source_dir / ledger_path)
                candidates.append(Path("films") / spec.slug / ledger_path)
                candidates.append(ledger_path)
                ledger_path = next(
                    (c for c in candidates if c.is_file()), candidates[0])
            if not ledger_path.is_file():
                raise FileNotFoundError(
                    f"nbody_group[{aid}] ensemble ledger not found: "
                    f"{ens.ledger} (looked beside the spec)")
            ledger = load_ledger(ledger_path)
            if ledger.selected_seed != ens.selected_seed:
                raise ValueError(
                    f"ensemble ledger selected_seed "
                    f"{ledger.selected_seed} disagrees with spec "
                    f"{ens.selected_seed}")
            if not ledger.stable:
                raise ValueError(
                    "ensemble selected seed is not stable under "
                    "+/-1e-11 velocity jitter (T6.4)")
            if sum(ledger.counts.values()) != ledger.ensemble_n:
                raise ValueError("ensemble ledger counts do not sum to n")
            cfg_fields = {
                k: ledger.config[k] for k in (
                    "n_trials", "seed0", "binary_separation",
                    "start_radius", "impact_param_max", "speed_min",
                    "speed_max", "duration", "length_unit_km",
                    "wd_radius_km", "roche_eta", "pn1", "gw_25pn",
                    "target_outcome") if k in ledger.config}
            cfg_fields["masses_msun"] = tuple(
                float(m) for m in ledger.config["masses_msun"])
            config = EnsembleConfig(**cfg_fields)
            if config.pn_disclosure != ens.pn_order:
                raise ValueError(
                    f"ensemble ledger PN order "
                    f"{config.pn_disclosure!r} disagrees with spec "
                    f"{ens.pn_order!r} (T6.4)")
            if bool(getattr(ens, "gw_25pn", False)) != bool(config.gw_25pn):
                raise ValueError(
                    "ensemble spec gw_25pn disagrees with the ledger "
                    "config; the bake runs the ledger physics, so a "
                    "2.5PN disclosure without simulated 2.5PN (or "
                    "the reverse) is refused (T6.4)")
            b_names = [str(eb.get("name") or f"Extra_{i}")
                       for i, eb in enumerate(actor.extra_bodies)]
            masses_arr = np.asarray(
                [float(eb["mass_msun"]) for eb in actor.extra_bodies],
                dtype=np.float64)
            if not np.allclose(masses_arr, config.masses_msun):
                raise ValueError(
                    f"ensemble extra_bodies masses {list(masses_arr)} "
                    f"disagree with ledger {list(config.masses_msun)}")
            # Ledger/bake parity (ARCH-02): the selected seed is
            # integrated with the SAME sim_core.ensemble integrator
            # and physics that produced the ledger counts, including
            # gw_25pn when the ledger config enables it. The old
            # branch re-integrated with ias15 plus primary-only 1PN
            # and silently dropped 2.5PN while stamping the ledger
            # PN disclosure on the summary: one film, two physics
            # engines. actor.method / primary_physics declarations
            # no longer steer this branch.
            from sim_core.ensemble import integrate_batch

            pos_u, vel_u = initial_conditions(
                config, [int(ens.selected_seed)])
            unit_au = float(config.length_unit_km) / AU_TO_KM
            # Velocity unit sqrt(G Msun / L) in AU/yr.
            vel_unit = math.sqrt(G_AU_YR_MSUN / unit_au)
            # Film clock to ensemble time units. The spec clock is
            # authored so the film spans config.duration; refuse a
            # clock that would run past the ledger integration.
            t_ens = ((t_yr - t_yr[0]) * DAYS_PER_JULIAN_YR * 86400.0
                     / config.time_unit_seconds)
            if float(t_ens[-1]) > float(config.duration) + 1e-6:
                raise ValueError(
                    f"ensemble film clock spans {float(t_ens[-1]):.4f} "
                    f"sim time units, past the ledger duration "
                    f"{config.duration:g}; retime the spec clock or "
                    f"rebuild the ledger")
            t_ens = np.minimum(t_ens, float(config.duration))
            ens_sim = integrate_batch(
                config, pos_u, vel_u, sample_times=t_ens)
            pos_units = ens_sim["sample_pos"][:, 0, :, :]
            vel_units = ens_sim["sample_vel"][:, 0, :, :]
            pos_au_all = pos_units * unit_au
            vel_au_all = vel_units * vel_unit
            helio_au = pos_au_all - pos_au_all[:, 0:1, :]
            helio_vel = vel_au_all - vel_au_all[:, 0:1, :]
            # Scene positions map ensemble length units (not AU)
            # through the declared scale map: 9 units at inner_scale
            # 3 fills the frame; 0.06 AU would not. Physical AU
            # stays in pos_au / phys maps for the swarm and truth.
            scene_xyz = _map_positions(scheme, pos_units, scale_params)
            npz_payload[f"{prefix}_names"] = np.asarray(b_names)
            npz_payload[f"{prefix}_pos_au"] = helio_au
            npz_payload[f"{prefix}_scene_xyz"] = scene_xyz
            sep_bh_wd_u = np.linalg.norm(
                pos_units[:, 0] - pos_units[:, 2], axis=1)
            npz_payload[f"{prefix}_bh_wd_separation_units"] = sep_bh_wd_u
            # Sonification producer: BH-WD orbital omega from the
            # integrated separation and pair mass (SI).
            _sep_km = np.maximum(
                sep_bh_wd_u * float(config.length_unit_km), 1.0)
            _mass_kg = float(masses_arr[0] + masses_arr[2]) * 1.98847e30
            npz_payload["sonification_omega_rad_s"] = np.sqrt(
                6.67430e-11 * _mass_kg / (_sep_km * 1000.0) ** 3)
            npz_payload["sonification_t_sec"] = np.asarray(
                t_sec, dtype=np.float64)
            summary["sonification_omega_source"] = (
                "BH-WD separation x length_unit_km, pair mass")
            summary["ensemble_k"] = int(ledger.ensemble_k)
            summary["ensemble_n"] = int(ledger.ensemble_n)
            summary["ensemble_base_rate"] = ledger.base_rate_text
            summary["ensemble_selected_seed"] = int(ens.selected_seed)
            summary["ensemble_pn_order"] = config.pn_disclosure
            summary["ensemble_gw_25pn"] = bool(config.gw_25pn)
            summary["ensemble_integrator"] = (
                "sim_core.ensemble rk4_adaptive_close_passage "
                "(same as ledger)")
            summary["ensemble_target_outcome"] = ledger.target_outcome
            summary["ensemble_counts"] = dict(ledger.counts)
            summary["tidal_radius_km"] = float(
                config.tidal_radius_units * config.length_unit_km)
            # True minimum from the integrator's inward periapsis
            # detection, not only frame samples.
            summary["ensemble_min_bh_wd_separation_units"] = float(
                ens_sim["min_separations"][0, 1])
            # Newtonian energy / angular-momentum drift of the
            # sampled states (diagnostic; 1PN terms move the
            # Newtonian energy at their own small order).
            def _newtonian_energy(pos_uu, vel_uu):
                kinetic = 0.5 * np.sum(
                    masses_arr[None, :, None] * vel_uu ** 2,
                    axis=(1, 2))
                potential = np.zeros(len(pos_uu))
                for i_i, j_j in ((0, 1), (0, 2), (1, 2)):
                    potential -= (masses_arr[i_i] * masses_arr[j_j]
                                  / np.linalg.norm(
                                      pos_uu[:, i_i] - pos_uu[:, j_j],
                                      axis=1))
                return kinetic + potential

            energies = _newtonian_energy(pos_units, vel_units)
            summary["energy_drift_max"] = float(
                np.max(np.abs(energies - energies[0]))
                / max(abs(float(energies[0])), 1e-30))
            angmom = np.sum(
                masses_arr[None, :, None]
                * np.cross(pos_units, vel_units), axis=1)
            summary["angmom_drift_max"] = float(
                np.max(np.linalg.norm(angmom - angmom[0], axis=1))
                / max(float(np.linalg.norm(angmom[0])), 1e-30))
            from sim_core.tidal_disruption import find_breach

            breach = find_breach(
                t_sec, sep_bh_wd_u, float(config.tidal_radius_units))
            if breach is None:
                # Frame sampling misses a fast pericentre: refine
                # densely around the closest frame with the same
                # ensemble integrator and physics, then hand the
                # breach state to the tidal swarm branch.
                i_min = int(np.argmin(sep_bh_wd_u))
                i0 = max(0, i_min - 3)
                i1 = min(n_frames - 1, i_min + 3)
                dense_t_ens = np.linspace(
                    float(t_ens[i0]), float(t_ens[i1]), 6001)
                dense = integrate_batch(
                    config,
                    pos_units[i0][None, :, :],
                    vel_units[i0][None, :, :],
                    sample_times=dense_t_ens - dense_t_ens[0],
                    duration=float(dense_t_ens[-1] - dense_t_ens[0]))
                dense_pos_u = dense["sample_pos"][:, 0, :, :]
                dense_vel_u = dense["sample_vel"][:, 0, :, :]
                dense_sep_u = np.linalg.norm(
                    dense_pos_u[:, 0] - dense_pos_u[:, 2], axis=1)
                summary["ensemble_min_bh_wd_separation_units"] = float(
                    min(float(ens_sim["min_separations"][0, 1]),
                        float(dense_sep_u.min())))
                dense_breach = find_breach(
                    dense_t_ens, dense_sep_u,
                    float(config.tidal_radius_units))
                if dense_breach is not None:
                    d_idx = int(dense_breach.index)
                    frame_f = float(np.interp(
                        float(dense_t_ens[d_idx]),
                        t_ens, np.arange(n_frames)))
                    b_frame = int(min(n_frames - 1,
                                      max(0, round(frame_f))))
                    t_breach_sec = float(np.interp(
                        float(dense_t_ens[d_idx]), t_ens, t_sec))
                    summary["ensemble_breach_frame"] = b_frame
                    summary["ensemble_breach_time_sec"] = t_breach_sec
                    summary["ensemble_breach_dense_refined"] = True
                    truth_events.append({
                        "kind": "tidal_breach", "body": b_names[2],
                        "t_sec": t_breach_sec})
                    tidal_breach_hints[(
                        b_names[2].strip().lower(),
                        b_names[0].strip().lower())] = {
                        "frame": b_frame,
                        "t_sec": t_breach_sec,
                        "donor_pos_au": (
                            (dense_pos_u[d_idx, 2]
                             - dense_pos_u[d_idx, 0]) * unit_au),
                        "donor_vel_au_yr": (
                            (dense_vel_u[d_idx, 2]
                             - dense_vel_u[d_idx, 0]) * vel_unit),
                        "bh_pos_au": np.zeros(3),
                        "bh_vel_au_yr": np.zeros(3),
                        "min_separation_units": float(
                            dense_sep_u.min()),
                    }
            if breach is not None:
                summary["ensemble_breach_frame"] = int(breach.index)
                summary["ensemble_breach_time_sec"] = float(breach.t_breach)
                truth_events.append({
                    "kind": "tidal_breach", "body": b_names[2],
                    "t_sec": float(breach.t_breach)})
            extra_radii = {
                str(eb["name"]): float(eb["radius_units"])
                for eb in actor.extra_bodies if "radius_units" in eb}
            extra_colors = {
                str(eb["name"]): str(eb["color_hex"])
                for eb in actor.extra_bodies if "color_hex" in eb}
            for idx, b_name in enumerate(b_names):
                _register_body_anchor(
                    anchor_map, vel_map, b_name, scene_xyz[:, idx, :])
                phys_pos_map[b_name.lower()] = helio_au[:, idx, :]
                phys_frame_map[b_name.lower()] = "equatorial"
                phys_vel_map[b_name.lower()] = helio_vel[:, idx, :]
                phys_mass_map[b_name.lower()] = float(masses_arr[idx])
                ensemble_unit_au_map[b_name.lower()] = (
                    float(unit_au), pos_units[:, 0, :].copy())
            actors_meta.append({
                "id": aid, "kind": "nbody_group",
                "method": "ensemble_rk4", "names": b_names,
                "names_key": f"{prefix}_names",
                "pos_key": f"{prefix}_scene_xyz",
                "radii_units": {
                    b: extra_radii.get(b, 0.3) for b in b_names},
                "colors": extra_colors,
                "trails": bool(actor.trails),
                "ensemble": {
                    "ledger": str(ens.ledger),
                    "selected_seed": int(ens.selected_seed),
                    "pn_order": config.pn_disclosure,
                    "gw_25pn": bool(config.gw_25pn),
                    "integrator": "rk4_adaptive_close_passage",
                    "ensemble_k": int(ledger.ensemble_k),
                    "ensemble_n": int(ledger.ensemble_n),
                    "base_rate": ledger.base_rate_text,
                    "length_unit_km": float(config.length_unit_km),
                },
            })
            summary.setdefault("disclosures", []).append({
                "actor": aid, "structure": "ensemble",
                "text": f"Selected seed {ens.selected_seed} of "
                        f"{ledger.base_rate_text}; physics "
                        f"{config.pn_disclosure}, integrated with "
                        f"the same sim_core.ensemble integrator as "
                        f"the ledger."})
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
                sun_p0, sun_v0 = _state_ssb(jpl, "Sun", actor.epoch_jd, ephemeris_fallbacks)
                for b in b_names:
                    pa, va = _state_ssb(jpl, b, actor.epoch_jd, ephemeris_fallbacks)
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
                        parent_p, parent_v = _state_ssb(jpl, str(rec["parent"]), actor.epoch_jd, ephemeris_fallbacks)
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
                from sim_core import orientation as _iau_orient

                name_to_idx = {nm.strip().lower(): i for i, nm in enumerate(b_names)}
                for body_key, pcfg in actor.primary_physics.items():
                    b_low = body_key.strip().lower()
                    if b_low not in name_to_idx:
                        raise ValueError(
                            f"nbody_group[{aid}] primary_physics references unknown body '{body_key}'"
                        )
                    b_i = name_to_idx[b_low]
                    j2_val = float(pcfg.get("j2", 0.0))
                    # J2 ICRF pole: use explicit pole/spin_axis if declared,
                    # else the body's IAU 2018 ICRF pole at epoch_jd when known
                    # (nbody_group integrates in ICRF equatorial coordinates,
                    # NOT ecliptic +Z).
                    pole_raw = pcfg.get("pole", pcfg.get("spin_axis"))
                    if pole_raw is not None:
                        pole_vec = tuple(float(v) for v in pole_raw)
                    elif j2_val != 0.0 and b_low.replace(" ", "_") in _iau_orient.IAU_ELEMENTS:
                        pole_vec = tuple(
                            float(v) for v in _iau_orient.pole_vector(body_key, float(actor.epoch_jd))
                        )
                    else:
                        pole_vec = (0.0, 0.0, 1.0)
                    physics_map[b_i] = PrimaryPhysics(
                        j2=j2_val,
                        radius=float(pcfg.get("radius_au", pcfg.get("radius", 0.0))),
                        pn1=bool(pcfg.get("pn1", False)),
                        pole=pole_vec,
                    )

            pos0_arr = np.stack(p0_list, axis=0)
            vel0_arr = np.stack(v0_list, axis=0)
            masses_arr = np.asarray(masses, dtype=np.float64)
            dt_grid = t_yr - t_yr[0]
            if actor.method in ("ias15", "dop853", "rebound", "rebound_ias15", "mercurius", "whfast"):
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
            nbody_init_states[aid] = (
                pos0_arr.copy(),
                vel0_arr.copy(),
                masses_arr.copy(),
                physics_map or None,
                str(actor.method),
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
            if "backend" in sim:
                summary[f"nbody_{aid}_backend"] = str(sim["backend"])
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
            nbody_jd_arr = (
                np.asarray(tc["jd"], dtype=np.float64)
                if "jd" in tc
                else (float(actor.epoch_jd) + (t_yr - t_yr[0]) * DAYS_PER_JULIAN_YR)
            )
            for idx, b_name in enumerate(b_names):
                _register_body_anchor(anchor_map, vel_map, b_name, scene_xyz[:, idx, :])
                phys_pos_map[b_name.lower()] = helio_au[:, idx, :]
                # N-body seeds are ICRF equatorial (state_ssb).
                phys_frame_map[b_name.lower()] = "equatorial"
                phys_vel_map[b_name.lower()] = helio_vel[:, idx, :]
                phys_mass_map[b_name.lower()] = float(masses_arr[idx])
                body_jd_map[b_name.lower()] = nbody_jd_arr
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

        elif actor.kind == "moon_systems_stack":
            from sim_core.moon_systems import (
                moon_swarm_tint, moon_system_positions)
            systems = [m.model_dump() for m in actor.systems]
            positions = moon_system_positions(
                systems, t_sec, float(spec.duration_sec), seed=int(actor.seed))
            total = 0
            for system in systems:
                name = str(system["name"])
                pos = positions[name]
                total += int(pos.shape[1])
                summary[f"{name.lower()}_moon_count"] = int(pos.shape[1])
                sub_id = f"{aid}-{name.lower()}"
                p_fname = f"particles_{sub_id}.npz"
                export_particles_npz(out_path / p_fname, pos)
                integrated_particle_swarms[sub_id] = {
                    "scene_pos": pos, "pos_dtype": "float32",
                    "path": out_path / p_fname,
                }
                actors_meta.append({
                    "id": sub_id, "kind": "particle_swarm",
                    "distribution": "moon_system",
                    "count": int(pos.shape[1]), "seed": int(actor.seed),
                    "particles_file": p_fname,
                    "point_radius": float(actor.point_radius),
                    "emission_strength": float(actor.emission_strength),
                    # Rig v7: swarm dots draw in the pale derived
                    # tint, never the planet fill; central_body lets
                    # the runner build/verify the textured hero.
                    "color_hex": moon_swarm_tint(
                        str(system.get("color_hex", "#FFD27D"))),
                    "system_color_hex": str(
                        system.get("color_hex", "#FFD27D")),
                    "central_body": {
                        "name": name,
                        "center": [float(c) for c in system["center"]],
                        "radius_units": float(system["radius_units"]),
                        "textured_hero": True,
                    },
                    "parent_body": name, "massive_bodies": [name],
                    "meteor_stream": None, "capture": None,
                    "tidal_disruption": None,
                })
                anchor_map[name.lower()] = np.tile(
                    np.asarray(system["center"], dtype=np.float64), (n_frames, 1))
            summary["moon_systems_total_count"] = int(total)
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
                        "parent_body": actor.parent_body,
                        "meteor_stream": actor.meteor_stream.model_dump()
                        if actor.meteor_stream else None,
                        "capture": actor.capture.model_dump()
                        if actor.capture else None,
                        "tidal_disruption":
                        actor.tidal_disruption.model_dump()
                        if actor.tidal_disruption else None,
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
                # Parent and secondary are always massive-body rows.
                # Declared massive_bodies may omit the donor parent
                # (TDE, three-body); indexing it must not StopIteration.
                req_bodies.append(actor.parent_body)
                if actor.secondary_body:
                    req_bodies.append(actor.secondary_body)
                if actor.tidal_disruption is not None:
                    req_bodies.append(actor.tidal_disruption.donor_body)
                    req_bodies.append(actor.tidal_disruption.bh_body)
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
                    mass_val = phys_mass_map.get(
                        b_low, mass_lookup.get(
                            b_low, 1.0 if b_low == "sun" else 1e-9))
                    if actor.tidal_disruption is not None:
                        td0 = actor.tidal_disruption
                        if b_low == td0.donor_body.strip().lower() \
                                and td0.donor_mass_msun is not None:
                            mass_val = float(td0.donor_mass_msun)
                        if b_low == td0.bh_body.strip().lower() \
                                and td0.bh_mass_msun is not None:
                            mass_val = float(td0.bh_mass_msun)
                    mass_m_list.append(float(mass_val))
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

                if actor.capture is not None:
                    # T6.5 capture ensemble: drawn particles are the
                    # seeded capture model itself, frozen at the
                    # declared capture sphere then hidden inside the
                    # shadow. Counters resample to film frames and
                    # conserve on every frame.
                    from sim_core.capture import simulate_capture_ensemble
                    cap = actor.capture
                    if cap.n is not None and int(cap.n) != cnt:
                        raise ValueError(
                            f"particle_swarm[{aid}] capture.n {cap.n} "
                            f"disagrees with count {cnt}")
                    parent_radius = None
                    for other in spec.actors:
                        for body in getattr(other, "bodies", []) or []:
                            if isinstance(body, dict) and str(
                                    body.get("name", "")).strip().lower() \
                                    == p_low and body.get("radius_units"):
                                parent_radius = float(body["radius_units"])
                    rs_units = (parent_radius / float(cap.capture_radius_rs)
                                if parent_radius else 1.0)
                    sim = simulate_capture_ensemble(
                        n=cnt,
                        seed=int(cap.seed if cap.seed is not None
                                 else actor.seed),
                        capture_radius_rs=float(cap.capture_radius_rs),
                        frames=int(cap.frames),
                        duration=float(cap.duration),
                        start_radius_rs=float(cap.start_radius_rs),
                        speed_min_c=float(cap.speed_min_c),
                        speed_max_c=float(cap.speed_max_c),
                        impact_param_max_rs=float(cap.impact_param_max_rs))
                    result = sim["capture"]
                    result.check_conservation()
                    if cap.expected_final:
                        want_s = cap.expected_final.get("swallowed_count")
                        want_v = cap.expected_final.get("survived_count")
                        if want_s is not None and int(want_s) != int(
                                result.swallowed_count[-1]):
                            raise ValueError(
                                "capture expected_final swallowed_count "
                                f"{want_s} disagrees with seeded model "
                                f"{int(result.swallowed_count[-1])}")
                        if want_v is not None and int(want_v) != int(
                                result.survived_count[-1]):
                            raise ValueError(
                                "capture expected_final survived_count "
                                f"{want_v} disagrees with seeded model "
                                f"{int(result.survived_count[-1])}")
                    frozen = _resample_frame_series(
                        result.frozen_pos, n_frames)
                    visible = _resample_frame_series(
                        result.visible, n_frames)
                    swallowed = _resample_frame_series(
                        result.swallowed_count, n_frames).astype(np.int64)
                    survived = _resample_frame_series(
                        result.survived_count, n_frames).astype(np.int64)
                    if not np.all(swallowed + survived == cnt):
                        raise ValueError(
                            "capture counters do not conserve (T6.5)")
                    parent_scene = anchor_map.get(
                        p_low, np.zeros((n_frames, 3), dtype=np.float64))
                    p_scene = (parent_scene[:, None, :]
                               + frozen * rs_units)
                    p_scene = np.where(
                        visible[:, :, None], p_scene,
                        parent_scene[:, None, :])
                    summary["swallowed_count"] = int(swallowed[-1])
                    summary["survived_count"] = int(survived[-1])
                    summary["capture_radius_rs"] = float(
                        cap.capture_radius_rs)
                    summary["pulsar_total"] = int(cnt)
                    summary["capture_seed"] = int(
                        cap.seed if cap.seed is not None else actor.seed)
                    summary["capture_period_source"] = cap.period_source
                    summary["capture_declaration"] = sim["sink"].declaration
                    npz_payload["swallowed_count"] = swallowed
                    npz_payload["survived_count"] = survived
                    # Sonification producer: per-pulsar radii,
                    # beta vectors, scene positions and seeded
                    # ATNF-range periods on the capture grid.
                    _pos_rs = np.asarray(sim["positions"], dtype=np.float64)
                    _vel_c = np.asarray(sim["velocities"], dtype=np.float64)
                    _rng = np.random.default_rng(
                        int(cap.seed if cap.seed is not None
                            else actor.seed) + 1)
                    npz_payload["sonification_pulsar_periods_s"] = np.exp(
                        _rng.uniform(np.log(0.00140), np.log(8.51),
                                     size=cnt))
                    npz_payload["sonification_pulsar_radii_rs"] = \
                        np.linalg.norm(_pos_rs, axis=2).astype(np.float32)
                    npz_payload["sonification_pulsar_beta"] = \
                        _vel_c.astype(np.float32)
                    npz_payload["sonification_pulsar_pos_scene"] = (
                        _pos_rs * rs_units).astype(np.float32)
                    npz_payload["sonification_t_sec"] = np.linspace(
                        0.0, float(spec.duration_sec),
                        _pos_rs.shape[0])
                    summary["sonification_pulsar_source"] = (
                        "capture ensemble radii/beta, seeded "
                        "log-uniform ATNF periods 1.40ms-8.51s")
                    npz_payload[f"{prefix}_visible"] = visible
                    # capture_frame indexes the capture model's own
                    # frame grid (cap.frames), while positions and
                    # counters above were resampled to n_frames.
                    # Rescale the indices onto the film grid (the
                    # -1 never-captured sentinel is preserved), or
                    # every capture time reads cap.frames/n_frames
                    # too early.
                    capture_frame = result.capture_frame.astype(np.int64)
                    if int(cap.frames) > 1 and n_frames > 1:
                        live = capture_frame >= 0
                        capture_frame = capture_frame.copy()
                        capture_frame[live] = np.rint(
                            capture_frame[live]
                            * (n_frames - 1) / (int(cap.frames) - 1)
                        ).astype(np.int64)
                    npz_payload[f"{prefix}_capture_frame"] = capture_frame
                    p_fname = f"particles_{aid}.npz"
                    export_particles_npz(
                        out_path / p_fname, p_scene,
                        pos_dtype=actor.pos_dtype)
                    with np.load(out_path / p_fname) as saved:
                        payload = {k: saved[k] for k in saved.files}
                    payload["visible"] = visible
                    payload["capture_frame"] = capture_frame
                    payload["swallowed_count"] = swallowed
                    payload["survived_count"] = survived
                    np.savez_compressed(out_path / p_fname, **payload)
                    integrated_particle_swarms[aid] = {
                        "scene_pos": p_scene,
                        "pos_dtype": actor.pos_dtype,
                        "path": out_path / p_fname,
                    }
                    actors_meta.append({
                        "id": aid, "kind": "particle_swarm",
                        "distribution": actor.distribution,
                        "count": cnt, "seed": int(actor.seed),
                        "particles_file": p_fname,
                        "point_radius": float(actor.point_radius),
                        "emission_strength": float(actor.emission_strength),
                        "color_hex": actor.color_hex,
                        "parent_body": actor.parent_body,
                        "massive_bodies": m_names,
                        "capture": cap.model_dump(),
                        "counter_keys": list(cap.counter_keys),
                        "visible_key": f"{prefix}_visible",
                        "capture_frame_key": f"{prefix}_capture_frame",
                        "rs_units": float(rs_units),
                    })
                    summary.setdefault("disclosures", []).append({
                        "actor": aid, "structure": "capture",
                        "text": sim["sink"].declaration + "; seeded "
                                "Newtonian test-particle model, counters "
                                "conserve on every frame."})
                    continue

                if actor.tidal_disruption is not None:
                    # Roche breach ballistic stream: spawn states come from
                    # the frozen-in specific-energy model at t_breach, and
                    # every particle is ballistically propagated on its exact
                    # two-body conic orbit about the black hole (bound
                    # fallback ellipses + unbound hyperbolic spray), conserving
                    # specific orbital energy to < 1e-11 (<< 1e-4 gate).
                    from sim_core.constants import AU_TO_KM
                    from sim_core.tidal_disruption import (
                        FALLBACK_EXPONENT, ballistic_kepler_step,
                        energy_spread, fallback_rate,
                        find_breach, jet_power, most_bound_return_time,
                        parabolic_donor_velocity, spawn_tidal_stream,
                        tidal_radius)
                    td = actor.tidal_disruption
                    donor_low = td.donor_body.strip().lower()
                    bh_low = td.bh_body.strip().lower()
                    if donor_low not in phys_pos_map or \
                            bh_low not in phys_pos_map:
                        raise ValueError(
                            f"particle_swarm[{aid}] tidal donor/BH "
                            "positions are not baked")
                    donor_pos = phys_pos_map[donor_low]
                    bh_pos = phys_pos_map[bh_low]
                    donor_vel = phys_vel_map.get(
                        donor_low, np.zeros_like(donor_pos))
                    bh_vel = phys_vel_map.get(
                        bh_low, np.zeros_like(bh_pos))
                    donor_radius_km = float(
                        td.donor_radius_km or 695700.0)
                    donor_mass = float(td.donor_mass_msun or 1.0)
                    bh_mass = float(td.bh_mass_msun or 1.0)
                    r_t_km = float(td.tidal_radius_km or tidal_radius(
                        donor_radius_km, bh_mass, donor_mass,
                        eta=float(td.roche_eta)))
                    sep_km = np.linalg.norm(
                        donor_pos - bh_pos, axis=1) * AU_TO_KM
                    breach = find_breach(t_sec, sep_km, r_t_km)
                    spawn_state = None
                    if breach is None:
                        hint = tidal_breach_hints.get(
                            (donor_low, bh_low))
                        if hint is not None:
                            from types import SimpleNamespace

                            breach = SimpleNamespace(
                                index=int(hint["frame"]),
                                t_breach=float(hint["t_sec"]))
                            spawn_state = (
                                hint["donor_pos_au"],
                                hint["donor_vel_au_yr"],
                                hint["bh_pos_au"],
                                hint["bh_vel_au_yr"])
                    if breach is None:
                        raise ValueError(
                            f"particle_swarm[{aid}] donor never crosses "
                            f"tidal radius {r_t_km:g} km; no stream spawns")
                    b_idx = int(breach.index)
                    if spawn_state is None:
                        spawn_state = (
                            donor_pos[b_idx], donor_vel[b_idx],
                            bh_pos[b_idx], bh_vel[b_idx])
                    if td.donor_orbit == "near_parabolic":
                        spawn_state = (
                            spawn_state[0],
                            parabolic_donor_velocity(
                                spawn_state[0], spawn_state[1],
                                spawn_state[2], spawn_state[3],
                                G_AU_YR_MSUN, bh_mass),
                            spawn_state[2], spawn_state[3])
                    _rel_pos = np.asarray(
                        spawn_state[0], dtype=np.float64) - np.asarray(
                        spawn_state[2], dtype=np.float64)
                    _rel_vel = np.asarray(
                        spawn_state[1], dtype=np.float64) - np.asarray(
                        spawn_state[3], dtype=np.float64)
                    donor_specific_energy = float(
                        0.5 * float(_rel_vel @ _rel_vel)
                        - G_AU_YR_MSUN * bh_mass
                        / float(np.linalg.norm(_rel_pos)))
                    delta_eps_au = energy_spread(
                        G_AU_YR_MSUN, bh_mass,
                        donor_radius_km / AU_TO_KM, r_t_km / AU_TO_KM)
                    stream = spawn_tidal_stream(
                        rng, cnt,
                        spawn_state[0], spawn_state[1],
                        spawn_state[2], spawn_state[3],
                        G_AU_YR_MSUN, bh_mass,
                        donor_radius_km / AU_TO_KM, r_t_km / AU_TO_KM)
                    bound = np.asarray(stream.bound, dtype=bool)
                    bound_fraction = float(stream.bound_fraction)
                    # Fallback time in SI from the same frozen-in spread.
                    g_si = 6.67430e-11
                    msun_kg = 1.98847e30
                    delta_eps = energy_spread(
                        g_si, bh_mass * msun_kg,
                        donor_radius_km * 1000.0, r_t_km * 1000.0)
                    fallback_days = most_bound_return_time(
                        g_si, bh_mass * msun_kg, delta_eps) / 86400.0
                    age_days = (t_yr - t_yr[b_idx]) * 365.25
                    fb_rate = fallback_rate(age_days, fallback_days)
                    jet = jet_power(age_days, fallback_days)
                    donor_scene = anchor_map.get(
                        donor_low, np.zeros((n_frames, 3)))
                    # Ballistic two-body Kepler propagation in AU / yr about
                    # the black hole (streaming per frame to keep RAM low even
                    # for 40,000+ particles).
                    mu_bh = float(G_AU_YR_MSUN) * bh_mass
                    sqrt_mu_bh = math.sqrt(mu_bh)
                    r0_rel = (np.asarray(stream.pos, dtype=np.float64)
                              - np.asarray(spawn_state[2], dtype=np.float64)[None, :])
                    v0_rel = (np.asarray(stream.vel, dtype=np.float64)
                              - np.asarray(spawn_state[3], dtype=np.float64)[None, :])
                    r0n = np.linalg.norm(r0_rel, axis=1)
                    eps0 = 0.5 * np.sum(v0_rel * v0_rel, axis=1) - mu_bh / r0n
                    eps_denom = np.maximum(np.abs(eps0), 1e-6 * float(delta_eps_au))
                    t_breach_yr = float(np.interp(float(breach.t_breach), t_sec, t_yr))
                    ens_map_info = ensemble_unit_au_map.get(bh_low)

                    _pos_dtype = (np.float16
                                  if actor.pos_dtype == "float16"
                                  else np.float32)
                    p_scene = np.empty(
                        (n_frames, cnt, 3), dtype=_pos_dtype)
                    tde_drift_per_frame = np.zeros(n_frames, dtype=np.float64)
                    eps_final = eps0.copy()
                    chi_prev: np.ndarray | None = None
                    dt_prev = 0.0
                    r_prev = r0n.copy()

                    for f_idx in range(n_frames):
                        dt_yr_f = float(t_yr[f_idx] - t_breach_yr)
                        if dt_yr_f < 0.0:
                            p_scene[f_idx] = donor_scene[f_idx][None, :].astype(_pos_dtype)
                            continue
                        chi_guess = None
                        if chi_prev is not None and dt_yr_f > dt_prev:
                            chi_guess = chi_prev + sqrt_mu_bh * (dt_yr_f - dt_prev) / np.maximum(r_prev, 1e-12)
                        p_rel, v_rel, chi_sol = ballistic_kepler_step(
                            r0_rel, v0_rel, dt_yr_f, mu_bh, chi_guess=chi_guess
                        )
                        chi_prev = chi_sol
                        dt_prev = dt_yr_f
                        r_prev = np.linalg.norm(p_rel, axis=1)
                        eps_f = 0.5 * np.sum(v_rel * v_rel, axis=1) - mu_bh / r_prev
                        eps_final = eps_f
                        tde_drift_per_frame[f_idx] = float(
                            np.max(np.abs(eps_f - eps0) / eps_denom)
                        )
                        if ens_map_info is not None:
                            ens_unit_au, ens_bh_units = ens_map_info
                            phys_for_map = ens_bh_units[f_idx][None, :] + p_rel / ens_unit_au
                        else:
                            phys_for_map = bh_pos[f_idx][None, :] + p_rel
                        p_scene[f_idx] = _map_positions(
                            scheme, phys_for_map, scale_params
                        ).astype(_pos_dtype)

                    tde_energy_drift_max = float(np.max(tde_drift_per_frame))
                    visible_count = np.where(
                        np.arange(n_frames) >= b_idx, cnt, 0).astype(
                            np.int64)
                    summary["tidal_stream_count"] = int(cnt)
                    summary["tidal_radius_km"] = float(r_t_km)
                    summary["tidal_radius_solar_radii"] = float(
                        r_t_km / 695700.0)
                    summary["tidal_breach_frame"] = int(b_idx)
                    summary["tidal_breach_time_sec"] = float(
                        breach.t_breach)
                    summary["tidal_bound_fraction"] = bound_fraction
                    summary["tidal_bound_count"] = int(np.sum(bound))
                    summary["tidal_donor_orbit"] = (
                        td.donor_orbit or "integrated")
                    summary["tidal_donor_energy_over_delta_eps"] = float(
                        donor_specific_energy / delta_eps_au)
                    summary["tidal_energy_drift_max"] = tde_energy_drift_max
                    summary["fallback_time_days"] = float(fallback_days)
                    summary["fallback_exponent"] = float(FALLBACK_EXPONENT)
                    npz_payload["fallback_rate"] = fb_rate
                    npz_payload["jet_power"] = jet
                    npz_payload[f"{prefix}_visible_count"] = visible_count
                    npz_payload[f"{prefix}_bound"] = bound
                    npz_payload[f"{prefix}_energy_drift_per_frame"] = tde_drift_per_frame
                    npz_payload["tidal_energy_drift_max"] = np.asarray(
                        tde_energy_drift_max, dtype=np.float64)
                    truth_events.append({
                        "kind": "tidal_breach", "body": td.donor_body,
                        "t_sec": float(breach.t_breach)})
                    p_fname = f"particles_{aid}.npz"
                    export_particles_npz(
                        out_path / p_fname, p_scene,
                        pos_dtype=actor.pos_dtype)
                    with np.load(out_path / p_fname) as saved:
                        payload = {k: saved[k] for k in saved.files}
                    payload["bound"] = bound
                    payload["visible_from_frame"] = np.asarray([b_idx])
                    payload["visible_count"] = visible_count
                    payload["fallback_rate"] = fb_rate
                    payload["jet_power"] = jet
                    payload["initial_specific_energy"] = eps0
                    payload["final_specific_energy"] = eps_final
                    payload["energy_drift_per_frame"] = tde_drift_per_frame
                    payload["max_energy_drift"] = np.asarray(
                        tde_energy_drift_max, dtype=np.float64)
                    np.savez_compressed(out_path / p_fname, **payload)
                    integrated_particle_swarms[aid] = {
                        "scene_pos": p_scene,
                        "pos_dtype": actor.pos_dtype,
                        "path": out_path / p_fname,
                    }
                    actors_meta.append({
                        "id": aid, "kind": "particle_swarm",
                        "distribution": actor.distribution,
                        "count": cnt, "seed": int(actor.seed),
                        "particles_file": p_fname,
                        "point_radius": float(actor.point_radius),
                        "emission_strength": float(actor.emission_strength),
                        "color_hex": actor.color_hex,
                        "parent_body": actor.parent_body,
                        "massive_bodies": m_names,
                        "tidal_disruption": td.model_dump(),
                        "breach_frame": int(b_idx),
                        "breach_time_sec": float(breach.t_breach),
                        "visible_from_frame": int(b_idx),
                        "visible_count_key": f"{prefix}_visible_count",
                        "bound_key": f"{prefix}_bound",
                        "bound_fraction": bound_fraction,
                        "tidal_energy_drift_max": tde_energy_drift_max,
                        "fallback_time_days": float(fallback_days),
                        "fallback_exponent": float(FALLBACK_EXPONENT),
                        "display_model": (
                            "ballistic_kepler_tde_v1: particles propagate on "
                            "exact ballistic two-body conic orbits about the "
                            "black hole from frozen-in spawn_tidal_stream "
                            "states at breach, mapped through the declared "
                            "scene scale map"),
                    })
                    summary.setdefault("disclosures", []).append({
                        "actor": aid, "structure": "tidal_disruption",
                        "text": "Stream spawns at tidal-radius breach "
                                "and is hidden before it. Debris follows "
                                "ballistic two-body Kepler orbits about the "
                                "black hole from frozen-in breach states "
                                f"(max orbital energy drift "
                                f"{tde_energy_drift_max:.2e}). "
                                f"Donor orbit at spawn: "
                                f"{td.donor_orbit or 'integrated'}; "
                                f"bound fraction {bound_fraction:.3f}."})
                    continue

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
                elif actor.distribution == "meteor_stream":
                    orientation = None
                    parent_cfg = None
                    decl_parent = ""
                    if actor.meteor_stream is not None:
                        decl_parent = actor.meteor_stream.parent_body.lower()
                    for other in spec.actors:
                        for body in getattr(other, "bodies", []) or []:
                            if not isinstance(body, dict):
                                continue
                            name = str(body.get("name", "")).lower()
                            if name and (name in decl_parent
                                         or decl_parent in name):
                                parent_cfg = body
                                orientation = (
                                    float(body.get("inclination_deg", 0.0)),
                                    float(body.get("node_deg", 0.0)),
                                    float(body.get("arg_peri_deg", 0.0)))
                    ppos0, pvel0 = _meteor_stream_sample(
                        rng, cnt, actor, mu_p,
                        pos_m0[p_idx], vel_m0[p_idx],
                        orientation=orientation)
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
                swarm_meta: dict[str, Any] = {
                    "id": aid,
                    "kind": "particle_swarm",
                    "distribution": actor.distribution,
                    "count": cnt,
                    "seed": int(actor.seed),
                    "particles_file": p_fname,
                    "point_radius": float(actor.point_radius),
                    "emission_strength": float(actor.emission_strength),
                    "color_hex": actor.color_hex,
                    "parent_body": actor.parent_body,
                    "massive_bodies": m_names,
                    "meteor_stream": actor.meteor_stream.model_dump()
                    if actor.meteor_stream else None,
                    "capture": actor.capture.model_dump()
                    if actor.capture else None,
                    "tidal_disruption": actor.tidal_disruption.model_dump()
                    if actor.tidal_disruption else None,
                }
                if actor.distribution == "meteor_stream" \
                        and actor.meteor_stream is not None:
                    ms = actor.meteor_stream
                    jd_arr = tc.get("jd")
                    if jd_arr is None:
                        jd_arr = 2461378.5 + (t_yr - t_yr[0]) \
                            * DAYS_PER_JULIAN_YR
                    jd_arr = np.asarray(jd_arr, dtype=np.float64)
                    npz_payload["meteor_stream_date_jd"] = jd_arr
                    npz_payload[f"{prefix}_date_jd"] = jd_arr
                    summary["meteor_stream_zhr"] = float(ms.zhr)
                    summary["meteor_stream_entry_speed_km_s"] = float(
                        ms.entry_speed_km_s)
                    summary["meteor_stream_solar_longitude_deg"] = float(
                        ms.solar_longitude_deg or 0.0)
                    summary["meteor_stream_radiant_ra_deg"] = float(
                        ms.radiant_ra_deg)
                    summary["meteor_stream_radiant_dec_deg"] = float(
                        ms.radiant_dec_deg)
                    summary["meteor_stream_peak_month_day"] = (
                        ms.peak_month_day)
                    summary["meteor_stream_active_start_month_day"] = (
                        ms.active_start_month_day)
                    summary["meteor_stream_active_end_month_day"] = (
                        ms.active_end_month_day)
                    summary["meteor_stream_shower_name"] = ms.shower_name
                    summary["meteor_stream_parent_body"] = ms.parent_body
                    summary["meteor_stream_citation"] = ms.citation
                    summary["meteor_stream_date_jd_start"] = float(jd_arr[0])
                    summary["meteor_stream_date_jd_end"] = float(jd_arr[-1])
                    # Parent perihelion from the declared parent orbit
                    # when the film carries it; otherwise from the
                    # stream centre elements.
                    peri = None
                    for other in spec.actors:
                        for body in getattr(other, "bodies", []) or []:
                            if not isinstance(body, dict):
                                continue
                            name = str(body.get("name", "")).lower()
                            if name and name in ms.parent_body.lower():
                                peri = float(body["semi_major_au"]) * (
                                    1.0 - float(body["eccentricity"]))
                    if peri is None:
                        e_mid = 0.5 * (float(actor.e_min or 0.0)
                                       + float(actor.e_max or 0.0))
                        peri = float(actor.a_center_au or 1.0) * (1.0 - e_mid)
                    summary["phaethon_perihelion_au"] = float(peri)
                    swarm_meta["date_key"] = "meteor_stream_date_jd"
                    swarm_meta["counter_keys"] = ["meteor_stream_date_jd"]
                    summary.setdefault("disclosures", []).append({
                        "actor": aid, "structure": "meteor_stream",
                        "text": f"{ms.shower_name} stream from "
                                f"{ms.parent_body}; ZHR {ms.zhr:g}, "
                                f"entry speed {ms.entry_speed_km_s:g} "
                                f"km/s. {ms.citation}"})
                actors_meta.append(swarm_meta)

        elif actor.kind == "star_field_6d":
            hyg = HYGCatalogue(resolved_data / "hyg_v44.csv.gz")
            r0_kpc = float(actor.r0_kpc)
            spacecraft_meta: list[dict[str, Any]] = []
            if getattr(actor, "spacecraft", None):
                # Rig v7 Phase 3: pinned escape-state probes
                # integrated with the tracked stars in the Galactic
                # potential, adaptive substepping so early flybys
                # resolve and the billion-year shear stays cheap.
                from sim_core.galactic_probes import (
                    encounter_minimum, galactocentric_state,
                    load_escape_record, record_summary)
                from sim_core.scale_maps import AU_PER_KPC

                sun_p0, sun_v0, _ = sun_galactocentric_state(r0_kpc=r0_kpc)
                recs = [hyg.get_star(name, r0_kpc=r0_kpc, source=actor.source)
                        for name in actor.tracked_stars]
                probe_recs = []
                probe_states = []
                for craft in actor.spacecraft:
                    pinned = Path(craft.pinned_path)
                    if not pinned.is_absolute():
                        pinned = resolved_data / pinned
                    record = load_escape_record(pinned)
                    if record.name.strip().lower() != craft.name.strip().lower():
                        raise ValueError(
                            f"spacecraft {craft.name!r} pinned record "
                            f"names {record.name!r}")
                    probe_recs.append(record)
                    probe_states.append(
                        galactocentric_state(record, r0_kpc=r0_kpc))
                    spacecraft_meta.append(record_summary(record))
                probe_names = [c.name for c in actor.spacecraft]
                body_names = (["Sun"] + list(actor.tracked_stars)
                              + probe_names + ["Galactic Centre"])
                pos0 = np.stack(
                    [sun_p0] + [r.gc_pos_kpc for r in recs]
                    + [st[0] for st in probe_states], axis=0)
                vel0 = np.stack(
                    [sun_v0] + [r.gc_vel_kpc_myr for r in recs]
                    + [st[1] for st in probe_states], axis=0)
                pot = MilkyWayPotential()
                gal_sim = integrate_galactic_orbits(
                    pos0, vel0, (t_yr - t_yr[0]) / 1e6, potential=pot,
                    max_dt_myr=0.02, method="verlet", adaptive=True)
                u_frames = (t_sec / float(spec.duration_sec)
                            if float(spec.duration_sec) > 0
                            else np.linspace(0.0, 1.0, n_frames))
                mapped = apply_scale_map(
                    scheme, sun_gc_kpc=gal_sim["pos_kpc"][:, 0, :],
                    bodies_gc_kpc=gal_sim["pos_kpc"], u=u_frames,
                    **scale_params)
                bodies_scene = np.asarray(mapped["bodies_scene_xyz"],
                                          dtype=np.float64)
                gc_scene = np.asarray(
                    mapped.get("gc_scene_xyz",
                               np.zeros((n_frames, 3))), dtype=np.float64)
                scene_all = np.concatenate(
                    [bodies_scene, gc_scene[:, None, :]], axis=1)
                npz_payload[f"{prefix}_names"] = np.asarray(body_names)
                npz_payload[f"{prefix}_scene_xyz"] = scene_all
                npz_payload[f"{prefix}_sun_scene_xyz"] = mapped["sun_scene_xyz"]
                npz_payload[f"{prefix}_gc_scene_xyz"] = gc_scene
                npz_payload[f"{prefix}_pos_kpc"] = gal_sim["pos_kpc"]
                tracked_idx = list(range(1, 1 + len(actor.tracked_stars)
                                         + len(probe_names)))
                npz_payload["tracked_names"] = np.asarray(
                    list(actor.tracked_stars) + probe_names)
                npz_payload["tracked_scene_xyz"] = scene_all[:, tracked_idx, :]
                npz_payload["energy_drift_max"] = np.asarray(
                    gal_sim["max_energy_drift"], dtype=np.float64)
                npz_payload["angmom_drift_max"] = np.asarray(
                    gal_sim["max_lz_drift"], dtype=np.float64)
                sun_scene_xyz = mapped["sun_scene_xyz"]
                for idx, bname in enumerate(body_names):
                    _register_body_anchor(
                        anchor_map, vel_map, bname, scene_all[:, idx, :])
                anchor_map["galactic center"] = gc_scene
                tracked_stars_all.extend(actor.tracked_stars)
                local_frame = LocalGalacticFrame(r0_pc=r0_kpc * 1000.0)
                omega_gal = local_frame.angular_rate_rad_per_myr()

                pos_kpc = np.asarray(gal_sim["pos_kpc"], dtype=np.float64)
                probe0 = 1 + len(actor.tracked_stars)
                summary["spacecraft"] = spacecraft_meta
                summary["galactic_integration"] = {
                    "potential": "MilkyWayPotential (bulge+disk+halo)",
                    "method": "verlet",
                    "adaptive": True,
                    "substeps": int(gal_sim["substeps"]),
                    "min_step_myr": float(gal_sim["min_step_myr"]),
                    "max_step_myr": float(gal_sim["max_step_myr"]),
                    "max_energy_drift": float(gal_sim["max_energy_drift"]),
                    "max_lz_drift": float(gal_sim["max_lz_drift"]),
                    "r0_kpc": r0_kpc,
                }
                summary["scale_map_metadata"] = mapped.get("metadata", {})
                if len(probe_names) >= 2:
                    sep_kpc = np.linalg.norm(
                        pos_kpc[:, probe0, :] - pos_kpc[:, probe0 + 1, :],
                        axis=-1)
                    sep_ly = sep_kpc * 1000.0 * PC_TO_LY
                    sep_au = sep_kpc * AU_PER_KPC
                    npz_payload["probe_separation_ly_frame"] = sep_ly
                    npz_payload["probe_separation_au_frame"] = sep_au
                    npz_payload[f"{prefix}_probe_separation_ly"] = sep_ly
                    summary["probe_separation_ly_start"] = float(sep_ly[0])
                    summary["probe_separation_ly_end"] = float(sep_ly[-1])
                    summary["probe_separation_au_start"] = float(sep_au[0])
                    summary["probe_separation_au_end"] = float(sep_au[-1])
                    if {n.strip().lower() for n in probe_names[:2]} == {
                            "voyager 1", "voyager 2"}:
                        summary["voyager_pair_end_separation_ly"] = float(
                            sep_ly[-1])
                for pi, pname in enumerate(probe_names):
                    dist_sun_ly = (np.linalg.norm(
                        pos_kpc[:, probe0 + pi, :] - pos_kpc[:, 0, :],
                        axis=-1) * 1000.0 * PC_TO_LY)
                    pkey = _slug_key(pname)
                    npz_payload[f"{pkey}_dist_sun_ly_frame"] = dist_sun_ly
                    summary[f"{pkey}_dist_sun_ly_start"] = float(dist_sun_ly[0])
                    summary[f"{pkey}_dist_sun_ly_end"] = float(dist_sun_ly[-1])
                # Dense early integration for encounter truth: film
                # frames near 40 kyr are years apart on a log clock,
                # but the minimum year must refine to under 5 years,
                # so encounters resolve on their own 50-year grid
                # with adaptive substeps and parabolic refinement.
                span_yr = float(actor.encounter_span_yr)
                dense_t_yr = np.arange(0.0, span_yr + 1.0, 50.0)
                dense = integrate_galactic_orbits(
                    pos0, vel0, dense_t_yr / 1e6, potential=pot,
                    max_dt_myr=0.02, method="verlet", adaptive=True)
                dense_pos = np.asarray(dense["pos_kpc"], dtype=np.float64)
                encounters: list[dict[str, Any]] = []
                for pi, pname in enumerate(probe_names):
                    for si, sname in enumerate(actor.tracked_stars):
                        enc = encounter_minimum(
                            dense_t_yr, dense_pos[:, probe0 + pi, :],
                            dense_pos[:, 1 + si, :])
                        ekey = f"{_slug_key(pname)}_{_slug_key(sname)}"
                        summary[f"{ekey}_min_ly"] = float(enc["min_ly"])
                        summary[f"{ekey}_min_year"] = float(enc["year"])
                        encounters.append({
                            "probe": pname, "star": sname,
                            "min_ly": float(enc["min_ly"]),
                            "year": float(enc["year"])})
                summary["probe_encounters"] = encounters
                summary["encounter_integration"] = {
                    "span_yr": span_yr, "output_step_yr": 50.0,
                    "substeps": int(dense["substeps"]),
                    "max_energy_drift": float(dense["max_energy_drift"]),
                }
                summary.setdefault("disclosures", []).append({
                    "actor": aid, "structure": "galactic_probes",
                    "text": (
                        "Spacecraft start from pinned NASA JPL Horizons "
                        "escape states and integrate with the tracked "
                        "stars in a three-component Milky Way potential. "
                        "Display positions use log-asinh compression "
                        "with a Sun-to-Galactic-centre origin handoff; "
                        "readouts show true physical values.")})
                if "Spacecraft states: NASA JPL Horizons." not in summary["credits"]:
                    summary["credits"].append(
                        "Spacecraft states: NASA JPL Horizons.")
                if actor.source == "gaia_dr3" and (
                        "Star data: ESA Gaia DR3." not in summary["credits"]):
                    summary["credits"].append("Star data: ESA Gaia DR3.")
                radii = {"Sun": 0.55, "Galactic Centre": 0.35}
                colors = {"Sun": "#FFD27D", "Galactic Centre": "#FFF6E5"}
                for sname in actor.tracked_stars:
                    radii[sname] = 0.22
                    colors[sname] = "#F4F7FA"
                for craft in actor.spacecraft:
                    radii[craft.name] = float(craft.radius_units)
                    colors[craft.name] = str(craft.color_hex)
                for bname, radius in (actor.radii_units or {}).items():
                    radii[bname] = float(radius)
                for bname, color in (actor.colors or {}).items():
                    colors[bname] = str(color)
                actors_meta.append({
                    "id": aid,
                    "kind": "star_field_6d",
                    "tracked_stars": list(actor.tracked_stars),
                    "names": body_names,
                    "names_key": f"{prefix}_names",
                    "pos_key": f"{prefix}_scene_xyz",
                    "radii_units": radii,
                    "colors": colors,
                    "trails": bool(actor.trails),
                    "trail_px": float(actor.trail_px),
                    "source": actor.source,
                    "spacecraft": [c.model_dump()
                                   for c in actor.spacecraft],
                })
            elif actor.tracked_stars:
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
                import astropy.units as _apu

                hyg_slice = load_hyg_slice(hyg, max_dist_ly=2000.0, max_absmag=1.5, max_stars=int(actor.max_bg_stars))
                bg_pos = hyg_slice["pos_pc"]
                if len(bg_pos) > 0:
                    sun_bg_p0, _, _ = sun_galactocentric_state(r0_kpc=r0_kpc)
                    bg_icrs = SkyCoord(x=bg_pos[:, 0] * _apu.pc, y=bg_pos[:, 1] * _apu.pc, z=bg_pos[:, 2] * _apu.pc, representation_type="cartesian", frame="icrs")
                    bg_gc = bg_icrs.transform_to(Galactocentric(galcen_distance=r0_kpc * _apu.kpc)).cartesian.xyz.to(_apu.kpc).value.T
                    bg_scene = apply_scale_map(
                        scheme,
                        sun_gc_kpc=sun_bg_p0[None, :],
                        bodies_gc_kpc=bg_gc[None, :, :],
                        **scale_params,
                    )["bodies_scene_xyz"][0]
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
            if not getattr(actor, "spacecraft", None):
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

        elif actor.kind == "reference_geometry" and actor.geom_type == "synodic_chord_web":
            # Rig v7 Phase 3: accumulating Earth-to-Venus chords.
            # Conjunctions resolve on a daily ephemeris scan when
            # kernel/epoch are declared, else on the frame grid.
            from sim_core.synodic_chords import (
                PERIOD_CITATION, find_conjunctions, resonance_truth,
                stamp_chords)

            center_name = str(actor.center_body or "")
            target_name = str(actor.target_body or "")
            for role, bname in (("center_body", center_name),
                                ("target_body", target_name)):
                if bname.lower() not in anchor_map:
                    raise ValueError(
                        f"synodic_chord_web {role} {bname!r} has no "
                        "baked anchor; order the bodies actor first")
                if bname.lower() not in phys_pos_map:
                    raise ValueError(
                        f"synodic_chord_web {role} {bname!r} has no "
                        "physical AU positions")
            c_scene = anchor_map[center_name.lower()]
            t_scene = anchor_map[target_name.lower()]
            c_au = phys_pos_map[center_name.lower()]
            t_au = phys_pos_map[target_name.lower()]
            t_days = (t_yr - t_yr[0]) * DAYS_PER_JULIAN_YR
            span_days = float(t_days[-1] - t_days[0])
            if actor.kernel and actor.epoch_jd is not None:
                jpl = _open_ephemeris(resolved_data, actor.kernel)
                try:
                    jd_daily = np.arange(
                        float(actor.epoch_jd),
                        float(actor.epoch_jd) + span_days + 1.0, 1.0)
                    c_daily = np.array([
                        jpl.state_heliocentric(center_name, float(jd))[0]
                        for jd in jd_daily])
                    t_daily = np.array([
                        jpl.state_heliocentric(target_name, float(jd))[0]
                        for jd in jd_daily])
                finally:
                    jpl.close()
                conjunctions = find_conjunctions(
                    jd_daily - jd_daily[0], c_daily, t_daily)
                conj_source = f"daily {actor.kernel} scan, parabolic refine"
            else:
                conjunctions = find_conjunctions(t_days, c_au, t_au)
                conj_source = "frame grid, parabolic refine"
            conj_days = np.array([c["day"] for c in conjunctions],
                                 dtype=np.float64)
            chords = stamp_chords(
                t_days, c_scene, t_scene, c_au, t_au,
                interval_days=float(actor.chord_interval_days),
                conjunction_days=conj_days)
            npz_payload[f"{prefix}_chord_start_xyz"] = chords["start_scene_xyz"]
            npz_payload[f"{prefix}_chord_end_xyz"] = chords["end_scene_xyz"]
            npz_payload[f"{prefix}_chord_birth_frame"] = chords["birth_frame"]
            npz_payload[f"{prefix}_chord_weight"] = chords["weight"]
            npz_payload[f"{prefix}_chord_stamp_days"] = chords["stamp_days"]
            npz_payload[f"{prefix}_chord_length_au"] = chords["length_au"]
            npz_payload["chord_count_frame"] = np.searchsorted(
                chords["birth_frame"], np.arange(n_frames), side="right")
            truth = resonance_truth(span_days)
            summary.update({
                "earth_orbits_completed": float(truth["earth_orbits_completed"]),
                "venus_orbits_completed": float(truth["venus_orbits_completed"]),
                "synodic_period_days": float(truth["synodic_period_days"]),
                "resonance_drift_days": float(truth["resonance_drift_days"]),
                "inferior_conjunction_count": int(len(conjunctions)),
                "chord_count": int(len(chords["stamp_days"])),
                "chord_interval_days": float(actor.chord_interval_days),
                "span_days": span_days,
                "period_citation": PERIOD_CITATION,
                "conjunction_source": conj_source,
            })
            conj_meta = []
            for conj in conjunctions:
                day = float(conj["day"])
                frame = int(np.clip(np.searchsorted(t_days, day),
                                    0, n_frames - 1))
                def _at(arr: np.ndarray, _day: float = day) -> np.ndarray:
                    return np.array([
                        np.interp(_day, t_days, arr[:, axis])
                        for axis in range(3)])
                cusp = 0.5 * (_at(c_scene) + _at(t_scene))
                conj_meta.append({
                    "day": day,
                    "frame": frame,
                    "u": float(day / span_days) if span_days else 0.0,
                    "min_dist_au": float(conj["min_dist_au"]),
                    "cusp_xyz": [float(v) for v in cusp],
                })
            summary["inferior_conjunctions"] = conj_meta
            if len(conj_days) >= 2:
                summary["conjunction_interval_days_mean"] = float(
                    np.mean(np.diff(conj_days)))
            summary.setdefault("disclosures", []).append({
                "actor": aid, "structure": "synodic_chord_web",
                "text": (
                    f"Chords stamp every "
                    f"{float(actor.chord_interval_days):g} simulated "
                    "days between the ephemeris positions and persist; "
                    "brightness grades by chord age and conjunction "
                    "proximity. Readouts show true values.")})
            actors_meta.append({
                "id": aid,
                "kind": "reference_geometry",
                "geom_type": actor.geom_type,
                "center_body": center_name,
                "target_body": target_name,
                "center_key": f"{prefix}_chord_start_xyz",
                "target_key": f"{prefix}_chord_end_xyz",
                "chord_start_key": f"{prefix}_chord_start_xyz",
                "chord_end_key": f"{prefix}_chord_end_xyz",
                "chord_birth_key": f"{prefix}_chord_birth_frame",
                "chord_weight_key": f"{prefix}_chord_weight",
                "chord_interval_days": float(actor.chord_interval_days),
                "chord_count": int(len(chords["stamp_days"])),
                "conjunctions": conj_meta,
                "radius_units": float(actor.radius_units),
                "color_hex": actor.color_hex,
                "alpha": float(actor.alpha),
                "label": actor.label,
            })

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

        elif actor.kind == "electron_orbital":
            from sim_core.orbitals import orbital_schedule, shown_radius

            if spec.look.render_engine != "cycles_metal":
                raise ValueError(
                    f"electron_orbital {aid} is a volume; set "
                    "look.render_engine: cycles_metal")
            o_index, o_mix = orbital_schedule(
                actor.states, n_frames, float(actor.morph_frac))
            npz_payload[f"{prefix}_state_index"] = o_index
            npz_payload[f"{prefix}_state_mix"] = o_mix
            npz_payload[f"{prefix}_shown_bohr_radii"] = np.array([
                shown_radius(actor.states, int(i), float(m))
                for i, m in zip(o_index, o_mix)])
            summary.setdefault("disclosures", []).append({
                "actor": aid, "structure": "electron_orbital",
                "text": "Cloud brightness follows the exact hydrogen "
                        "probability density. Zoom changes between states "
                        "and colours mark the wavefunction sign."})
            actors_meta.append({**actor.model_dump(), "prefix": prefix})

        elif actor.kind == "kerr_black_hole":
            from sim_core.kerr_camera import bake_track

            k_track, k_truth = bake_track(spec, actor)
            npz_payload.update({f"kerr_{k}": v for k, v in k_track.items()})
            summary.update(k_truth)
            origin = np.zeros((n_frames, 1, 3), dtype=np.float64)
            npz_payload[f"{prefix}_names"] = np.asarray([actor.name])
            npz_payload[f"{prefix}_scene_xyz"] = origin
            _register_body_anchor(anchor_map, vel_map, actor.name, origin[:, 0, :])
            text = (
                f"Light paths follow the exact Kerr metric. Spin a* = "
                f"{actor.spin_a_star:g} is "
                + ("an assumed model value" if actor.spin_status == "assumed_model"
                   else "measured")
                + ". Gas texture is illustrative, exposure adapts like a camera.")
            summary.setdefault("disclosures", []).append(
                {"actor": aid, "structure": "kerr_black_hole", "text": text})
            actors_meta.append({
                **actor.model_dump(), "prefix": prefix, "names": [actor.name],
                "names_key": f"{prefix}_names", "pos_key": f"{prefix}_scene_xyz",
                "radii_units": {actor.name: k_truth["kerr_horizon_rg"]}, "trails": False})

        elif actor.kind == "sun_voyage":
            from sim_core.sun_voyage import bake_voyage

            v_track, v_truth = bake_voyage(spec, actor)
            npz_payload.update({f"voyage_{k}": v for k, v in v_track.items()})
            summary.update(v_truth)
            for k, name in enumerate(v_track["names"]):
                _register_body_anchor(anchor_map, vel_map, str(name),
                                      v_track["positions"][:, k])
            _register_body_anchor(anchor_map, vel_map, "Galactic centre",
                                  np.zeros((n_frames, 3), dtype=np.float64))
            summary.setdefault("disclosures", []).append({
                "actor": aid, "structure": "sun_voyage", "text": (
                    "Not to scale: the Sun, planets and their orbits are hugely "
                    "enlarged, planet loops are stretched along the path, and the "
                    f"Sun's rise and fall is drawn {actor.wave_gain:g} times taller. "
                    "The galaxy is held still so the Sun's path shows. The spiral "
                    "arms are an illustrative model.")})
            actors_meta.append({**actor.model_dump(), "prefix": prefix, "trails": False})

        elif actor.kind == "santa_sled":
            from sim_core.santa_sled import bake_santa

            v_track, v_truth = bake_santa(spec, actor)
            npz_payload.update({f"santa_{k}": v for k, v in v_track.items()})
            summary.update(v_truth)
            for k, name in enumerate(v_track["names"]):
                _register_body_anchor(anchor_map, vel_map, str(name),
                                      v_track["positions"][:, k])
            _register_body_anchor(anchor_map, vel_map, "Galactic centre",
                                  np.zeros((n_frames, 3), dtype=np.float64))
            summary.setdefault("disclosures", []).append({
                "actor": aid, "structure": "santa_sled", "text": (
                    "The sled, reindeer and snowman are imagined. Not to scale: the "
                    "Sun, planets and sled are hugely enlarged, and the sled grows as "
                    "the camera pulls back. The snowman is drawn smaller than the "
                    "Fermi bubbles and grows to their real size, about 25,000 "
                    "light years each way, as he melts, then turns back. The bubbles are seen in gamma "
                    "rays, so their colour is added, and their outline is simplified. "
                    f"The Sun's rise and fall is drawn {actor.wave_gain:g} times taller. "
                    "The galaxy is held still so the Sun's path shows. The spiral "
                    "arms are an illustrative model.")})
            actors_meta.append({**actor.model_dump(), "prefix": prefix, "trails": False})

        elif actor.kind == "well_grid":
            from sim_core.well_grid import bake_wells, camera_lookup

            w_track, w_truth = bake_wells(spec, actor)
            npz_payload.update({f"wells_{k}": v for k, v in w_track.items()})
            summary.update(w_truth)
            for k, name in enumerate(w_track["names"]):
                _register_body_anchor(anchor_map, vel_map, str(name),
                                      w_track["positions"][:, k])
            _register_body_anchor(anchor_map, vel_map, "Grid",
                                  np.repeat(camera_lookup("Grid")[None], n_frames, axis=0))
            summary.setdefault("disclosures", []).append({
                "actor": aid, "structure": "well_grid", "text": (
                    "Not to scale: sizes and distances are compressed so every body "
                    "fits in one view. Wider bodies are always drawn wider. Well depth "
                    "follows escape speed, also compressed. The grid is a picture of "
                    "gravity, not a real surface. Black hole spin "
                    f"{actor.spin_a_star:g} is "
                    + ("an assumed model value" if actor.spin_status == "assumed_model"
                       else "measured") + ". Circling dust is decorative.")})
            actors_meta.append({**actor.model_dump(), "prefix": prefix, "trails": False})

        elif actor.kind == "kit_scene":
            from sim_core.kit_scene import bake_kit, disclosure

            t_track, t_truth = bake_kit(spec, actor)
            npz_payload.update({f"kit_{k}": v for k, v in t_track.items()})
            summary.update(t_truth)
            for k, name in enumerate(t_track["names"]):
                _register_body_anchor(anchor_map, vel_map, str(name),
                                      t_track["positions"][:, k])
            for name, point in actor.points.items():
                _register_body_anchor(anchor_map, vel_map, name, np.repeat(
                    np.asarray(point, dtype=np.float64)[None], n_frames, axis=0))
            summary.setdefault("disclosures", []).append({
                "actor": aid, "structure": "kit_scene", "text": disclosure(actor)})
            actors_meta.append({**actor.model_dump(), "prefix": prefix, "trails": False})

        elif actor.kind == "galaxy_merger":
            from sim_core.galaxy_merger import bake_merger

            g_track, g_truth = bake_merger(spec, actor)
            npz_payload.update({f"merger_{k}": v for k, v in g_track.items()})
            summary.update(g_truth)
            for k, name in enumerate(g_track["names"]):
                _register_body_anchor(anchor_map, vel_map, str(name),
                                      g_track["positions"][:, k])
            summary.setdefault("disclosures", []).append({
                "actor": aid, "structure": "galaxy_merger", "text": (
                    "One possible path, not a forecast. Millions of test stars move "
                    "in the gravity of two model galaxies; friction is simplified and "
                    "smaller neighbour galaxies are left out. Sizes and distances of "
                    "the galaxies are to scale. The Sun's marker is hugely enlarged. "
                    "Until the galaxies meet, their spin is shown slower than the "
                    "clock. Spiral arm patterns are illustrative.")})
            actors_meta.append({**actor.model_dump(), "prefix": prefix, "trails": False})

        elif actor.kind == "star_orbits":
            from sim_core.star_orbits import HERO, PASS_SHARE, bake_orbits

            o_track, o_truth = bake_orbits(spec, actor)
            npz_payload.update({f"orbits_{k}": v for k, v in o_track.items()})
            summary.update(o_truth)
            for k, name in enumerate(o_track["names"]):
                _register_body_anchor(anchor_map, vel_map, str(name),
                                      o_track["positions"][:, k])
            _register_body_anchor(anchor_map, vel_map, "S2 pass",
                                  PASS_SHARE * o_track["positions"][:, HERO])
            summary.setdefault("disclosures", []).append({
                "actor": aid, "structure": "star_orbits", "text": (
                    "Every named star follows its measured orbit. Orbits and the "
                    "black hole are to scale; stars are drawn hugely enlarged. The "
                    "black hole's gas disc is illustrative and brighter than life, "
                    f"and its spin {actor.spin_a_star:g} is "
                    + ("an assumed model value" if actor.spin_status == "assumed_model"
                       else "measured") + ". When too small to see, a small glow marks "
                    "it. Trail colours, faint background stars and passing specks are "
                    "decorative. Time runs slower during the close pass.")})
            actors_meta.append({**actor.model_dump(), "prefix": prefix, "trails": False})

        elif actor.kind == "cosmic_web":
            from sim_core.cosmic_web import PLACES, bake_web, camera_lookup

            s_track, s_truth = bake_web(spec, actor)
            npz_payload.update({f"web_{k}": v for k, v in s_track.items()})
            summary.update(s_truth)
            for name in (*PLACES, "Between", "Supercluster"):
                _register_body_anchor(anchor_map, vel_map, name, np.tile(camera_lookup(name), (len(s_track["km"]), 1)))
            summary.setdefault("disclosures", []).append({
                "actor": aid, "structure": "cosmic_web", "text": (
                    "Every dot is a real galaxy from the 2MASS Redshift Survey (Huchra et al. 2012), placed "
                    "by its recession speed, so distances are approximate. Clusters stretched by their own "
                    "motions are squeezed back. All galaxies are drawn far too big; their shapes, tilts and "
                    "colours are invented. The coloured crowds are marked by hand. The streams are worked out "
                    "from the galaxies' light as a stand-in for mass, in simple large-scale theory, with the "
                    "strip our own galaxy hides filled in from beside it; they are a guide, not a measurement. "
                    "The line behind us shows the measured direction of our motion, not a real trail.")})
            actors_meta.append({**actor.model_dump(), "prefix": prefix, "trails": False})

        elif actor.kind == "far_future":
            from sim_core.far_future import bake_future

            f_track, f_truth = bake_future(spec, actor)
            npz_payload.update({f"future_{k}": v for k, v in f_track.items()})
            summary.update(f_truth)
            for k, name in enumerate(f_track["names"]):
                _register_body_anchor(anchor_map, vel_map, str(name), f_track["positions"][:, k])
            summary.setdefault("disclosures", []).append({
                "actor": aid, "structure": "far_future", "text": (
                    "One possible future, not a forecast. Millions of test stars move in the gravity of "
                    "model galaxies. The two small galaxies start from their measured places and speeds; "
                    "their pull on our galaxy is left out, friction on the Large Magellanic Cloud is tuned "
                    "to the published merger time, and their green and pink are invented so they can be "
                    "told apart. The bright star clusters of the merged galaxy are test stars picked at "
                    "random and drawn large. Whether Andromeda merges with us at all is about even odds. Disc spin is "
                    "shown slower than the clock before Andromeda arrives, and the merged galaxy's stars "
                    "move slower than the clock after 7 billion years. The far dots are real galaxies from "
                    "the 2MASS Redshift Survey (Huchra et al. 2012), drawn far too big. In the pull back our "
                    "galaxy is drawn thousands of times too big beside them. They are all pushed apart by "
                    "the same stretch, for steady dark energy; in truth tight groups stay together. The "
                    "streams are worked out from today's galaxies, and how they break up, and how fast "
                    "galaxies redden and go dark, is illustrative.")})
            actors_meta.append({**actor.model_dump(), "prefix": prefix, "trails": False})

        elif actor.kind == "trojan_swarms":
            from sim_core.trojans import bake_trojans, camera_lookup

            s_track, s_truth = bake_trojans(spec, actor)
            npz_payload.update({f"trojans_{k}": v for k, v in s_track.items()})
            summary.update(s_truth)
            for name in ("Swarm", "Sun"):
                _register_body_anchor(anchor_map, vel_map, name, np.tile(
                    camera_lookup(name), (len(s_track["years"]), 1)))
            summary.setdefault("disclosures", []).append({
                "actor": aid, "structure": "trojan_swarms", "text": (
                    "Every asteroid follows its real orbit from the NASA/JPL Small-Body Database. "
                    "Asteroids, Jupiter and the Sun are all drawn far too big, and time is sped up. "
                    "Rock shapes and spins are invented. Gold marks the swarm ahead of Jupiter and "
                    "blue the one behind; the colours are not real. The second swarm is there all "
                    "along but is lit up late. Orbit and triangle lines are guides, and the "
                    "background stars are decorative.")})
            actors_meta.append({**actor.model_dump(), "prefix": prefix, "trails": False})

        elif actor.kind == "star_river":
            from sim_core.star_river import bake_river, camera_lookup

            r_track, r_truth = bake_river(spec, actor)
            npz_payload.update({f"river_{k}": v for k, v in r_track.items()})
            summary.update(r_truth)
            for name in ("Sun", "Big Dipper"):
                _register_body_anchor(anchor_map, vel_map, name, np.tile(
                    camera_lookup(name), (len(r_track["years"]), 1)))
            summary.setdefault("disclosures", []).append({
                "actor": aid, "structure": "star_river", "text": (
                    "Star places and motions are real, from the HYG catalogue, in straight lines. "
                    "Not to scale: the Sun, planets, planet orbits and named stars are hugely "
                    "enlarged, planet loops are stretched along the path, and time is sped up. "
                    "The spiral galaxy behind is an illustrative model at its own much smaller "
                    "scale and passes by faster than it should. Neighbour stars are "
                    "brightened, trails and Dipper lines are guides, and the skyline is invented. "
                    "The sky's nightly turn is left out.")})
            actors_meta.append({**actor.model_dump(), "prefix": prefix, "trails": False})

        elif actor.kind == "gas_stripping":
            from sim_core.norma import bake_norma, camera_lookup

            g_track, g_truth = bake_norma(spec, actor)
            npz_payload.update({f"norma_{k}": v for k, v in g_track.items()})
            summary.update(g_truth)
            for name in ("Spiral", "Tail", "Cluster"):
                _register_body_anchor(anchor_map, vel_map, name, np.stack([
                    camera_lookup(name, i / float(spec.fps)) for i in range(len(g_track["myr"]))]))
            summary.setdefault("disclosures", []).append({
                "actor": aid, "structure": "gas_stripping", "text": (
                    "A simulation of the galaxy ESO 137-001 in the Norma Cluster. The gas is test "
                    "particles pushed by a simple wind and pulled by gravity; swirls are added by a "
                    "formula and the wind starts faster than in life. The brightest cluster galaxies "
                    "start where the 2MASS Redshift Survey sees them; their depth, sideways speed and "
                    "shapes are invented, and the fainter ones are invented. In the wide view galaxies "
                    "are drawn larger than life, and the other spirals with tails are examples. Time "
                    "is sped up. The fade to gold is the usual outcome, not a measured future.")})
            actors_meta.append({**actor.model_dump(), "prefix": prefix, "trails": False})

        elif actor.kind == "earth_laps":
            from sim_core.earth_laps import bake_laps, camera_lookup

            s_track, s_truth = bake_laps(spec, actor)
            npz_payload.update({f"laps_{k}": v for k, v in s_track.items()})
            summary.update(s_truth)
            for name in ("Ahead", "Earth"):
                _register_body_anchor(anchor_map, vel_map, name, np.tile(
                    camera_lookup(name), (len(s_track["minutes"]), 1)))
            summary.setdefault("disclosures", []).append({
                "actor": aid, "structure": "earth_laps", "text": (
                    "The station's height, tilt and lap time, the turning of the Earth and "
                    "the direction of the December Sun are real. City lights and land are "
                    "NASA maps. Time is sped up: over a hundred times at the start, then "
                    "thousands of times. City lights are brightened, their finest grain and "
                    "the clouds' detail are illustrative, and the clouds do not move. The "
                    "Sun is drawn a little larger with an added glare. The gold line is the "
                    "station's path over the turning ground. Background stars are decorative.")})
            actors_meta.append({**actor.model_dump(), "prefix": prefix, "trails": False})

        elif actor.kind == "ground_flight":
            from sim_core.ground_film import bake_ground

            s_track, s_truth = bake_ground(spec, actor)
            path = s_track.pop("guide")
            npz_payload.update({f"ground_{k}": v for k, v in s_track.items()})
            summary.update(s_truth)
            _register_body_anchor(anchor_map, vel_map, "Guide", path)
            summary.setdefault("disclosures", []).append({
                "actor": aid, "structure": "ground_flight", "text": (
                    "The ground is a real place, from heights measured by spacecraft. Heights are "
                    f"stretched {s_truth['ground_stretch']:g} times. Gullies, layers, dunes, stones and "
                    "craters too small for the map are simulated. Colours, haze, mist and stars are "
                    "artistic. The speed is far beyond any real craft. The counter uses real, "
                    "unstretched heights.")})
            actors_meta.append({**actor.model_dump(), "prefix": prefix, "trails": False})

        elif actor.kind == "ring_flight":
            from sim_core.ring_film import bake_rings

            s_track, s_truth = bake_rings(spec, actor)
            path = s_track.pop("guide")
            npz_payload.update({f"rings_{k}": v for k, v in s_track.items()})
            summary.update(s_truth)
            _register_body_anchor(anchor_map, vel_map, "Guide", path)
            summary.setdefault("disclosures", []).append({
                "actor": aid, "structure": "ring_flight", "text": (
                    "Saturn's shape, the place of each ring and the shadows are real. Every lump of ice, "
                    "the finest ringlets, the clumps and the glowing dust are simulated. The ice is spread "
                    "thicker than in the real rings so the camera can pass. Light and colours are artistic. "
                    "The speed is far beyond any real craft.")})
            actors_meta.append({**actor.model_dump(), "prefix": prefix, "trails": False})

        elif actor.kind == "jupiter_fall":
            from sim_core.jupiter_film import bake_jupiter

            s_track, s_truth = bake_jupiter(spec, actor)
            path = s_track.pop("guide")
            npz_payload.update({f"jupiter_{k}": v for k, v in s_track.items()})
            summary.update(s_truth)
            _register_body_anchor(anchor_map, vel_map, "Guide", path)
            summary.setdefault("disclosures", []).append({
                "actor": aid, "structure": "jupiter_fall", "text": (
                    "Jupiter's size and its face from afar are real, and so is the warmth at each depth, "
                    "from the Galileo probe of 1995. The order of the three cloud layers is what scientists "
                    "expect. The swirls come from a fluid simulation, and every cloud and flash is simulated. "
                    "Light and colours, above all the glow far below, are artistic. The fall is sped up.")})
            actors_meta.append({**actor.model_dump(), "prefix": prefix, "trails": False})

        elif actor.kind == "storm_flight":
            from sim_core.storm_film import bake_storm

            s_track, s_truth = bake_storm(spec, actor)
            path = s_track.pop("guide")
            npz_payload.update({f"storm_{k}": v for k, v in s_track.items()})
            summary.update(s_truth)
            _register_body_anchor(anchor_map, vel_map, "Guide", path)
            summary.setdefault("disclosures", []).append({
                "actor": aid, "structure": "storm_flight", "text": (
                    "The planet's size, its distance and its two stars that pass in front of each other are "
                    "measured. Nobody has seen its clouds: every cloud, storm and colour is imagined. Both suns "
                    "are drawn many times larger than they would look, and the flight, the sunset and the "
                    "stars' movement are sped up.") if actor.world == "two_suns" else (
                    "The planet's size, distance, heat and fast wind are measured or worked out from "
                    "measurements, and Hubble saw its deep blue colour. Glass in its air is a leading idea, not "
                    "proven. Nobody has seen its clouds: every cloud, storm and streak of glass is simulated. "
                    "Light and colours are artistic and the flight is sped up.")})
            actors_meta.append({**actor.model_dump(), "prefix": prefix, "trails": False})

        elif actor.kind == "lava_flight":
            from sim_core.lava_film import bake_lava

            s_track, s_truth = bake_lava(spec, actor)
            path = s_track.pop("guide")
            npz_payload.update({f"lava_{k}": v for k, v in s_track.items()})
            summary.update(s_truth)
            _register_body_anchor(anchor_map, vel_map, "Guide", path)
            summary.setdefault("disclosures", []).append({
                "actor": aid, "structure": "lava_flight", "text": (
                    "The planet's size, its distance from its star and the width of the star in its sky are "
                    "measured. Nobody has seen its surface: the ground, the lava rivers and the haze are "
                    "invented. Lava there is likely but not proven. The rock is lit more brightly than it "
                    "would be, and the star is dimmed so its face can be seen. The flight is sped up.")})
            actors_meta.append({**actor.model_dump(), "prefix": prefix, "trails": False})

        elif actor.kind == "saturn_rain":
            from sim_core.saturn_rain import bake_rain, camera_lookup

            s_track, s_truth = bake_rain(spec, actor)
            npz_payload.update({f"rain_{k}": v for k, v in s_track.items()})
            summary.update(s_truth)
            for name in ("Saturn", "Ring", "Inner edge", "Rain"):
                _register_body_anchor(anchor_map, vel_map, name, np.tile(
                    camera_lookup(name), (len(s_track["tonnes"]), 1)))
            summary.setdefault("disclosures", []).append({
                "actor": aid, "structure": "saturn_rain", "text": (
                    "Saturn's shape, where each ring lies, how fast the ice circles and the "
                    "latitudes where the rain lands are real or follow from a simple magnet "
                    "field. The rain is about 10 tonnes a second, a published estimate; "
                    "others differ a lot. The rings run out in less than 100 million years by "
                    "one estimate; most of that passes here in eight seconds. The ice lumps near the camera "
                    "are drawn hugely too big, and the rain is far too faint to see in life. "
                    "The finest ring lines, the glints, the order in which the rings fade and "
                    "the colours are illustrative. Background stars are decorative.")})
            actors_meta.append({**actor.model_dump(), "prefix": prefix, "trails": False})

        elif actor.kind == "neutron_stars":
            from sim_core.neutron_stars import bake_stars

            s_track, s_truth = bake_stars(spec, actor)
            npz_payload.update({f"ns_{k}": v for k, v in s_track.items()})
            summary.update(s_truth)
            for k, name in enumerate(s_track["names"]):
                _register_body_anchor(anchor_map, vel_map, str(name),
                                      s_track["positions"][:, k])
            _register_body_anchor(anchor_map, vel_map, "Centre",
                                  np.zeros_like(s_track["positions"][:, 0]))
            summary.setdefault("disclosures", []).append({
                "actor": aid, "structure": "neutron_stars", "text": (
                    "The two stars, the distance between them and every lap are drawn to "
                    "scale from the standard formula for an orbit losing energy to "
                    "gravitational waves, for two equal stars. Time is slowed about "
                    f"{s_truth['ns_slowed_times']:.0f} times until they touch, then runs much "
                    "faster. The ripples come twice a lap as real ones do, but are drawn "
                    "hugely too tall, with shorter waves that travel slower than light. "
                    "The dips under the stars, the flash, the jets, the shape of the cloud "
                    "and the gold flecks are illustrative. The cloud's change from blue to "
                    "red follows what was seen in 2017. How much gold such crashes make "
                    "is uncertain. Background stars are decorative.")})
            actors_meta.append({**actor.model_dump(), "prefix": prefix, "trails": False})

        elif actor.kind == "repeat_bites":
            from sim_core.repeat_bites import bake_bites

            s_track, s_truth = bake_bites(spec, actor)
            npz_payload.update({f"bites_{k}": v for k, v in s_track.items()})
            summary.update(s_truth)
            for k, name in enumerate(s_track["names"]):
                _register_body_anchor(anchor_map, vel_map, str(name),
                                      s_track["positions"][:, k])
            _register_body_anchor(anchor_map, vel_map, "Between",
                                  0.5 * s_track["positions"][:, 0])
            summary.setdefault("disclosures", []).append({
                "actor": aid, "structure": "repeat_bites", "text": (
                    "A star losing gas on every close pass is the favoured explanation for "
                    "these flares, not a certainty. The star and each gas particle follow "
                    "their own exact orbits; gas pressure and the star's own pull on gas "
                    "that has left are not solved. Not to scale: the star is drawn far too "
                    "large and its orbit much tighter than the real one. One lap is shown "
                    "as the measured 114 days, so the countdown is real but the orbit's "
                    "shape is illustrative. How the gas settles, the strands and how fast "
                    "the disc brightens are illustrative. Colours are enhanced, and "
                    "passing dust specks and background stars are decorative. Black hole "
                    f"spin {actor.spin_a_star:g} is "
                    + ("an assumed model value" if actor.spin_status == "assumed_model"
                       else "measured") + ". Time runs unevenly.")})
            actors_meta.append({**actor.model_dump(), "prefix": prefix, "trails": False})

        elif actor.kind == "torn_star":
            from sim_core.torn_star import STREAM_SHARE, bake_torn

            s_track, s_truth = bake_torn(spec, actor)
            npz_payload.update({f"tde_{k}": v for k, v in s_track.items()})
            summary.update(s_truth)
            for k, name in enumerate(s_track["names"]):
                _register_body_anchor(anchor_map, vel_map, str(name),
                                      s_track["positions"][:, k])
            _register_body_anchor(anchor_map, vel_map, "Stream",
                                  STREAM_SHARE * s_track["positions"][:, 0])
            summary.setdefault("disclosures", []).append({
                "actor": aid, "structure": "torn_star", "text": (
                    "Each gas particle follows its own orbit from the moment the star "
                    "crosses the tidal distance; gas pressure and self-gravity are not "
                    "solved, and the stream is drawn narrow, as its own gravity would "
                    "hold it. Its separate strands and the passing dust specks are "
                    "decorative. Not to scale: the star is drawn several times too "
                    "large, and the far hole larger than life. The bigger star "
                    "shortens the orbits, and the clock is scaled so the first gas is "
                    "back after the real estimate. The spiral into a disc is "
                    f"illustrative. A faint rim, brighter than life, marks the hole before it "
                    f"has a disc. Black hole spin {actor.spin_a_star:g} is "
                    + ("an assumed model value" if actor.spin_status == "assumed_model"
                       else "measured") + ". Colours and background stars are "
                    "illustrative. Time runs unevenly.")})
            actors_meta.append({**actor.model_dump(), "prefix": prefix, "trails": False})

        elif actor.kind == "planet_birth":
            from sim_core.planet_birth import bake_birth

            b_track, b_truth = bake_birth(spec, actor)
            npz_payload.update({f"birth_{k}": v for k, v in b_track.items()})
            summary.update(b_truth)
            for k, name in enumerate(b_track["names"]):
                _register_body_anchor(anchor_map, vel_map, str(name),
                                      b_track["positions"][:, k])
            summary.setdefault("disclosures", []).append({
                "actor": aid, "structure": "planet_birth", "text": (
                    "The leading picture of how the solar system formed, not a recording. "
                    "The cloud's fall, the swirls, rings, clumps and the clearing of the "
                    "gas are illustrative. Gaps and spiral wakes sit on each planet's "
                    "place in the picture. Not to scale: the Sun and planets are hugely "
                    "enlarged and far orbits are drawn closer in. Turning speeds fall "
                    "outward as Kepler's law asks, in the drawn distances, and are far "
                    "slower than the clock. Today's planet surfaces, colours, orbit lines "
                    "and background stars are illustrative. Planets are shown forming at "
                    "today's distances; they may have moved. Time runs unevenly.")})
            actors_meta.append({**actor.model_dump(), "prefix": prefix, "trails": False})

        elif actor.kind == "zoom_ladder":
            from sim_core.zoom_ladder import bake_ladder

            z_track, z_truth = bake_ladder(spec, actor)
            npz_payload.update({f"zoom_{k}": v for k, v in z_track.items()})
            npz_payload["zoom_rg_km"] = np.float64(z_truth["zoom_rg_km"])
            summary.update(z_truth)
            origin = np.zeros((n_frames, 3), dtype=np.float64)
            for name in ("Earth", actor.black_hole):
                _register_body_anchor(anchor_map, vel_map, name, origin)
            summary.setdefault("disclosures", []).append({
                "actor": aid, "structure": "zoom_ladder", "text": (
                    f"Size comparison: {actor.black_hole} is drawn around the "
                    "solar system at true relative scale, it is not there. "
                    f"Spin a* = {actor.spin_a_star:g} is "
                    + ("an assumed model value" if actor.spin_status == "assumed_model"
                       else "measured")
                    + ". Star streaks and gas texture are illustrative. Planets "
                    "too small to see are drawn as dots.")})
            actors_meta.append({**actor.model_dump(), "prefix": prefix, "trails": False})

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
                from sim_core.phase2_truth import (
                    halo_scene_radii, halo_truth_summary)
                summary.update(halo_truth_summary())
                halo_radii = halo_scene_radii(float(actor.scene_radius))
                summary["halo_scene_radii"] = halo_radii
            else:
                halo_radii = None
            summary.setdefault("cosmic_scene_radii", {})[aid] = float(actor.scene_radius)
            actors_meta.append({
                "id": aid, "kind": "cosmic_structure",
                "structure": actor.structure,
                "visible_span_au": actor.visible_span_au,
                "scene_radius": actor.scene_radius,
                "member_names": member_names,
                "halo_scene_radii": halo_radii,
                "disclosure": disclosure,
            })

        elif actor.kind == "scale_journey":
            from sim_core.scale_journey import (
                arc_positions, compute_active_rung_schedule, ladder_rungs,
                pairwise_ratio_check, range_truth_value, rung_disputed,
                rung_range, rung_size)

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
            from sim_core.scale_maps import scale_journey_radii as _radii_fn

            drawn_radii = [float(v) for v in _radii_fn(sizes)]
            staging = getattr(actor, "staging", "concentric")
            # Concentric staging keeps rungs at the origin. Arc
            # staging bakes side-by-side horizon-arc offsets per
            # frame; runner, anchors and Gate B0 read this array.
            pos = np.zeros((n_frames, len(rungs), 3), dtype=np.float64)
            if staging == "side_by_side_arc":
                for f_idx in range(n_frames):
                    u = f_idx / max(n_frames - 1, 1)
                    pos[f_idx] = np.asarray(
                        arc_positions(u, drawn_radii), dtype=np.float64)
            npz_payload[f"{prefix}_names"] = np.asarray(names)
            npz_payload[f"{prefix}_scene_xyz"] = pos
            npz_payload[f"{prefix}_sizes"] = sizes
            pw_checks = pairwise_ratio_check(rungs)
            if pw_checks:
                npz_payload[f"{prefix}_pairwise_ratios"] = np.asarray(
                    [float(c["ratio"]) for c in pw_checks], dtype=np.float64
                )
            summary[f"{actor.ladder}_pairwise_ratios"] = pw_checks
            rung_sched = compute_active_rung_schedule(
                names, n_frames, float(spec.duration_sec),
                staging=staging, radii=drawn_radii)
            active_idx_arr = np.asarray(
                rung_sched["active_rung_index"], dtype=np.int32)
            npz_payload[f"{prefix}_active_rung_index"] = active_idx_arr
            npz_payload["active_rung_index"] = active_idx_arr
            summary[f"{actor.ladder}_rung_count"] = len(rungs)
            summary[f"{actor.ladder}_rung_names"] = names
            summary[f"{actor.ladder}_active_rung_windows"] = (
                rung_sched["rung_windows"])
            summary["ladder_rung_names"] = names
            summary["ladder_active_rung_windows"] = rung_sched["rung_windows"]
            summary[f"{actor.ladder}_size_ratio"] = float(sizes.max() / sizes.min())
            # Drawn radii are log-compressed (scale_maps band 1.5-11);
            # the true ratio above is readout truth, not drawn size.
            from sim_core.scale_maps import SCALE_JOURNEY_DISCLOSURE

            summary.setdefault("disclosures", []).append(
                {"actor": aid, "structure": "scale_journey",
                 "text": SCALE_JOURNEY_DISCLOSURE})
            # Range truth (Rig v7 P4): a range rung emits
            # {"min", "max"}, never its pinned midpoint alone, so
            # Gate A2 range wording and the midpoint ban bind.
            summary[f"{actor.ladder}_first_rung_size"] = \
                range_truth_value(rungs[0])
            summary[f"{actor.ladder}_last_rung_size"] = \
                range_truth_value(rungs[-1])
            summary[f"{actor.ladder}_first_rung_name"] = names[0]
            summary[f"{actor.ladder}_last_rung_name"] = names[-1]
            summary[f"{actor.ladder}_rung_ranges"] = [
                ({"name": r["name"], **rung_range(r)}
                 if rung_range(r) else None) for r in rungs]
            summary[f"{actor.ladder}_disputed_rungs"] = [
                r["name"] for r in rungs if rung_disputed(r)]
            summary[f"{actor.ladder}_staging"] = staging
            if rung_disputed(rungs[-1]) or rung_range(rungs[-1]):
                last_truth = range_truth_value(rungs[-1])
                if isinstance(last_truth, dict):
                    first_truth = range_truth_value(rungs[0])
                    if isinstance(first_truth, dict):
                        summary[f"{actor.ladder}_size_ratio_range"] = {
                            "min": last_truth["min"] / first_truth["max"],
                            "max": last_truth["max"] / first_truth["min"],
                        }
                    else:
                        summary[f"{actor.ladder}_size_ratio_range"] = {
                            "min": last_truth["min"] / float(sizes[0]),
                            "max": last_truth["max"] / float(sizes[0]),
                        }
            if actor.ladder == "black_holes":
                # Shadow diameter = 2 * 2.598 r_s, r_s = 2GM/c^2.
                # Constants match verify.verify_bh_shadow.
                rs_km_per_msun = 2.0 * 6.67430e-11 * 1.98847e30 / 299792458.0**2 / 1000.0
                shadow_diam = 2.0 * (3.0 * float(np.sqrt(3.0)) / 2.0) * rs_km_per_msun
                summary["black_holes_first_shadow_diameter_km"] = float(shadow_diam * sizes[0])
                last_mass = range_truth_value(rungs[-1])
                summary["black_holes_last_shadow_diameter_km"] = (
                    {"min": float(shadow_diam * last_mass["min"]),
                     "max": float(shadow_diam * last_mass["max"])}
                    if isinstance(last_mass, dict)
                    else float(shadow_diam * sizes[-1]))
                look = spec.look
                if any(str(n).strip().lower() in ("ton 618", "ton618") for n in names):
                    from sim_core.kerr_raytracer_mlx import (
                        ton618_neptune_comparison_spec,
                    )
                    ton_idx = next(
                        idx for idx, n in enumerate(names)
                        if str(n).strip().lower() in ("ton 618", "ton618")
                    )
                    comp = ton618_neptune_comparison_spec(
                        mass_msun=float(sizes[ton_idx])
                    )
                    npz_payload["comparison_ring_names"] = np.asarray(
                        [comp["outer_name"], comp["inner_name"]]
                    )
                    npz_payload["comparison_ring_radii_au"] = np.asarray(
                        [comp["ton618_rs_au"], comp["neptune_orbit_au"]],
                        dtype=np.float64,
                    )
                    npz_payload["comparison_ring_radii_rg"] = np.asarray(
                        [comp["ton618_rs_rg"], comp["neptune_orbit_rg"]],
                        dtype=np.float64,
                    )
                    npz_payload["comparison_ring_drawn_radii"] = np.asarray(
                        [comp["ton618_rs_rg"], comp["neptune_orbit_rg"]],
                        dtype=np.float64,
                    )
                    npz_payload["comparison_ring_true_ratio"] = np.asarray(
                        [comp["true_ratio"]], dtype=np.float64
                    )
                    summary["ton618_neptune_comparison_ring"] = comp
                if look.phase6_spin_a_star is not None:
                    from sim_core.geodesics import SUBRING_DEMAGNIFICATION
                    from sim_core.kerr import (
                        disclosure_line, isco_period_s, isco_rg,
                        time_compression_x)
                    from sim_core.kerr_raytracer_mlx import (
                        bardeen_shadow_extents_rg,
                    )
                    spin = float(look.phase6_spin_a_star)
                    mass = float(sizes[-1])
                    period_days = isco_period_s(mass, spin) / 86400.0
                    compression = time_compression_x(
                        mass, spin, float(spec.duration_sec))
                    bardeen = bardeen_shadow_extents_rg(spin, inclination_deg=90.0)
                    summary["ton618_subring_demagnification"] = float(
                        SUBRING_DEMAGNIFICATION)
                    summary["ton618_isco_rg"] = float(isco_rg(spin))
                    summary["ton618_isco_period_days"] = float(period_days)
                    summary["ton618_time_compression_x"] = float(compression)
                    summary["ton618_spin_a_star"] = spin
                    summary["ton618_spin_status"] = look.phase6_spin_status
                    summary["ton618_shadow_prograde_rg"] = float(
                        bardeen["prograde_rg"])
                    summary["ton618_shadow_retrograde_rg"] = float(
                        bardeen["retrograde_rg"])
                    summary["ton618_disclosure"] = disclosure_line(
                        spin, compression,
                        look.phase6_spin_status or "assumed_model")
                    summary.setdefault("disclosures", []).append({
                        "actor": aid, "structure": "ton618_kerr",
                        "text": summary["ton618_disclosure"]})
            actors_meta.append({
                "id": aid, "kind": "scale_journey", "ladder": actor.ladder,
                "names": names, "names_key": f"{prefix}_names",
                "pos_key": f"{prefix}_scene_xyz",
                "sizes": [float(v) for v in sizes],
                # Single source: radii computed here, runner reads data.
                "radii": drawn_radii,
                "sizes_key": f"{prefix}_sizes",
                "morphology": [str(r.get("morphology", "")) for r in rungs],
                "teff_k": [float(r.get("teff_k", 0.0) or 0.0) for r in rungs],
                "is_home": [bool(r.get("is_home", False)) for r in rungs],
                "display_range_text": [str(r.get("display_range_text", "")) for r in rungs],
                "home_reference": actor.home_reference,
                "staging": staging,
                "cross_dissolve_frames": int(
                    getattr(actor, "cross_dissolve_frames", 18)),
                "rung_ranges": [
                    rung_range(r) for r in rungs],
                "disputed": [rung_disputed(r) for r in rungs],
                "halo_range_ly": [
                    r.get("diameter_halo_range_ly") for r in rungs],
                "phase6_black_hole": {
                    "target_rung": names[-1] if names else None,
                    "disc_strands": spec.look.phase6_disc_strands,
                    "spin_a_star": spec.look.phase6_spin_a_star,
                    "spin_status": spec.look.phase6_spin_status,
                    "lensing_halo": bool(spec.look.phase6_lensing_halo),
                    "geodesic_orders": list(
                        spec.look.phase6_geodesic_orders),
                    "subring_orders_declared":
                        spec.look.phase6_subring_orders_declared,
                    "field_width_start_rs":
                        spec.look.phase6_field_width_start_rs,
                    "field_width_end_rs":
                        spec.look.phase6_field_width_end_rs,
                } if actor.ladder == "black_holes" else None,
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
            vector_meta = None
            if getattr(actor, "vector_field", None) is not None:
                from sim_core.vector_field import (
                    CMB_RADIUS_KM, EARTH_RADIUS_KM, arrow_field,
                    crossing_planes, gravity_ms2)
                vf = actor.vector_field
                arrows = arrow_field(
                    shell_radii_re=tuple(float(v) for v in vf.shell_radii_re),
                    arrows_per_shell=int(vf.arrows_per_shell),
                    cutaway_radii_km=tuple(
                        float(v) for v in vf.cutaway_radii_km),
                    cutaway_plane_azimuths_deg=(
                        -float(actor.wedge_deg) / 2.0,
                        float(actor.wedge_deg) / 2.0))
                planes = crossing_planes(tuple(vf.crossing_planes))
                unit = float(actor.radius_units) / EARTH_RADIUS_KM
                npz_payload[f"{prefix}_vector_tails_xyz"] = (
                    arrows.tails_km * unit).astype(np.float32)
                npz_payload[f"{prefix}_vector_directions_xyz"] = (
                    arrows.directions).astype(np.float32)
                npz_payload[f"{prefix}_vector_magnitudes"] = (
                    arrows.magnitudes).astype(np.float64)
                npz_payload[f"{prefix}_vector_lengths_units"] = (
                    arrows.lengths * float(actor.radius_units)).astype(
                        np.float64)
                npz_payload[f"{prefix}_vector_radii_km"] = (
                    arrows.radii_km).astype(np.float64)
                plane_meta = []
                for plane in planes:
                    key = f"{prefix}_crossing_{plane.name}"
                    npz_payload[f"{key}_points_xyz"] = (
                        plane.points_km * unit).astype(np.float32)
                    npz_payload[f"{key}_potential"] = plane.potential
                    npz_payload[f"{key}_gravity_xyz"] = plane.gravity
                    plane_meta.append({
                        "name": plane.name,
                        "points_key": f"{key}_points_xyz",
                        "potential_key": f"{key}_potential",
                        "gravity_key": f"{key}_gravity_xyz",
                    })
                radii_km = np.linspace(
                    EARTH_RADIUS_KM, 0.0, n_frames, dtype=np.float64)
                gravity = np.asarray(
                    [gravity_ms2(float(r)) for r in radii_km],
                    dtype=np.float64)
                npz_payload["prem_gravity_ms2"] = gravity
                npz_payload["prem_gravity_radius_km"] = radii_km
                summary["prem_g_surface_ms2"] = float(
                    gravity_ms2(EARTH_RADIUS_KM))
                summary["prem_g_cmb_ms2"] = float(gravity_ms2(CMB_RADIUS_KM))
                summary["prem_g_centre_ms2"] = float(gravity_ms2(0.0))
                summary["prem_cmb_radius_km"] = float(CMB_RADIUS_KM)
                summary["prem_source_note"] = vf.source_note
                vector_meta = {
                    "declaration": vf.model_dump(),
                    "tails_key": f"{prefix}_vector_tails_xyz",
                    "directions_key": f"{prefix}_vector_directions_xyz",
                    "magnitudes_key": f"{prefix}_vector_magnitudes",
                    "lengths_key": f"{prefix}_vector_lengths_units",
                    "radii_key": f"{prefix}_vector_radii_km",
                    "arrow_count": int(len(arrows.tails_km)),
                    "crossing_planes": plane_meta,
                    "sparkline_key": "prem_gravity_ms2",
                    "sparkline_radius_key": "prem_gravity_radius_km",
                    "source_note": vf.source_note,
                }
                summary.setdefault("disclosures", []).append({
                    "actor": aid, "structure": "vector_field",
                    "text": vf.source_note})
            actors_meta.append({
                "id": aid, "kind": "interior", "body": actor.body,
                "wedge_deg": float(actor.wedge_deg),
                "radius_units": float(actor.radius_units),
                "layers": [{"name": l.name, "kind": l.kind,
                            "r_outer_km": float(l.r_outer_km)}
                           for l in model.layers],
                "body_radius_km": float(model.radius_km),
                "vector_field": vector_meta,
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
            oval_lat_deg = float(
                auroral_oval_latitude_deg(p_dyn, float(actor.bz_nt)))
            summary[f"magnetosphere_{aid}_oval_lat_deg"] = oval_lat_deg
            summary[f"magnetosphere_{aid}_solar_wind_speed_km_s"] = float(
                actor.speed_km_s)
            summary[f"magnetosphere_{aid}_density_cm3"] = float(
                actor.density_cm3)
            summary.setdefault("disclosures", []).append(
                {"actor": aid, "structure": "magnetosphere",
                 "text": "Magnetopause from Shue et al. 1998 for the "
                         "stated solar-wind pressure and IMF Bz. "
                         "Auroral oval latitude is a declared empirical "
                         "approximation."})
            # Forward the baked oval latitude and solar-wind speed
            # in the actor record. Without oval_lat_deg the runner
            # fell back to min(67, 52 + 1.5 r0) (60.5 deg on the G5
            # film) while Card 4 printed the baked 51.1 deg; without
            # the speed the streak builder kept its quiet-wind
            # 400 km/s default against the declared 750 km/s storm.
            actors_meta.append({
                "id": aid, "kind": "magnetosphere",
                "p_dyn_npa": float(p_dyn), "r0_re": float(r0),
                "alpha": float(alpha), "bz_nt": float(actor.bz_nt),
                "oval_lat_deg": oval_lat_deg,
                "aurora_oval_lat_deg": oval_lat_deg,
                "solar_wind_speed_km_s": float(actor.speed_km_s),
                "speed_km_s": float(actor.speed_km_s),
                "density_cm3": float(actor.density_cm3),
            })


    # Phase 6 declarations carried under scale_map.phase6 bake the
    # same actor records as the direct actor kinds. This keeps the
    # proof specs and future actor-kind specs on one runner path.
    existing_kinds = {str(a.get("kind")) for a in actors_meta}
    if phase6_decls.get("limb_foreground") and \
            "limb_foreground" not in existing_kinds:
        record, arrays, truth = _limb_actor_record(
            phase6_decls["limb_foreground"], "phase6_limb",
            "actor_phase6_limb")
        npz_payload.update(arrays)
        summary.update(truth)
        actors_meta.append(record)
        summary.setdefault("disclosures", []).append({
            "actor": record["id"], "structure": "limb_foreground",
            "text": record["disclosure"]})
    if phase6_decls.get("horizon_landmark") and \
            "horizon_landmark" not in existing_kinds:
        record, truth = _horizon_actor_record(
            phase6_decls["horizon_landmark"], "phase6_horizon", n_frames)
        summary.update(truth)
        actors_meta.append(record)
    if spec.look.phase6_pulsar_magnetosphere:
        from sim_core.pulsar_magnetosphere import (
            light_cylinder_radius_km, polar_cap_half_angle_deg,
            spin_disclosure)
        period = float(spec.look.phase6_period_s)
        visual = float(spec.look.phase6_visual_rev_per_sec or 0.40)
        spin = spin_disclosure(period, visual, fps=float(spec.fps))
        if spin["errors"]:
            raise ValueError("; ".join(spin["errors"]))
        summary["crab_light_cylinder_km"] = float(
            light_cylinder_radius_km(period))
        summary["crab_true_hz"] = float(spin["true_hz"])
        summary["crab_polar_cap_half_angle_deg"] = float(
            polar_cap_half_angle_deg(period))
        summary["crab_spin_slowdown_x"] = float(spin["slowdown_x"])
        summary["crab_period_s"] = period
        summary["crab_visual_rev_per_sec"] = visual
        summary["crab_spin_disclosure"] = spin["disclosure"]
        summary.setdefault("disclosures", []).append({
            "actor": "pulsar", "structure": "pulsar_magnetosphere",
            "text": spin["disclosure"]})

    # Sky-dome readout (Rig v5): observer alt-az truth from baked
    # heliocentric positions. Cards and claims read these arrays.
    if getattr(spec, "sky_dome", None) is not None:
        from datetime import datetime, timezone

        from sim_core.sky_dome import (
            datetime_utc_to_jd,
            heliocentric_to_alt_az,
            jd_to_datetime_utc,
        )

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

        jd_arr: np.ndarray | None = None
        if "jd" in tc:
            jd_arr = np.asarray(tc["jd"], dtype=np.float64)
        elif getattr(sd, "epoch_jd", None) is not None:
            jd_arr = float(sd.epoch_jd) + (t_yr - t_yr[0]) * DAYS_PER_JULIAN_YR
        elif getattr(sd, "start_utc", None):
            dt0 = datetime.fromisoformat(str(sd.start_utc).replace("Z", "+00:00"))
            if dt0.tzinfo is None:
                dt0 = dt0.replace(tzinfo=timezone.utc)
            jd_arr = datetime_utc_to_jd(dt0) + (t_yr - t_yr[0]) * DAYS_PER_JULIAN_YR
        else:
            jd_target = body_jd_map.get(sd.target.lower())
            jd_earth = body_jd_map.get("earth")
            if jd_target is not None and jd_earth is not None:
                if float(np.max(np.abs(jd_target - jd_earth))) > 1e-4:
                    raise ValueError(
                        f"sky_dome epoch mismatch between {sd.target!r} "
                        f"(JD {float(jd_target[0]):.5f}) and 'Earth' "
                        f"(JD {float(jd_earth[0]):.5f})")
                jd_arr = jd_target
            elif jd_earth is not None:
                jd_arr = jd_earth
            elif jd_target is not None:
                jd_arr = jd_target
        if jd_arr is None:
            raise ValueError(
                "sky_dome requires an explicit epoch (calendar_utc timeline, "
                "sky_dome.epoch_jd/start_utc, or ephemeris/nbody actor epoch_jd); "
                "refusing to evaluate GMST at Unix epoch 1970-01-01")

        alt = np.zeros(n_frames)
        az = np.zeros(n_frames)
        ra = np.zeros(n_frames)
        dec = np.zeros(n_frames)
        for i in range(n_frames):
            when = jd_to_datetime_utc(float(jd_arr[i]))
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
        npz_payload["sky_jd"] = jd_arr
        summary["sky_alt_first_deg"] = float(alt[0])
        summary["sky_alt_last_deg"] = float(alt[-1])
        summary["sky_target"] = sd.target
        summary["sky_epoch_jd_first"] = float(jd_arr[0])
        summary["sky_epoch_jd_last"] = float(jd_arr[-1])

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
                        # Preserve every non-position key already in
                        # the NPZ (visible, capture_frame, counters,
                        # bound, fallback_rate, jet_power, ...):
                        # export_particles_npz rewrites the file
                        # with pos/age only and silently wiped them.
                        _existing: dict[str, Any] = {}
                        if Path(sw_info["path"]).is_file():
                            with np.load(sw_info["path"]) as _saved:
                                _existing = {
                                    k: _saved[k] for k in _saved.files}
                        export_particles_npz(
                            sw_info["path"], p_xf, pos_dtype=sw_info["pos_dtype"]
                        )
                        if _existing:
                            with np.load(sw_info["path"]) as _saved:
                                _merged = {
                                    k: _saved[k] for k in _saved.files}
                            for _k, _v in _existing.items():
                                if _k not in ("pos", "vel"):
                                    _merged[_k] = _v
                            np.savez_compressed(
                                sw_info["path"], **_merged)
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
    if (spec.hook_opening.mode in ("payoff_frame_zero", "unresolved_question")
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

                t_names_pre = [str(b.get("name", f"Body_{i}")) for i, b in enumerate(actor.bodies)]
                pre_au = np.zeros((n_pre, len(actor.bodies), 3), dtype=np.float64)
                body_methods = []
                parent_pre_offsets: dict[int, tuple[int, np.ndarray]] = {}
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
                            if bm != "analytic_state_kepler":
                                continue
                            b_cfg = actor.bodies[idx]
                            p_name = b_cfg.get("parent")
                            if p_name and str(p_name) in t_names_pre:
                                p_idx = t_names_pre.index(str(p_name))
                                mu_p = float(b_cfg.get("mu_au3_yr2", 4.0 * np.pi ** 2))
                                pre_au[:, idx, :] = _kepler_propagate_state(
                                    phys[0, idx] - phys[0, p_idx],
                                    vel[0, idx] - vel[0, p_idx],
                                    dt_pre,
                                    mu=mu_p,
                                )
                            else:
                                pre_au[:, idx, :] = _kepler_propagate_state(
                                    phys[0, idx], vel[0, idx], dt_pre)
                # Compose parent offsets (mirrors main trajectory_bodies bake so
                # child orbits like Cassini around Saturn stay attached to their
                # parent in pre-roll instead of jumping from the Sun at frame 0).
                for idx, b_cfg in enumerate(actor.bodies):
                    p_name = b_cfg.get("parent")
                    if not p_name:
                        continue
                    p_idx = t_names_pre.index(str(p_name))
                    offset = pre_au[:, idx, :].copy()
                    parent_pre_offsets[idx] = (p_idx, offset)
                    pre_au[:, idx, :] = pre_au[:, p_idx, :] + offset
                pre_scene = _map_positions(scheme, pre_au, scale_params)
                for idx, (p_idx, offset) in parent_pre_offsets.items():
                    disp = actor.bodies[idx].get("display_orbit_units")
                    if disp:
                        norms = np.maximum(
                            np.linalg.norm(offset, axis=-1, keepdims=True), 1e-12)
                        pre_scene[:, idx, :] = (
                            pre_scene[:, p_idx, :]
                            + offset / norms * float(disp))
                method = "+".join(sorted(set(body_methods)))
                if parent_pre_offsets:
                    method += "+parent_offset"
            elif kind == "nbody_group" and am["id"] in nbody_init_states and not am.get("ensemble"):
                p0_nb, v0_nb, m_nb, phys_nb, nb_method = nbody_init_states[am["id"]]
                # Exact backward N-body integration from t=0 across dt_pre (reversed
                # so t runs monotonically 0 -> dt_pre[0], then flipped oldest-first).
                dt_back = np.concatenate([[0.0], dt_pre[::-1]])
                sim_back = integrate_adaptive_at_times(
                    p0_nb,
                    v0_nb,
                    m_nb,
                    dt_back,
                    method="rebound_ias15" if nb_method not in ("dop853",) else "dop853",
                    physics=phys_nb,
                )
                pre_helio = (sim_back["pos"][1:] - sim_back["pos"][1:, 0:1, :])[::-1]
                pre_scene = _map_positions(scheme, pre_helio, scale_params)
                method = "nbody_backward_recompute"
            elif kind == "ephemeris_bodies" and actor is not None:
                jd0 = float(tc["jd"][0]) if "jd" in tc else float(actor.epoch_jd)
                jd_pre = jd0 + dt_pre * DAYS_PER_JULIAN_YR
                pre_au = np.zeros((n_pre, len(actor.bodies), 3), dtype=np.float64)
                jpl = _open_ephemeris(resolved_data, actor.kernel)
                try:
                    for f_idx, jd_val in enumerate(jd_pre):
                        sun_p, _sun_v = _state_ssb(jpl, "Sun", float(jd_val), ephemeris_fallbacks)
                        for b_idx, b_name in enumerate(actor.bodies):
                            bp, _bv = _state_ssb(jpl, b_name, float(jd_val), ephemeris_fallbacks)
                            pre_au[f_idx, b_idx] = bp - sun_p
                finally:
                    jpl.close()
                pre_scene = _map_positions(scheme, pre_au, scale_params)
                method = "ephemeris_recompute"
            if pre_scene is None and am.get("ensemble"):
                # Ensemble actors start at their seeded initial
                # conditions; there is no past trajectory to
                # pre-roll. The generic fallback continued the
                # BH-relative AU state with a 1 Msun Kepler mu and
                # mapped AU (not ensemble units) through the scale
                # map, a ~150x jump at frame 0. No pre-roll is the
                # honest trail for a selected start.
                methods[am["id"]] = "ensemble_start_no_preroll"
                continue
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
                pre_scene = _quadratic_preroll(arr, n_pre)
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
    if any(getattr(a, "kind", None) == "moon_systems_stack"
           for a in spec.actors):
        # Schematic comparison stack: planet centres are staged
        # along the stack axis, not heliocentric positions, so the
        # anchor-derived sun direction points along the stack and
        # every disc renders night-side to the camera (four-moons
        # V6 contrast 0.02..0.07, Dec 18 2026). Use a declared
        # schematic key light from +X and above the stack plane
        # (+Z tilt keeps the u=0.25 crescent readable: Neptune
        # contrast 0.081 with pure +X) and say so in the summary.
        _key = np.asarray((1.0, 0.0, 0.75), dtype=np.float64)
        _key = _key / np.linalg.norm(_key)
        sun_dir_scene = np.tile(_key, (n_frames, 1))
        sun_dir_source = "fallback_declared_moon_stack_schematic"
    npz_payload["sun_dir_scene"] = sun_dir_scene
    if ephemeris_fallbacks:
        summary["ephemeris_fallbacks"] = sorted(ephemeris_fallbacks)
    summary["sun_dir_source"] = sun_dir_source
    summary["sun_dir_fallback"] = sun_dir_source == "fallback_declared"
    summary["sun_fallback_direction"] = list(SUN_FALLBACK_DIRECTION)

    # Default HYG starfield (before packaging so bg_stars_file is set).
    _write_default_bg_stars(spec, out_path, resolved_data, summary)

    # TDE sonification producer: donor-BH separation from baked
    # physical positions, pair mass from the tidal declaration.
    if "sonification_omega_rad_s" not in npz_payload:
        for _actor in spec.actors:
            _td = getattr(_actor, "tidal_disruption", None)
            if _td is None or not _td.bh_mass_msun:
                continue
            _donor = phys_pos_map.get(_td.donor_body.strip().lower())
            _bh = phys_pos_map.get(_td.bh_body.strip().lower())
            if _donor is None or _bh is None:
                continue
            from sim_core.constants import AU_TO_KM as _AU_KM
            _sep_km = np.maximum(
                np.linalg.norm(_donor - _bh, axis=1) * _AU_KM, 1.0)
            _mass_kg = (float(_td.bh_mass_msun)
                        + float(_td.donor_mass_msun or 0.0)) * 1.98847e30
            npz_payload["sonification_omega_rad_s"] = np.sqrt(
                6.67430e-11 * _mass_kg / (_sep_km * 1000.0) ** 3)
            npz_payload["sonification_t_sec"] = np.asarray(
                t_sec, dtype=np.float64)
            summary["sonification_omega_source"] = (
                "donor-BH baked separation, declared pair mass")
            break

    # Horizon stage anchors override ephemeris body anchors: the
    # camera aims at the drawn stage (disc centre), not at the
    # heliocentric Jupiter the ephemeris actor also carries.
    for _am in actors_meta:
        if _am.get("kind") == "horizon_landmark":
            for _disc in _am.get("discs") or []:
                _centre = np.tile(
                    np.asarray(_disc["centre"], dtype=np.float64),
                    (n_frames, 1))
                anchor_map[str(_disc["body"]).lower()] = _centre
                anchor_map[str(_disc["body"])] = _centre
                anchor_map["horizon stage"] = _centre
            _reveal = _am.get("sun_engulfment_reveal")
            if _reveal:
                anchor_map["Sun"] = anchor_map["sun"] = np.tile(
                    np.asarray(_reveal["centre"], dtype=np.float64),
                    (n_frames, 1))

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
