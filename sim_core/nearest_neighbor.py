"""Nearest neighbour bake: which planet is closest to Earth, day by day.

Truth method: initial states for the Sun and the eight planets come from
the NASA JPL DE421 ephemeris at the spec epoch. The system is integrated
with the repo N-body integrator on a daily grid across the whole film
span (at least 20 simulated years). For each simulated day the bake
records the Earth distance of every planet, which planet is nearest to
Earth, the running day-share percentages, and the mean Earth distances.
Frame-level arrays are sampled from the same integration at the exact
frame timestamps, so every on-screen counter traces to sim_truth.

Display mapping: heliocentric AU positions are mapped to scene units
with the declared solar_system_log_v1 scale map. The Sun sits at the
origin. Background stars come from the HYG v4.4 slice, placed on a far
sphere by their true ICRS directions.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from sim_core.catalogues import HYGCatalogue, JPLEphemeris
from sim_core.constants import DAYS_PER_JULIAN_YR, PLANET_MASSES_MSUN
from sim_core.helical import PLANET_ORDER
from sim_core.integrators import integrate_nbody_at_times
from sim_core.milkyway import (
    CameraAnchorInterpolator,
    build_frame_manifest,
    load_hyg_slice,
    write_frame_manifest,
)
from sim_core.scale_maps import apply_scale_map

BG_SPHERE_RADIUS_UNITS = 420.0
CLOCK_TEXT_FMT = "+{:.1f} YR"


def _rate_label(rate_yr_per_sec: float) -> str:
    """State the live clock rate in plain words from the true rate."""
    months = int(round(float(rate_yr_per_sec) * 12.0))
    if months == 12:
        return "1 SEC = 1 YEAR"
    if months > 0 and 12 % months == 0:
        return f"1 SEC = {months} MONTHS"
    years = float(rate_yr_per_sec)
    if years >= 1.0:
        return f"1 SEC = {years:,.1f} YEARS"
    return f"1 SEC = {months} MONTHS"


def nearest_stats(
    earth_rel_au: np.ndarray, planet_names: list[str]
) -> dict[str, Any]:
    """Compute per-day nearest planet, running shares, and mean distances.

    earth_rel_au has shape (n_days, n_planets, 3): positions relative to
    Earth. Earth itself is excluded from the nearest contest.
    """
    rel = np.asarray(earth_rel_au, dtype=np.float64)
    dist = np.linalg.norm(rel, axis=-1)
    earth_idx = planet_names.index("Earth")
    contest = dist.copy()
    contest[:, earth_idx] = np.inf
    nearest_idx = np.argmin(contest, axis=1)
    n_days, n_planets = dist.shape
    one_hot = np.zeros((n_days, n_planets), dtype=np.float64)
    one_hot[np.arange(n_days), nearest_idx] = 1.0
    cum_counts = np.cumsum(one_hot, axis=0)
    totals = cum_counts[-1]
    return {
        "dist_au": dist,
        "nearest_idx": nearest_idx,
        "cum_counts": cum_counts,
        "share_pct_final": 100.0 * totals / float(n_days),
        "mean_dist_au": dist.mean(axis=0),
        "days_nearest": totals.astype(np.int64),
    }


def bake_nearest_neighbor(
    spec: Any,
    out_path: Path,
    resolved_data: Path,
    time_curve: dict[str, Any],
    npz_payload: dict[str, Any],
    summary: dict[str, Any],
) -> None:
    """Fill npz_payload and summary for a nearest_neighbor film."""
    t_yr: np.ndarray = time_curve["t_yr"]
    t_sec: np.ndarray = time_curve["t_sec"]
    planets = [p for p in PLANET_ORDER if p in spec.subjects.planets]
    if len(planets) != len(spec.subjects.planets):
        raise ValueError("nearest_neighbor supports the eight planets only")
    if "Earth" not in planets:
        raise ValueError("nearest_neighbor requires Earth in subjects.planets")

    rel_yr = t_yr - t_yr[0]
    # The daily grid covers the full clock schedule span: the last frame
    # sits one frame step before the schedule end, so add that step back.
    span_yr = float(rel_yr[-1]) + float(time_curve["rate_yr_per_sec"][-1]) / float(
        spec.fps
    )
    total_days = int(round(span_yr * DAYS_PER_JULIAN_YR))
    if total_days < 365:
        raise ValueError("nearest_neighbor span must cover at least one year")
    day_t_yr = np.arange(total_days + 1, dtype=np.float64) / DAYS_PER_JULIAN_YR
    all_t = np.unique(np.concatenate([day_t_yr, rel_yr]))
    day_idx = np.searchsorted(all_t, day_t_yr)
    frame_idx = np.searchsorted(all_t, rel_yr)

    jpl = JPLEphemeris(resolved_data / "de421.bsp")
    try:
        body_names = ["Sun"] + planets
        pos0_list, vel0_list, masses = [], [], []
        for body in body_names:
            p_au, v_au_yr = jpl.state_ssb(body, jd=float(spec.subjects.epoch_jd))
            pos0_list.append(p_au)
            vel0_list.append(v_au_yr)
            canonical = next(k for k in PLANET_MASSES_MSUN if k.lower() == body.lower())
            masses.append(PLANET_MASSES_MSUN[canonical])
    finally:
        jpl.close()

    sim = integrate_nbody_at_times(
        np.stack(pos0_list),
        np.stack(vel0_list),
        np.asarray(masses, dtype=np.float64),
        all_t - all_t[0],
        max_dt_yr=0.5 / DAYS_PER_JULIAN_YR,
        method="yoshida4",
    )
    pos_all = sim["pos"]
    earth_body = 1 + planets.index("Earth")
    rel_all = pos_all - pos_all[:, earth_body : earth_body + 1, :]

    daily_rel = rel_all[day_idx][:, 1:, :]
    stats = nearest_stats(daily_rel, planets)
    cum_counts = stats["cum_counts"]

    day_of_frame = np.clip(
        np.floor(rel_yr * DAYS_PER_JULIAN_YR).astype(np.int64), 0, total_days
    )
    share_frame = (
        100.0 * cum_counts[day_of_frame] / (day_of_frame + 1).astype(np.float64)[:, None]
    )
    nearest_frame = stats["nearest_idx"][day_of_frame]

    helio_frames = pos_all[frame_idx][:, 1:, :] - pos_all[frame_idx][:, 0:1, :]
    scale_params = spec.scale_map.model_dump()
    scheme = scale_params.pop("scheme")
    scene_frames = apply_scale_map(scheme, pos_au=helio_frames, **scale_params)[
        "scene_xyz"
    ]
    daily_helio = pos_all[day_idx][:, 1:, :] - pos_all[day_idx][:, 0:1, :]
    daily_scene = apply_scale_map(scheme, pos_au=daily_helio, **scale_params)[
        "scene_xyz"
    ]
    n_frames = len(t_yr)
    sun_scene = np.zeros((n_frames, 3), dtype=np.float64)

    npz_payload.update(
        {
            "planet_names": np.asarray(planets),
            "planet_helio_au": helio_frames,
            "planet_dist_au": np.linalg.norm(helio_frames, axis=-1),
            "planet_earth_dist_au": np.linalg.norm(rel_all[frame_idx][:, 1:, :], axis=-1),
            "planet_scene_xyz": scene_frames,
            "sun_scene_xyz": sun_scene,
            "nearest_planet_idx": nearest_frame.astype(np.int64),
            "share_pct_frame": share_frame,
            "share_pct_final": stats["share_pct_final"],
            "mean_earth_dist_au": stats["mean_dist_au"],
            "days_nearest": stats["days_nearest"],
            "daily_t_yr": day_t_yr + t_yr[0],
            "daily_earth_dist_au": stats["dist_au"],
            "daily_nearest_idx": stats["nearest_idx"].astype(np.int64),
            "daily_planet_scene_xyz": daily_scene,
            "energy_drift_max": np.asarray(sim["max_energy_drift"], dtype=np.float64),
            "angmom_drift_max": np.asarray(sim["max_angmom_drift"], dtype=np.float64),
        }
    )
    summary["energy_drift_max"] = float(sim["max_energy_drift"])
    summary["angmom_drift_max"] = float(sim["max_angmom_drift"])
    summary["planets"] = body_names
    summary["nearest_stats"] = {
        name: {
            "days_nearest": int(stats["days_nearest"][i]),
            "share_pct": round(float(stats["share_pct_final"][i]), 2),
            "mean_earth_dist_au": round(float(stats["mean_dist_au"][i]), 4),
        }
        for i, name in enumerate(planets)
    }
    summary["nearest_span_days"] = int(total_days + 1)
    summary["credits"].append("Star data: HYG Database (Astronexus), CC BY-SA 4.0.")

    # Background starfield: HYG slice directions on a far sphere.
    hyg = HYGCatalogue(resolved_data / "hyg_v44.csv.gz")
    hyg_slice = load_hyg_slice(hyg, max_dist_ly=2000.0, max_absmag=1.5, max_stars=900)
    bg_pos_pc = hyg_slice["pos_pc"]
    if len(bg_pos_pc) > 0:
        norms = np.linalg.norm(bg_pos_pc, axis=-1, keepdims=True)
        safe = np.where(norms > 0.0, norms, 1.0)
        bg_scene_xyz = (bg_pos_pc / safe) * BG_SPHERE_RADIUS_UNITS
    else:
        bg_scene_xyz = np.zeros((0, 3), dtype=np.float64)
    np.savez_compressed(
        out_path / "bg_stars_hyg.npz",
        hyg_id=hyg_slice["hyg_id"],
        scene_xyz=bg_scene_xyz.astype(np.float32),
        dist_ly=hyg_slice["dist_ly"].astype(np.float32),
        mag=hyg_slice["mag"].astype(np.float32),
        absmag=hyg_slice["absmag"].astype(np.float32),
        ci=hyg_slice["ci"].astype(np.float32),
    )
    summary["bg_stars_count"] = int(len(bg_scene_xyz))

    # Frame manifest with the camera anchored on the Sun at the origin.
    earth_idx = planets.index("Earth")
    anchor_map = {
        "sun": sun_scene,
        "earth": scene_frames[:, earth_idx, :],
    }
    cam_interp = CameraAnchorInterpolator.from_camera_spec(
        spec.camera, width=spec.resolution[0], height=spec.resolution[1]
    )
    camera_poses = cam_interp.evaluate_sequence(t_sec, anchor_map)
    manifest = build_frame_manifest(
        slug=spec.slug,
        template=spec.template,
        mode=spec.mode,
        width=spec.resolution[0],
        height=spec.resolution[1],
        fps=spec.fps,
        duration_sec=spec.duration_sec,
        hook_lines=spec.hook.lines,
        hook_color=spec.hook.color,
        hud_cfg=spec.hud.model_dump(),
        scale_map_cfg=spec.scale_map.model_dump(),
        sun_galactic_cfg=spec.subjects.sun_galactic.model_dump(),
        tracked_stars=[],
        t_sec=t_sec,
        t_yr=t_yr,
        rate_yr_per_sec=time_curve["rate_yr_per_sec"],
        schedule_labels=time_curve["clock_labels"],
        sun_scene_xyz=sun_scene,
        camera_poses=camera_poses,
        galaxy_rotation_sign=1.0,
        omega_gal_rad_per_myr=0.0,
        camera_keyframes=[kf.model_dump() for kf in spec.camera.keyframes],
        camera_settings={
            "dist_interp": spec.camera.dist_interp,
            "sensor_fit": spec.camera.sensor_fit,
            "fov_x_deg": spec.camera.fov_x_deg,
            "lens_mm": float(cam_interp.rig.lens_mm),
            "lens_mm_spec": float(spec.camera.lens_mm),
            "motion_blur": bool(spec.camera.motion_blur),
            "motion_blur_shutter": float(spec.camera.motion_blur_shutter),
            "max_ang_vel_deg_s": float(spec.camera.max_ang_vel_deg_s),
        },
    )
    # Plain-words clock: elapsed years with one decimal, and the live
    # rate stated in months or years per second from the true schedule.
    for idx, frame in enumerate(manifest["frames"]):
        frame["clock_text"] = CLOCK_TEXT_FMT.format(float(t_yr[idx]))
        frame["rate_label"] = _rate_label(float(time_curve["rate_yr_per_sec"][idx]))
    manifest_path = write_frame_manifest(manifest, out_path / "frame_manifest.json")
    summary["frame_manifest_path"] = str(manifest_path)
