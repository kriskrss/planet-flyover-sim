"""Barycenter bake: where the Solar System's balance point sits, day by day.

Truth method: initial states for the Sun and the eight planets come from
the NASA JPL DE421 ephemeris at the spec epoch, given relative to the
Solar System barycenter. The system is integrated with the repo N-body
integrator on a daily grid across the whole film span (at least 60
simulated years, so the Jupiter and Saturn pattern can play out). For
each simulated day the bake computes the barycenter of the nine bodies
from their integrated positions and the standard masses, then measures
the Sun centre's distance from that barycenter in solar radii (IAU
nominal solar radius 695,700 km), whether the barycenter lies outside
the Sun's surface, and the running share of days outside. Frame-level
arrays are sampled from the same integration at the exact frame
timestamps, so every on-screen number traces to sim_truth.

Display mapping: the scene is centred on the barycenter. Scene offsets
are the true barycentric offsets scaled by one declared linear factor
(the spec's linear_v1 scale map, units_per_phys scene units per AU), so
the Sun's disc is drawn at the same scale as its offsets: the Sun's
radius in scene units is its true radius times the same factor. No size
exaggeration is applied to the Sun or to the offsets.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from sim_core.catalogues import HYGCatalogue, JPLEphemeris
from sim_core.constants import AU_TO_KM, DAYS_PER_JULIAN_YR, PLANET_MASSES_MSUN
from sim_core.helical import PLANET_ORDER
from sim_core.integrators import integrate_nbody_at_times
from sim_core.milkyway import (
    CameraAnchorInterpolator,
    build_frame_manifest,
    load_hyg_slice,
    write_frame_manifest,
)

SUN_RADIUS_KM = 695700.0
RADII_PER_AU = AU_TO_KM / SUN_RADIUS_KM
BG_SPHERE_RADIUS_UNITS = 420.0
CLOCK_TEXT_FMT = "+{:.1f} YR"
MIN_SPAN_YEARS = 60.0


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


def barycenter_stats(
    pos_au: np.ndarray, masses: np.ndarray
) -> dict[str, Any]:
    """Compute the barycenter and the Sun's distance from it, per sample.

    pos_au has shape (n_samples, n_bodies, 3) in AU, in any inertial
    frame. Body index 0 must be the Sun. masses are in solar masses.
    Returns the barycenter position, the Sun centre offset from it, the
    distance in AU and in solar radii, the outside-the-Sun flag per
    sample (distance greater than 1.0 solar radii), the running share
    of samples outside in percent, and span summary values.
    """
    pos = np.asarray(pos_au, dtype=np.float64)
    m = np.asarray(masses, dtype=np.float64)
    if pos.ndim != 3 or pos.shape[1] != len(m) or pos.shape[2] != 3:
        raise ValueError("pos_au must have shape (n_samples, n_bodies, 3) matching masses")
    if len(pos) == 0:
        raise ValueError("pos_au must hold at least one sample")
    total_mass = float(m.sum())
    bary = np.einsum("b,nbc->nc", m, pos) / total_mass
    sun_offset = pos[:, 0, :] - bary
    dist_au = np.linalg.norm(sun_offset, axis=-1)
    dist_radii = dist_au * RADII_PER_AU
    outside = dist_radii > 1.0
    cum_outside = np.cumsum(outside.astype(np.int64))
    sample_no = np.arange(1, len(pos) + 1, dtype=np.float64)
    share_running = 100.0 * cum_outside / sample_no
    return {
        "barycenter_au": bary,
        "sun_offset_au": sun_offset,
        "dist_au": dist_au,
        "dist_radii": dist_radii,
        "outside": outside,
        "cum_outside": cum_outside,
        "share_outside_running_pct": share_running,
        "days_outside": int(cum_outside[-1]),
        "share_outside_final_pct": float(share_running[-1]),
        "max_dist_radii": float(dist_radii.max()),
        "max_index": int(np.argmax(dist_radii)),
        "mean_dist_radii": float(dist_radii.mean()),
        "min_dist_radii": float(dist_radii.min()),
    }


def bake_barycenter(
    spec: Any,
    out_path: Path,
    resolved_data: Path,
    time_curve: dict[str, Any],
    npz_payload: dict[str, Any],
    summary: dict[str, Any],
) -> None:
    """Fill npz_payload and summary for a barycenter film."""
    t_yr: np.ndarray = time_curve["t_yr"]
    t_sec: np.ndarray = time_curve["t_sec"]
    planets = [p for p in PLANET_ORDER if p in spec.subjects.planets]
    if len(planets) != len(PLANET_ORDER) or len(planets) != len(spec.subjects.planets):
        raise ValueError("barycenter requires all eight planets in subjects.planets")

    rel_yr = t_yr - t_yr[0]
    # The daily grid covers the full clock schedule span: the last frame
    # sits one frame step before the schedule end, so add that step back.
    span_yr = float(rel_yr[-1]) + float(time_curve["rate_yr_per_sec"][-1]) / float(
        spec.fps
    )
    if span_yr < MIN_SPAN_YEARS:
        raise ValueError(
            f"barycenter span must cover at least {MIN_SPAN_YEARS:.0f} years, got {span_yr:.2f}"
        )
    total_days = int(round(span_yr * DAYS_PER_JULIAN_YR))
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
    masses_arr = np.asarray(masses, dtype=np.float64)

    sim = integrate_nbody_at_times(
        np.stack(pos0_list),
        np.stack(vel0_list),
        masses_arr,
        all_t - all_t[0],
        max_dt_yr=0.5 / DAYS_PER_JULIAN_YR,
        method="yoshida4",
    )
    pos_all = sim["pos"]

    daily_pos = pos_all[day_idx]
    stats = barycenter_stats(daily_pos, masses_arr)

    day_of_frame = np.clip(
        np.floor(rel_yr * DAYS_PER_JULIAN_YR).astype(np.int64), 0, total_days
    )
    frame_pos = pos_all[frame_idx]
    frame_stats = barycenter_stats(frame_pos, masses_arr)

    units_per_phys = float(spec.scale_map.units_per_phys)
    # Scene positions are barycentric: subtract the barycenter computed
    # at the same timestamps, directly from the integrated positions.
    total_mass = float(masses_arr.sum())
    bary_all = np.einsum("b,nbc->nc", masses_arr, pos_all) / total_mass
    scene_all = (pos_all - bary_all[:, None, :]) * units_per_phys
    daily_scene = scene_all[day_idx]
    frame_scene = scene_all[frame_idx]
    sun_scene = frame_scene[:, 0, :]
    daily_sun_scene = daily_scene[:, 0, :]

    sun_radius_au = SUN_RADIUS_KM / AU_TO_KM
    sun_radius_units = sun_radius_au * units_per_phys

    npz_payload.update(
        {
            "planet_names": np.asarray(body_names),
            "body_masses_msun": masses_arr,
            "planet_bary_au": frame_pos - frame_stats["barycenter_au"][:, None, :],
            "planet_scene_xyz": frame_scene,
            "sun_scene_xyz": sun_scene,
            "barycenter_dist_radii": frame_stats["dist_radii"],
            "barycenter_outside": frame_stats["outside"],
            "share_outside_pct_frame": stats["share_outside_running_pct"][day_of_frame],
            "frame_day_index": day_of_frame.astype(np.int64),
            "daily_t_yr": day_t_yr + t_yr[0],
            "daily_dist_radii": stats["dist_radii"],
            "daily_outside": stats["outside"],
            "daily_share_outside_pct": stats["share_outside_running_pct"],
            "daily_sun_scene_xyz": daily_sun_scene,
            "sun_radius_units": np.asarray(sun_radius_units, dtype=np.float64),
            "units_per_solar_radius": np.asarray(
                sun_radius_units, dtype=np.float64
            ),
            "energy_drift_max": np.asarray(sim["max_energy_drift"], dtype=np.float64),
            "angmom_drift_max": np.asarray(sim["max_angmom_drift"], dtype=np.float64),
        }
    )
    summary["energy_drift_max"] = float(sim["max_energy_drift"])
    summary["angmom_drift_max"] = float(sim["max_angmom_drift"])
    summary["planets"] = body_names
    summary["barycenter_stats"] = {
        "span_days": int(total_days + 1),
        "span_years": round(float(span_yr), 2),
        "days_outside": int(stats["days_outside"]),
        "days_inside": int((total_days + 1) - stats["days_outside"]),
        "share_outside_pct": round(float(stats["share_outside_final_pct"]), 2),
        "max_dist_radii": round(float(stats["max_dist_radii"]), 4),
        "max_dist_year": round(float(day_t_yr[stats["max_index"]]), 2),
        "mean_dist_radii": round(float(stats["mean_dist_radii"]), 4),
        "min_dist_radii": round(float(stats["min_dist_radii"]), 4),
        "sun_radius_km": SUN_RADIUS_KM,
        "units_per_solar_radius": round(float(sun_radius_units), 4),
    }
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

    # Frame manifest with the camera anchored on the barycenter, which
    # sits at the scene origin for the whole film.
    n_frames = len(t_yr)
    anchor_map = {
        "barycenter": np.zeros((n_frames, 3), dtype=np.float64),
        "sun": sun_scene,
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
    # rate stated in years per second from the true schedule.
    for idx, frame in enumerate(manifest["frames"]):
        frame["clock_text"] = CLOCK_TEXT_FMT.format(float(t_yr[idx]))
        frame["rate_label"] = _rate_label(float(time_curve["rate_yr_per_sec"][idx]))
    manifest_path = write_frame_manifest(manifest, out_path / "frame_manifest.json")
    summary["frame_manifest_path"] = str(manifest_path)
