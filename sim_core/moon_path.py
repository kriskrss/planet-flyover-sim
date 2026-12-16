"""Moon path bake: the Moon's true path around the Sun, sampled every 6 hours.

Truth method: initial states for the Sun, Earth and Moon come from the
NASA JPL DE421 ephemeris at the spec epoch, given relative to the Solar
System barycenter. The three bodies are integrated with the repo
N-body integrator on a 6-hour grid across the whole film span (at
least 3 simulated years; the Moon circles the Earth about 13 times a
year, so daily sampling would alias its path). From the baked
heliocentric samples the bake measures the path directly:

- Loops. A loop is a local curl: the path bending back on itself
  within one wave (one Moon orbit of the Earth). It is counted two
  ways and the counts are added. A proper self-intersection between
  two path segments from the same wave (sampled within 30 days of
  each other) counts once. A sample step in which the Moon's
  heliocentric longitude runs backwards also counts once, because a
  path that moves back against its own travel direction has begun
  to curl into a loop. For the true path both counts are zero.
  Crossings between segments more than 30 days apart are not loops:
  the path re-traces almost the same ring each year with the wave
  phase shifted, so later years cross earlier years' rings. The
  bake counts those separately and SCRIPT.md discloses the count.
- Sunward curvature. At every interior sample the discrete second
  difference of the heliocentric position (the sampled acceleration)
  must keep a positive component toward the Sun. A sample whose path
  bends away from the Sun is counted as an outward bend. For the true
  path the count is zero, because the Sun's pull on the Moon is
  stronger than the Earth's pull at every point of the orbit.
- Waves. Completed revolutions of the Moon around the Earth, counted
  from the unwrapped geocentric longitude.
- Pull ratio. At each sample, (G M_sun / d_sun^2) / (G M_earth /
  d_earth^2), from the baked distances and the standard masses. The
  bake reports the mean over the span.

Display mapping: heliocentric positions use the spec's linear_v1
factor (units_per_phys scene units per AU), centred on the Sun. The
Moon's offset from the Earth is multiplied by one extra declared
factor (moon_offset_exaggeration in the spec's scale map) so the
Earth-Moon pair reads at phone size in the close phase. The factor
stays far below the value at which the drawn path could begin to
loop (about 29 for this geometry), so the drawn path keeps the true
shape: waves, no loops, always curving toward the Sun. Disc sizes
are set for visibility in the template and disclosed in SCRIPT.md.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from sim_core.catalogues import HYGCatalogue, JPLEphemeris
from sim_core.constants import AU_TO_KM, DAYS_PER_JULIAN_YR, PLANET_MASSES_MSUN
from sim_core.integrators import integrate_nbody_at_times
from sim_core.milkyway import (
    CameraAnchorInterpolator,
    build_frame_manifest,
    load_hyg_slice,
    write_frame_manifest,
)

BODY_ORDER = ["Sun", "Earth", "Moon"]
DENSE_STEP_DAYS = 0.25
WAVE_WINDOW_DAYS = 30.0
MAX_DT_DAYS = 0.0625
MIN_SPAN_YEARS = 3.0
BG_SPHERE_RADIUS_UNITS = 420.0
CLOCK_TEXT_FMT = "+{:.1f} YR"
TWO_PI = 2.0 * np.pi


def _rate_label(rate_yr_per_sec: float) -> str:
    """State the live clock rate in plain words from the true rate."""
    rate = float(rate_yr_per_sec)
    if rate <= 0.0:
        return "REAL TIME"
    days = rate * DAYS_PER_JULIAN_YR
    if days < 50.0:
        return f"1 SEC = {days:.1f} DAYS"
    months = rate * 12.0
    if months < 18.0:
        return f"1 SEC = {months:.1f} MONTHS"
    return f"1 SEC = {rate:.1f} YEARS"


def count_path_self_intersections(
    xy: np.ndarray, max_separation: int | None = None
) -> int:
    """Count proper crossings between non-adjacent segments of a 2D polyline.

    Segments i and j (j > i + 1) cross properly when each segment's
    endpoints lie on strictly opposite sides of the line through the
    other segment. Vertex touches and collinear overlaps do not count.
    When max_separation is given, only pairs at most that many
    segments apart are considered, which restricts the count to
    crossings within one local stretch of the path.
    """
    pts = np.asarray(xy, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 4:
        return 0
    a = pts[:-1]
    b = pts[1:]
    n_seg = len(a)

    def orient(p: np.ndarray, q: np.ndarray, r: np.ndarray) -> np.ndarray:
        return (q[..., 0] - p[..., 0]) * (r[..., 1] - p[..., 1]) - (
            q[..., 1] - p[..., 1]
        ) * (r[..., 0] - p[..., 0])

    total = 0
    block = 256
    jj = np.arange(n_seg)[None, :]
    for i0 in range(0, n_seg, block):
        i1 = min(n_seg, i0 + block)
        a_blk = a[i0:i1, None, :]
        b_blk = b[i0:i1, None, :]
        c_all = a[None, :, :]
        d_all = b[None, :, :]
        o1 = orient(a_blk, b_blk, c_all)
        o2 = orient(a_blk, b_blk, d_all)
        o3 = orient(c_all, d_all, a_blk)
        o4 = orient(c_all, d_all, b_blk)
        cross = (o1 * o2 < 0.0) & (o3 * o4 < 0.0)
        ii = np.arange(i0, i1)[:, None]
        mask = jj > ii + 1
        if max_separation is not None:
            mask &= (jj - ii) <= int(max_separation)
        cross &= mask
        total += int(np.count_nonzero(cross))
    return total


def moon_path_stats(
    moon_helio_au: np.ndarray,
    earth_helio_au: np.ndarray,
    sun_helio_au: np.ndarray,
    mass_sun_msun: float,
    mass_earth_msun: float,
    sample_step_days: float = DENSE_STEP_DAYS,
) -> dict[str, Any]:
    """Measure loops, sunward curvature, waves and pull ratio from baked samples.

    All positions are heliocentric-frame arrays of shape (N, 3) sampled
    at a uniform cadence (the Sun's own heliocentric position is the
    zero array when the frame is centred on the Sun). A loop is a
    local curl within one wave: a heliocentric longitude reversal, or
    a self-intersection between segments sampled within one wave
    window (WAVE_WINDOW_DAYS, just over one Moon orbit of the Earth).
    Crossings across the full span are reported separately as
    self_intersections_full_span: later years re-trace almost the
    same ring with the wave phase shifted and cross earlier rings,
    which is a revisit, not a loop.
    """
    moon = np.asarray(moon_helio_au, dtype=np.float64)
    earth = np.asarray(earth_helio_au, dtype=np.float64)
    sun = np.asarray(sun_helio_au, dtype=np.float64)
    rel_sun = moon - sun
    rel_earth = moon - earth

    # Heliocentric longitude must never run backwards on a loop-free path.
    lon = np.unwrap(np.arctan2(rel_sun[:, 1], rel_sun[:, 0]))
    longitude_reversals = int(np.count_nonzero(np.diff(lon) < 0.0))

    # Sunward curvature: the sampled acceleration must keep a positive
    # component toward the Sun at every interior sample.
    accel = rel_sun[2:] - 2.0 * rel_sun[1:-1] + rel_sun[:-2]
    to_sun = -rel_sun[1:-1]
    to_sun_norm = np.linalg.norm(to_sun, axis=1)
    safe_norm = np.where(to_sun_norm > 0.0, to_sun_norm, 1.0)
    sunward_component = np.einsum("ij,ij->i", accel, to_sun) / safe_norm
    outward_bend_count = int(np.count_nonzero(sunward_component <= 0.0))
    min_sunward = float(np.min(sunward_component)) if len(sunward_component) else 0.0

    wave_window = int(round(WAVE_WINDOW_DAYS / float(sample_step_days)))
    self_intersections = count_path_self_intersections(
        rel_sun[:, :2], max_separation=wave_window
    )
    self_intersections_full = count_path_self_intersections(rel_sun[:, :2])
    loops_found = int(self_intersections + longitude_reversals)

    # Waves: completed revolutions of the Moon around the Earth.
    glon = np.unwrap(np.arctan2(rel_earth[:, 1], rel_earth[:, 0]))
    waves_cum = np.floor((glon - glon[0]) / TWO_PI).astype(np.int64)
    waves_total = int(waves_cum[-1]) if len(waves_cum) else 0

    # Pull ratio from the baked distances and the standard masses.
    d_sun = np.linalg.norm(rel_sun, axis=1)
    d_earth = np.linalg.norm(rel_earth, axis=1)
    pull_ratio = (float(mass_sun_msun) / d_sun**2) / (float(mass_earth_msun) / d_earth**2)

    return {
        "loops_found": loops_found,
        "self_intersections": int(self_intersections),
        "self_intersections_full_span": int(self_intersections_full),
        "longitude_reversals": longitude_reversals,
        "outward_bend_count": outward_bend_count,
        "min_sunward_d2_au": min_sunward,
        "waves_cum": waves_cum,
        "waves_total": waves_total,
        "pull_ratio": pull_ratio,
        "pull_ratio_mean": float(np.mean(pull_ratio)),
        "pull_ratio_min": float(np.min(pull_ratio)),
        "pull_ratio_max": float(np.max(pull_ratio)),
    }


def bake_moon_path(
    spec: Any,
    out_path: Path,
    resolved_data: Path,
    time_curve: dict[str, Any],
    npz_payload: dict[str, Any],
    summary: dict[str, Any],
) -> None:
    """Fill npz_payload and summary for a moon_path film."""
    t_yr: np.ndarray = time_curve["t_yr"]
    t_sec: np.ndarray = time_curve["t_sec"]
    rel_yr = t_yr - t_yr[0]
    # The dense grid covers the full clock schedule span: the last
    # frame sits one frame step before the schedule end, so add it back.
    span_yr = float(rel_yr[-1]) + float(time_curve["rate_yr_per_sec"][-1]) / float(
        spec.fps
    )
    if span_yr < MIN_SPAN_YEARS - 1e-9:
        raise ValueError(
            f"moon_path span must cover at least {MIN_SPAN_YEARS:.0f} years, "
            f"got {span_yr:.3f}"
        )

    n_dense = int(np.ceil(span_yr * DAYS_PER_JULIAN_YR / DENSE_STEP_DAYS)) + 1
    dense_t = np.arange(n_dense, dtype=np.float64) * (DENSE_STEP_DAYS / DAYS_PER_JULIAN_YR)
    all_t = np.unique(np.concatenate([dense_t, rel_yr]))
    dense_idx = np.searchsorted(all_t, dense_t)
    frame_idx = np.searchsorted(all_t, rel_yr)

    jpl = JPLEphemeris(resolved_data / "de421.bsp")
    try:
        pos0_list, vel0_list, masses = [], [], []
        for body in BODY_ORDER:
            p_au, v_au_yr = jpl.state_ssb(body, jd=float(spec.subjects.epoch_jd))
            pos0_list.append(p_au)
            vel0_list.append(v_au_yr)
            canonical = next(k for k in PLANET_MASSES_MSUN if k.lower() == body.lower())
            masses.append(PLANET_MASSES_MSUN[canonical])
    finally:
        jpl.close()
    masses_arr = np.asarray(masses, dtype=np.float64)
    mass_sun = float(masses_arr[0])
    mass_earth = float(masses_arr[1])

    sim = integrate_nbody_at_times(
        np.stack(pos0_list),
        np.stack(vel0_list),
        masses_arr,
        all_t - all_t[0],
        max_dt_yr=MAX_DT_DAYS / DAYS_PER_JULIAN_YR,
        method="yoshida4",
    )
    pos_all = sim["pos"]
    sun_all = pos_all[:, 0, :]
    earth_all = pos_all[:, 1, :]
    moon_all = pos_all[:, 2, :]
    earth_helio_all = earth_all - sun_all
    moon_helio_all = moon_all - sun_all

    dense_moon_helio = moon_helio_all[dense_idx]
    dense_earth_helio = earth_helio_all[dense_idx]
    stats = moon_path_stats(
        dense_moon_helio,
        dense_earth_helio,
        np.zeros_like(dense_moon_helio),
        mass_sun,
        mass_earth,
    )

    # Frame-level readouts sampled from the same dense series, so the
    # on-screen counters always agree with the reported totals.
    frame_idx_in_dense = np.clip(
        np.searchsorted(dense_t, rel_yr, side="right") - 1, 0, len(dense_t) - 1
    )
    n_frames = len(t_yr)
    waves_frame = stats["waves_cum"][frame_idx_in_dense]
    pull_ratio_frame = stats["pull_ratio"][frame_idx_in_dense]
    loops_frame = np.full(n_frames, stats["loops_found"], dtype=np.int64)

    frame_earth_helio = earth_helio_all[frame_idx]
    frame_moon_helio = moon_helio_all[frame_idx]
    frame_moon_rel_earth = moon_all[frame_idx] - earth_all[frame_idx]
    moon_earth_dist_km_frame = np.linalg.norm(frame_moon_rel_earth, axis=1) * AU_TO_KM
    earth_sun_dist_au_frame = np.linalg.norm(frame_earth_helio, axis=1)

    # Scene mapping: linear heliocentric scale, with the Moon's offset
    # from the Earth multiplied by the declared exaggeration factor.
    units_per_phys = float(spec.scale_map.units_per_phys)
    exaggeration = float(getattr(spec.scale_map, "moon_offset_exaggeration", 14.0))
    earth_scene_all = earth_helio_all * units_per_phys
    moon_scene_all = earth_scene_all + (moon_helio_all - earth_helio_all) * (
        units_per_phys * exaggeration
    )
    frame_earth_scene = earth_scene_all[frame_idx]
    frame_moon_scene = moon_scene_all[frame_idx]
    dense_earth_scene = earth_scene_all[dense_idx]
    dense_moon_scene = moon_scene_all[dense_idx]

    npz_payload.update(
        {
            "planet_names": np.asarray(["Earth"]),
            "body_masses_msun": masses_arr,
            "planet_helio_au": frame_earth_helio[:, None, :],
            "planet_scene_xyz": frame_earth_scene[:, None, :],
            "earth_helio_au": frame_earth_helio,
            "moon_helio_au": frame_moon_helio,
            "earth_scene_xyz": frame_earth_scene,
            "moon_scene_xyz": frame_moon_scene,
            "dense_t_yr": dense_t + t_yr[0],
            "dense_earth_scene_xyz": dense_earth_scene,
            "dense_moon_scene_xyz": dense_moon_scene,
            "loops_frame": loops_frame,
            "waves_frame": waves_frame.astype(np.int64),
            "pull_ratio_frame": pull_ratio_frame,
            "loops_found": np.asarray(stats["loops_found"], dtype=np.int64),
            "self_intersections": np.asarray(
                stats["self_intersections"], dtype=np.int64
            ),
            "self_intersections_full_span": np.asarray(
                stats["self_intersections_full_span"], dtype=np.int64
            ),
            "longitude_reversals": np.asarray(
                stats["longitude_reversals"], dtype=np.int64
            ),
            "outward_bend_count": np.asarray(
                stats["outward_bend_count"], dtype=np.int64
            ),
            "waves_total": np.asarray(stats["waves_total"], dtype=np.int64),
            "pull_ratio_mean": np.asarray(stats["pull_ratio_mean"], dtype=np.float64),
            "pull_ratio_min": np.asarray(stats["pull_ratio_min"], dtype=np.float64),
            "pull_ratio_max": np.asarray(stats["pull_ratio_max"], dtype=np.float64),
            "moon_earth_dist_km_frame": moon_earth_dist_km_frame,
            "earth_sun_dist_au_frame": earth_sun_dist_au_frame,
            "moon_offset_exaggeration": np.asarray(exaggeration, dtype=np.float64),
            "units_per_au": np.asarray(units_per_phys, dtype=np.float64),
            "energy_drift_max": np.asarray(sim["max_energy_drift"], dtype=np.float64),
            "angmom_drift_max": np.asarray(sim["max_angmom_drift"], dtype=np.float64),
        }
    )
    summary["energy_drift_max"] = float(sim["max_energy_drift"])
    summary["angmom_drift_max"] = float(sim["max_angmom_drift"])
    summary["planets"] = ["Earth"]
    summary["moon_path_stats"] = {
        "span_years": round(float(span_yr), 4),
        "dense_samples": int(len(dense_t)),
        "dense_step_days": DENSE_STEP_DAYS,
        "loops_found": int(stats["loops_found"]),
        "self_intersections": int(stats["self_intersections"]),
        "self_intersections_full_span": int(stats["self_intersections_full_span"]),
        "longitude_reversals": int(stats["longitude_reversals"]),
        "outward_bend_count": int(stats["outward_bend_count"]),
        "min_sunward_d2_au": float(stats["min_sunward_d2_au"]),
        "waves_total": int(stats["waves_total"]),
        "pull_ratio_mean": round(float(stats["pull_ratio_mean"]), 4),
        "pull_ratio_min": round(float(stats["pull_ratio_min"]), 4),
        "pull_ratio_max": round(float(stats["pull_ratio_max"]), 4),
        "moon_offset_exaggeration": float(exaggeration),
        "units_per_au": float(units_per_phys),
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

    # Frame manifest: the camera opens anchored on the Earth and pulls
    # back to a Sun-centred wide shot, per the spec keyframes.
    anchor_map = {
        "earth": frame_earth_scene,
        "sun": np.zeros((n_frames, 3), dtype=np.float64),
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
        sun_scene_xyz=np.zeros((n_frames, 3), dtype=np.float64),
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
    # rate stated in days or months per second from the true schedule.
    for idx, frame in enumerate(manifest["frames"]):
        frame["clock_text"] = CLOCK_TEXT_FMT.format(float(t_yr[idx]))
        frame["rate_label"] = _rate_label(float(time_curve["rate_yr_per_sec"][idx]))
    manifest_path = write_frame_manifest(manifest, out_path / "frame_manifest.json")
    summary["frame_manifest_path"] = str(manifest_path)
