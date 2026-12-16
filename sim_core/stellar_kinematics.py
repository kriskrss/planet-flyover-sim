"""The Star That Replaces Proxima Centauri bake: five nearby stars on straight lines.

Truth method: present positions and 3D space velocities for Proxima
Centauri, Alpha Centauri AB, Barnard's Star, Ross 248 and Gliese 445
come from the HYG Database v4.4 (Gaia DR3 rows in the repo cache).
Each star advances on a straight line from its present position at
its measured velocity for 60,000 years at one constant clock rate
of 2,000 years per second. The Sun sits at the origin. The bake
measures, from those trajectories rather than the brief: every
star's distance today, its closest approach and the year of it, and
the year each star first becomes the nearest star to the Sun.

The straight-line model is the declared approximation, stated in
SCRIPT.md: over 60,000 years the pull of the Galaxy and Proxima's
slow orbit around Alpha Centauri bend the true paths a little, and
the film does not model that bend. There is no integrator here, so
there is no energy or angular-momentum drift to measure: the bake
records both drifts as 0.0 (analytic straight-line states) and
enforces hard checks on the quantities the film actually prints,
the closest-approach distances, the overtake years and the
distances today, following the sim 13 precedent.

Display mapping (declared): one linear factor, 1 scene unit per
1 light-year, the Sun at the origin. Star marker sizes are scaled
for visibility and disclosed in SCRIPT.md; every printed number is
the true value from this bake. The Alpha Centauri pair is drawn as
one marker at the HYG Rigil Kentaurus position and velocity: the
two stars sit far closer together than the film can show.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from sim_core.catalogues import HYGCatalogue
from sim_core.constants import DAYS_PER_JULIAN_YR, PC_TO_LY
from sim_core.milkyway import (
    CameraAnchorInterpolator,
    build_frame_manifest,
    load_hyg_slice,
    write_frame_manifest,
)

# 1 km/s in parsecs per year (3.15576e7 s/yr / 3.085677581e13 km/pc).
KM_S_TO_PC_YR = 1.022712165e-6
# Dense grid for the encounter measurements: one point per year.
DENSE_YEARS = 60000
TRAIL_POINTS = 601
BG_SPHERE_RADIUS_UNITS = 420.0
# Presence safety: a hero stays featured only while its disc is at
# least 6 px with a 5 percent margin (B0 diameter formula:
# d_px = 3200 * radius_units / z_cam at 1080 px width).
PRESENCE_MARGIN = 0.95

# Hard-check windows: the measured value must fall inside each
# window, or the bake fails. Windows are wide enough for catalogue
# rounding and narrow enough to catch a wrong star, a wrong sign,
# or a broken velocity conversion.
DIST_NOW_WINDOWS_LY = {
    "Proxima Centauri": (4.08, 4.38),
    "Alpha Centauri AB": (4.17, 4.47),
    "Barnard's Star": (5.80, 6.10),
    "Ross 248": (10.08, 10.58),
    "Gliese 445": (17.20, 17.70),
}
MIN_DIST_WINDOWS_LY = {
    "Proxima Centauri": (3.30, 3.70),
    "Alpha Centauri AB": (2.72, 3.02),
    "Barnard's Star": (3.46, 3.86),
    "Ross 248": (2.92, 3.22),
    "Gliese 445": (3.28, 3.58),
}
MIN_YEAR_WINDOWS_YR = {
    "Proxima Centauri": (23300.0, 26400.0),
    "Alpha Centauri AB": (26100.0, 29100.0),
    "Barnard's Star": (8500.0, 11500.0),
    "Ross 248": (34900.0, 37900.0),
    "Gliese 445": (43300.0, 46400.0),
}
FIRST_NEAREST_WINDOWS_YR = {
    "Alpha Centauri AB": (1000.0, 5000.0),
    "Ross 248": (35000.0, 39000.0),
    "Gliese 445": (42000.0, 46000.0),
}


def _rate_label(years_per_sec: float) -> str:
    """State the live clock rate in plain words from the true rate."""
    return f"1 SEC = {float(years_per_sec):,.0f} YEARS"


def _tan_half_fov(camera_spec: Any) -> float:
    """tan(fov_x / 2) for the spec's portrait camera (Fix 5).

    Portrait specs authored at lens 30 mm resolve to an effective
    53.333 mm on the 36 mm sensor, so tan(fov_x / 2) = 18 / 53.333.
    An explicit fov_x_deg or lens_mm in the spec wins instead.
    """
    fov_x = getattr(camera_spec, "fov_x_deg", None)
    if fov_x is not None:
        return math.tan(math.radians(float(fov_x)) * 0.5)
    lens = float(getattr(camera_spec, "lens_mm", 30.0))
    explicit = "lens_mm" in getattr(camera_spec, "model_fields_set", set())
    width = 1080
    height = 1920
    if not explicit and str(getattr(camera_spec, "sensor_fit", "HORIZONTAL")).upper() == "HORIZONTAL" and height > width:
        lens = lens * height / width
    return 18.0 / lens


def _parabolic_minimum(t_grid: np.ndarray, d_grid: np.ndarray) -> tuple[float, float]:
    """Refine a sampled minimum with a parabola through its neighbours.

    Returns (t_min, d_min). Falls back to the grid minimum at the
    edges, where no parabola is defined.
    """
    i = int(np.argmin(d_grid))
    if i == 0 or i == len(d_grid) - 1:
        return float(t_grid[i]), float(d_grid[i])
    y0, y1, y2 = float(d_grid[i - 1]), float(d_grid[i]), float(d_grid[i + 1])
    denom = y0 - 2.0 * y1 + y2
    if denom <= 0.0:
        return float(t_grid[i]), y1
    offset = 0.5 * (y0 - y2) / denom
    offset = max(-1.0, min(1.0, offset))
    t_min = float(t_grid[i]) + offset * float(t_grid[1] - t_grid[0])
    d_min = y1 - 0.25 * (y0 - y2) * offset
    return t_min, d_min


def bake_stellar_kinematics(
    spec: Any,
    out_path: Path,
    resolved_data: Path,
    time_curve: dict[str, Any],
    npz_payload: dict[str, Any],
    summary: dict[str, Any],
) -> None:
    """Fill npz_payload and summary for a stellar_kinematics film."""
    cfg = spec.subjects.stellar_kinematics
    if cfg is None:
        raise ValueError("stellar_kinematics films must declare subjects.stellar_kinematics")
    query_names = [str(n) for n in cfg.stars]
    display_names = [str(n) for n in cfg.display_names]
    if len(query_names) != len(display_names):
        raise ValueError(
            f"stars ({len(query_names)}) and display_names ({len(display_names)}) "
            "must list the same stars in the same order"
        )
    n_stars = len(query_names)
    years_per_sec = float(cfg.clock_years_per_sec)
    sun_radius = float(cfg.sun_radius_units)
    alpha_radius = float(cfg.alpha_radius_units)
    star_radius = float(cfg.star_radius_units)
    if abs(float(spec.scale_map.units_per_phys) - 1.0) > 1e-12:
        raise ValueError(
            f"scale_map.units_per_phys {spec.scale_map.units_per_phys} is not 1 unit per "
            "1 light-year (1.0); the star distances are in light-years"
        )

    t_yr: np.ndarray = time_curve["t_yr"]
    t_sec: np.ndarray = time_curve["t_sec"]
    n_frames = len(t_yr)
    span_years = float(t_yr[-1] - t_yr[0]) + float(time_curve["rate_yr_per_sec"][-1]) / float(spec.fps)
    if abs(span_years - spec.duration_sec * years_per_sec) > 5.0:
        raise ValueError(
            f"clock span {span_years:.1f} years is not {spec.duration_sec * years_per_sec:.0f} years "
            f"at {years_per_sec:.0f} years/sec; fix the spec clock rate"
        )
    elapsed_years_frame = t_yr - t_yr[0]

    # --- Resolve the five stars from the pinned HYG / Gaia DR3 cache. ---
    hyg = HYGCatalogue(resolved_data / "hyg_v44.csv.gz")
    pos0_pc = np.zeros((n_stars, 3), dtype=np.float64)
    vel_kms = np.zeros((n_stars, 3), dtype=np.float64)
    hyg_ids: list[int] = []
    for idx, query in enumerate(query_names):
        rec = hyg.get_star(query, source="gaia_dr3")
        if not rec.has_complete_kinematics:
            raise ValueError(f"'{query}' (HYG {rec.hyg_id}) has incomplete/NaN 6D kinematics")
        pos = np.asarray(rec.helio_pos_pc, dtype=np.float64)
        vel = np.asarray(rec.helio_vel_kms, dtype=np.float64)
        if not (np.all(np.isfinite(pos)) and np.all(np.isfinite(vel))):
            raise ValueError(f"'{query}' (HYG {rec.hyg_id}) has non-finite position or velocity")
        pos0_pc[idx] = pos
        vel_kms[idx] = vel
        hyg_ids.append(int(rec.hyg_id))
    pos0_ly = pos0_pc * PC_TO_LY
    vel_ly_per_yr = vel_kms * KM_S_TO_PC_YR * PC_TO_LY
    speed_kms = np.linalg.norm(vel_kms, axis=1)
    dist_now_ly = np.linalg.norm(pos0_ly, axis=1)

    # --- Dense trajectories: one point per year over the whole span. ---
    t_dense = np.linspace(0.0, float(DENSE_YEARS), DENSE_YEARS + 1)
    pos_dense_ly = pos0_ly[None, :, :] + t_dense[:, None, None] * vel_ly_per_yr[None, :, :]
    dist_dense_ly = np.linalg.norm(pos_dense_ly, axis=2)
    nearest_dense = np.argmin(dist_dense_ly, axis=1)

    # --- Encounters and overtake years, measured from the dense grid. ---
    min_dist_ly = np.zeros(n_stars, dtype=np.float64)
    min_year = np.zeros(n_stars, dtype=np.float64)
    for idx in range(n_stars):
        min_year[idx], min_dist_ly[idx] = _parabolic_minimum(t_dense, dist_dense_ly[:, idx])
    first_nearest_year: list[float | None] = []
    for idx in range(n_stars):
        hits = np.where(nearest_dense == idx)[0]
        first_nearest_year.append(float(t_dense[hits[0]]) if len(hits) > 0 else None)
    # The full nearest-star sequence: (year the lead changes, new leader).
    nearest_sequence: list[tuple[float, str]] = [(0.0, display_names[int(nearest_dense[0])])]
    for k in range(1, len(t_dense)):
        if nearest_dense[k] != nearest_dense[k - 1]:
            nearest_sequence.append((float(t_dense[k]), display_names[int(nearest_dense[k])]))

    # --- Hard checks on the quantities the film prints. ---
    for idx, name in enumerate(display_names):
        lo, hi = DIST_NOW_WINDOWS_LY[name]
        if not (lo <= float(dist_now_ly[idx]) <= hi):
            raise ValueError(
                f"{name} distance today {float(dist_now_ly[idx]):.2f} ly is outside "
                f"{lo}-{hi} ly; check the catalogue row"
            )
        lo, hi = MIN_DIST_WINDOWS_LY[name]
        if not (lo <= float(min_dist_ly[idx]) <= hi):
            raise ValueError(
                f"{name} closest approach {float(min_dist_ly[idx]):.2f} ly is outside "
                f"{lo}-{hi} ly; check the velocity conversion"
            )
        lo, hi = MIN_YEAR_WINDOWS_YR[name]
        if not (lo <= float(min_year[idx]) <= hi):
            raise ValueError(
                f"{name} closest approach year {float(min_year[idx]):,.0f} is outside "
                f"{lo:,.0f}-{hi:,.0f}; check the velocity conversion"
            )
    for name, (lo, hi) in FIRST_NEAREST_WINDOWS_YR.items():
        idx = display_names.index(name)
        first = first_nearest_year[idx]
        if first is None:
            raise ValueError(f"{name} never becomes the nearest star; check the trajectories")
        if not (lo <= first <= hi):
            raise ValueError(
                f"{name} first becomes nearest in +{first:,.0f} years, outside "
                f"+{lo:,.0f}-+{hi:,.0f}; check the trajectories"
            )
    if int(nearest_dense[0]) != display_names.index("Proxima Centauri"):
        raise ValueError(
            f"nearest star at t=0 is {display_names[int(nearest_dense[0])]}, not Proxima Centauri"
        )
    barnard_idx = display_names.index("Barnard's Star")
    if first_nearest_year[barnard_idx] is not None:
        raise ValueError("Barnard's Star becomes the nearest star, but the film states it never does")

    # --- Frame states at the exact frame timestamps. ---
    star_scene = pos0_ly[None, :, :] + elapsed_years_frame[:, None, None] * vel_ly_per_yr[None, :, :]
    dist_frame = np.linalg.norm(star_scene, axis=2)
    nearest_frame = np.argmin(dist_frame, axis=1).astype(np.int64)
    nearest_dist_frame = np.take_along_axis(
        dist_frame, nearest_frame[:, None], axis=1
    )[:, 0]
    order_frame = np.argsort(dist_frame, axis=1)
    second_idx_frame = order_frame[:, 1].astype(np.int64)
    second_dist_frame = np.take_along_axis(
        dist_frame, second_idx_frame[:, None], axis=1
    )[:, 0]

    # --- Trails: the path each star travels, sampled every 100 years. ---
    trail_t_yr = np.linspace(0.0, float(DENSE_YEARS), TRAIL_POINTS)
    trail_scene = pos0_ly[None, :, :] + trail_t_yr[:, None, None] * vel_ly_per_yr[None, :, :]

    # --- Camera and field radius. ---
    # v2 push-in: the camera closes from dist 75 to dist 30 while
    # Barnard's Star races to 23.76 ly, so Barnard's Star is allowed
    # to leave the frame (spec exit_stars) and the guard covers only
    # the stars the film keeps framed, checked per frame against
    # their 3D distance from the Sun (a conservative proxy for the
    # projected distance: the projected distance can only be
    # smaller). The v1 guard compared the closing field radius
    # against the farthest star overall, which a push-in can never
    # satisfy once Barnard's Star is the farthest.
    exit_stars = [str(n) for n in (getattr(cfg, "exit_stars", []) or [])]
    for name in exit_stars:
        if name not in display_names:
            raise ValueError(f"exit_stars entry '{name}' is not one of the film's stars")
    tan_half = _tan_half_fov(spec.camera)
    anchor_map = {"sun": np.zeros(3, dtype=np.float64)}
    cam_interp = CameraAnchorInterpolator.from_camera_spec(
        spec.camera, width=spec.resolution[0], height=spec.resolution[1]
    )
    camera_poses = cam_interp.evaluate_sequence(t_sec, anchor_map)
    dist_frame_cam = np.array([float(p["dist"]) for p in camera_poses], dtype=np.float64)
    field_radius_ly = dist_frame_cam * tan_half
    max_star_radius = float(np.max(np.linalg.norm(star_scene, axis=2)))
    framed_idx = [i for i, name in enumerate(display_names) if name not in exit_stars]
    framed_radius_frame = np.max(
        np.linalg.norm(star_scene[:, framed_idx, :], axis=2), axis=1
    )
    shortfall = 1.02 * framed_radius_frame - field_radius_ly
    worst_frame = int(np.argmax(shortfall))
    if float(shortfall[worst_frame]) > 0.0:
        raise ValueError(
            f"field radius {float(field_radius_ly[worst_frame]):.2f} ly at "
            f"t={float(t_sec[worst_frame]):.2f}s does not clear the farthest framed star "
            f"at {float(framed_radius_frame[worst_frame]):.2f} ly; pull the camera back"
        )
    field_radius_margin_ly = float(np.min(field_radius_ly - 1.02 * framed_radius_frame))

    # --- Presence: every star is a hero on every frame. ---
    star_radius_arr = np.array(
        [
            alpha_radius if name == "Alpha Centauri AB" else star_radius
            for name in display_names
        ],
        dtype=np.float64,
    )
    presence = np.ones((n_frames, n_stars), dtype=bool)
    sun_presence = np.ones(n_frames, dtype=bool)

    npz_payload.update(
        {
            "star_names": np.asarray(display_names),
            "star_query_names": np.asarray(query_names),
            "star_hyg_ids": np.asarray(hyg_ids, dtype=np.int64),
            "star_scene_xyz": star_scene.astype(np.float32),
            "star_vel_kms": vel_kms.astype(np.float32),
            "star_speed_kms": speed_kms.astype(np.float32),
            "star_dist_ly_frame": dist_frame.astype(np.float32),
            "star_dist_now_ly": dist_now_ly.astype(np.float32),
            "star_min_dist_ly": min_dist_ly.astype(np.float32),
            "star_min_year": min_year.astype(np.float32),
            "star_trail_scene_xyz": trail_scene.astype(np.float32),
            "star_trail_t_yr": trail_t_yr.astype(np.float32),
            "star_radius_units": star_radius_arr,
            "star_presence_frame": presence,
            "sun_radius_units": np.asarray(sun_radius, dtype=np.float64),
            "sun_presence_frame": sun_presence,
            "nearest_idx_frame": nearest_frame,
            "nearest_dist_ly_frame": nearest_dist_frame.astype(np.float32),
            "second_nearest_idx_frame": second_idx_frame,
            "second_nearest_dist_ly_frame": second_dist_frame.astype(np.float32),
            "elapsed_years_frame": elapsed_years_frame.astype(np.float64),
            "camera_dist_frame": dist_frame_cam,
            "field_radius_ly_frame": field_radius_ly,
            "clock_years_per_sec": np.asarray(years_per_sec, dtype=np.float64),
            "span_years": np.asarray(float(span_years), dtype=np.float64),
            "energy_drift_max": np.asarray(0.0, dtype=np.float64),
            "angmom_drift_max": np.asarray(0.0, dtype=np.float64),
        }
    )

    summary["energy_drift_max"] = 0.0
    summary["angmom_drift_max"] = 0.0
    summary["stellar_kinematics"] = {
        "stars": display_names,
        "query_names": query_names,
        "hyg_ids": hyg_ids,
        "dist_now_ly": {name: round(float(dist_now_ly[i]), 2) for i, name in enumerate(display_names)},
        "min_dist_ly": {name: round(float(min_dist_ly[i]), 2) for i, name in enumerate(display_names)},
        "min_year": {name: round(float(min_year[i])) for i, name in enumerate(display_names)},
        "dist_end_ly": {
            name: round(float(dist_frame[-1, i]), 2) for i, name in enumerate(display_names)
        },
        "speed_kms": {name: round(float(speed_kms[i]), 2) for i, name in enumerate(display_names)},
        "first_nearest_year": {
            name: (round(float(first_nearest_year[i])) if first_nearest_year[i] is not None else None)
            for i, name in enumerate(display_names)
        },
        "nearest_sequence": [(round(year), name) for year, name in nearest_sequence],
        "clock_years_per_sec": years_per_sec,
        "span_years": round(float(span_years), 1),
        "camera_dist_start": round(float(dist_frame_cam[0]), 2),
        "camera_dist_end": round(float(dist_frame_cam[-1]), 2),
        "field_radius_start_ly": round(float(field_radius_ly[0]), 2),
        "field_radius_end_ly": round(float(field_radius_ly[-1]), 2),
        "max_star_radius_ly": round(max_star_radius, 2),
        "exit_stars": exit_stars,
        "framed_stars": [display_names[i] for i in framed_idx],
        "field_radius_min_margin_ly": round(field_radius_margin_ly, 2),
        "dense_trail_points": TRAIL_POINTS,
    }
    summary["credits"].append(
        "Star positions and velocities: HYG Database v4.4 (Astronexus), CC BY-SA 4.0; "
        "Gaia DR3 rows (Gaia Collaboration, 2023)."
    )
    summary["credits"].append(
        "Encounter values checked against Bailer-Jones et al., Astronomy and Astrophysics "
        "616, A37 (2018), and Matthews, Quarterly Journal of the Royal Astronomical "
        "Society 35, 1-9 (1994)."
    )
    summary["credits"].append("Background stars: HYG Database (Astronexus), CC BY-SA 4.0.")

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

    # Frame manifest: the Sun stays at the origin while the five
    # stars advance; the clock shows years from now.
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
    for idx, frame_meta in enumerate(manifest["frames"]):
        elapsed = float(elapsed_years_frame[idx])
        frame_meta["clock_text"] = "NOW (+0 YR)" if elapsed < 0.5 else f"+{elapsed:,.0f} YR"
        frame_meta["rate_label"] = _rate_label(years_per_sec)
    manifest_path = write_frame_manifest(manifest, out_path / "frame_manifest.json")
    summary["frame_manifest_path"] = str(manifest_path)
