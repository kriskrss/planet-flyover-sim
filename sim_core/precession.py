"""North-star precession bake: the pole circles the ecliptic pole.

Truth method: a stated, uniform precession model. The north
celestial pole holds a fixed ecliptic latitude of 90 degrees minus
the obliquity and moves along it at one constant rate, the general
precession in longitude of 50.288 arcseconds per year (a full circle
in 25,771.6 years, stated on screen as 25,772 years). The obliquity
is held at its J2000 value, 23.4392911 degrees, the same constant
the retrograde bake uses. The model is computed, not drawn: the
pole's direction is evaluated in closed form for every year of the
span on a quarter-year grid and again at every film frame.

The three stars are fixed at their published J2000 equatorial
coordinates, declared in the spec (Thuban: Hipparcos; Polaris and
Vega: Hipparcos via SIMBAD). Proper motion is not applied; over the
span it would move each star by a small fraction of the separations
reported here, and SCRIPT.md says so. From the quarter-year grid the
bake measures each star's closest approach to the pole and the year
it falls in, refined by a parabola through the three grid samples
around the minimum.

Scene frame: the repo's equatorial J2000 frame (x to the vernal
equinox, z to the north celestial pole of J2000). Star directions
come straight from right ascension and declination. The pole's
ecliptic position is rotated into the same frame about the x-axis.
Every drawn point sits on one sphere of the spec's
sphere_radius_units; sizes are set for visibility in the template
and disclosed in SCRIPT.md.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from sim_core.catalogues import HYGCatalogue
from sim_core.milkyway import (
    CameraAnchorInterpolator,
    build_frame_manifest,
    load_hyg_slice,
    write_frame_manifest,
)

OBLIQUITY_DEG = 23.4392911
PRECESSION_RATE_ARCSEC_PER_YR = 50.288
PRECESSION_RATE_DEG_PER_YR = PRECESSION_RATE_ARCSEC_PER_YR / 3600.0
PERIOD_YR = 360.0 / PRECESSION_RATE_DEG_PER_YR
POLE_ECLIPTIC_LON_J2000_DEG = 90.0
DENSE_STEP_YR = 0.25
WINDOW_PAD_DEG = 1.5
BG_SPHERE_RADIUS_UNITS = 420.0
TWO_PI = 2.0 * np.pi


def eq_from_ra_dec(ra_deg: float, dec_deg: float) -> np.ndarray:
    """Unit vector in the equatorial J2000 frame from RA and Dec in degrees."""
    a = np.radians(float(ra_deg))
    d = np.radians(float(dec_deg))
    return np.array(
        [np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)], dtype=np.float64
    )


def pole_direction_eq(years: np.ndarray | float) -> np.ndarray:
    """North celestial pole unit vectors (equatorial frame) for the given years.

    The pole sits at ecliptic latitude 90 degrees minus the obliquity
    and its ecliptic longitude runs backward from 90 degrees at the
    stated rate. The ecliptic vector is rotated into the equatorial
    frame about the x-axis by the obliquity, the inverse of the
    rotation sim_core.retrograde.ecliptic_lonlat applies.
    """
    yrs = np.asarray(years, dtype=np.float64)
    lam = np.radians(
        POLE_ECLIPTIC_LON_J2000_DEG - PRECESSION_RATE_DEG_PER_YR * (yrs - 2000.0)
    )
    beta = np.radians(90.0 - OBLIQUITY_DEG)
    v_ec = np.stack(
        [
            np.cos(beta) * np.cos(lam),
            np.cos(beta) * np.sin(lam),
            np.full_like(lam, np.sin(beta)),
        ],
        axis=-1,
    )
    eps = np.radians(OBLIQUITY_DEG)
    out = np.empty_like(v_ec)
    out[..., 0] = v_ec[..., 0]
    out[..., 1] = v_ec[..., 1] * np.cos(eps) - v_ec[..., 2] * np.sin(eps)
    out[..., 2] = v_ec[..., 1] * np.sin(eps) + v_ec[..., 2] * np.cos(eps)
    return out


def separations_deg(pole_dirs: np.ndarray, star_dir: np.ndarray) -> np.ndarray:
    """Angular separation in degrees between each pole direction and a star."""
    dots = np.asarray(pole_dirs, dtype=np.float64) @ np.asarray(
        star_dir, dtype=np.float64
    )
    return np.degrees(np.arccos(np.clip(dots, -1.0, 1.0)))


def closest_approach(
    years: np.ndarray, seps: np.ndarray
) -> tuple[float, float]:
    """Refined (year, separation) of the minimum of a sampled separation curve.

    A parabola through the three samples around the grid minimum
    gives the vertex; the vertex is clamped to the middle sample's
    cell so a flat or noisy curve cannot throw the year outside the
    span the samples cover.
    """
    yrs = np.asarray(years, dtype=np.float64)
    s = np.asarray(seps, dtype=np.float64)
    i = int(np.argmin(s))
    if i == 0 or i == len(s) - 1:
        return float(yrs[i]), float(s[i])
    y0, y1, y2 = float(s[i - 1]), float(s[i]), float(s[i + 1])
    denom = y0 - 2.0 * y1 + y2
    if denom <= 0.0:
        return float(yrs[i]), float(s[i])
    dx = 0.5 * (y0 - y2) / denom
    dx = float(np.clip(dx, -1.0, 1.0))
    step = float(yrs[i + 1] - yrs[i])
    year = float(yrs[i]) + dx * step
    sep = float(y1 - 0.25 * (y0 - y2) * dx)
    return year, sep


def format_year(year: float) -> str:
    """Format an astronomical year as '2830 BCE' or '13,789 CE'.

    Astronomical year 0 is 1 BCE and year -2829 is 2830 BCE; there
    is no year zero in the BCE/CE count.
    """
    y = int(np.floor(float(year) + 0.5))
    if y >= 1:
        return f"{y:,} CE"
    return f"{1 - y:,} BCE"


def _rate_label(rate_yr_per_sec: float) -> str:
    """State the live clock rate in plain words from the true rate."""
    rate = float(rate_yr_per_sec)
    if rate <= 0.0:
        return "REAL TIME"
    if rate < 1000.0:
        return f"1 SEC = {rate:.0f} YEARS"
    return f"1 SEC = {rate:,.0f} YEARS"


def precession_stats(
    star_dirs: list[np.ndarray],
    years: np.ndarray,
) -> list[dict[str, Any]]:
    """Closest approach and marked window for each star over a year grid.

    The marked window is the stretch where the pole sits within
    WINDOW_PAD_DEG of the star's closest separation: the years the
    film marks that star as the North Star of its age.
    """
    pole = pole_direction_eq(years)
    out: list[dict[str, Any]] = []
    for star_dir in star_dirs:
        seps = separations_deg(pole, star_dir)
        c_year, c_sep = closest_approach(years, seps)
        inside = np.nonzero(seps <= c_sep + WINDOW_PAD_DEG)[0]
        out.append(
            {
                "closest_year": c_year,
                "closest_sep_deg": c_sep,
                "window_start_yr": float(years[inside[0]]),
                "window_end_yr": float(years[inside[-1]]),
                "seps": seps,
            }
        )
    return out


def bake_precession(
    spec: Any,
    out_path: Path,
    resolved_data: Path,
    time_curve: dict[str, Any],
    npz_payload: dict[str, Any],
    summary: dict[str, Any],
) -> None:
    """Fill npz_payload and summary for a precession film."""
    t_yr: np.ndarray = time_curve["t_yr"]
    t_sec: np.ndarray = time_curve["t_sec"]
    n_frames = len(t_yr)
    radius = float(getattr(spec.scale_map, "sphere_radius_units", 60.0))

    star_specs = list(spec.subjects.pole_stars)
    star_names = [s.name for s in star_specs]
    star_dirs = np.stack([eq_from_ra_dec(s.ra_deg, s.dec_deg) for s in star_specs])
    star_scene = star_dirs * radius

    # Dense truth grid: a quarter-year step from the first frame's
    # year to one frame step past the last, the span the film states.
    end_yr = float(t_yr[-1]) + float(time_curve["rate_yr_per_sec"][-1]) / float(spec.fps)
    n_dense = int(np.floor((end_yr - float(t_yr[0])) / DENSE_STEP_YR)) + 1
    dense_years = float(t_yr[0]) + np.arange(n_dense, dtype=np.float64) * DENSE_STEP_YR
    stats = precession_stats([star_dirs[i] for i in range(len(star_specs))], dense_years)
    dense_pole_scene = pole_direction_eq(dense_years) * radius

    # Frame-level truth: pole position and each star's separation at
    # every frame, so the on-screen labels and panel always agree
    # with the reported closest approaches.
    frame_pole_scene = pole_direction_eq(t_yr) * radius
    frame_pole_dirs = frame_pole_scene / radius
    sep_frame = np.stack(
        [separations_deg(frame_pole_dirs, star_dirs[i]) for i in range(len(star_specs))],
        axis=1,
    )
    closest_year = np.asarray([s["closest_year"] for s in stats], dtype=np.float64)
    closest_sep = np.asarray([s["closest_sep_deg"] for s in stats], dtype=np.float64)
    era_start_frame = np.zeros(len(star_specs), dtype=np.int64)
    era_end_frame = np.zeros(len(star_specs), dtype=np.int64)
    for i, s in enumerate(stats):
        inside = np.nonzero(
            (t_yr >= s["window_start_yr"]) & (t_yr <= s["window_end_yr"])
        )[0]
        era_start_frame[i] = int(inside[0]) if len(inside) else -1
        era_end_frame[i] = int(inside[-1]) if len(inside) else -1

    # The pole's full circle, sampled over one whole period, and the
    # north ecliptic pole it circles.
    circle_years = 2000.0 + np.linspace(0.0, PERIOD_YR, 361, endpoint=True)
    circle_points = pole_direction_eq(circle_years) * radius
    eps = np.radians(OBLIQUITY_DEG)
    nep_dir = np.array([0.0, -np.sin(eps), np.cos(eps)], dtype=np.float64)
    nep_scene = nep_dir * radius
    circle_center = nep_dir * (radius * float(np.cos(eps)))

    npz_payload.update(
        {
            "star_names": np.asarray(star_names),
            "star_scene_xyz": star_scene,
            "pole_scene_xyz": frame_pole_scene,
            "circle_points_xyz": circle_points,
            "nep_scene_xyz": nep_scene,
            "circle_center_xyz": circle_center,
            "sep_deg_frame": sep_frame,
            "closest_year": closest_year,
            "closest_sep_deg": closest_sep,
            "era_start_frame": era_start_frame,
            "era_end_frame": era_end_frame,
            "period_yr": np.asarray(PERIOD_YR, dtype=np.float64),
            "precession_rate_arcsec_yr": np.asarray(
                PRECESSION_RATE_ARCSEC_PER_YR, dtype=np.float64
            ),
            "obliquity_deg": np.asarray(OBLIQUITY_DEG, dtype=np.float64),
            "sphere_radius_units": np.asarray(radius, dtype=np.float64),
            "dense_years": dense_years,
            "dense_pole_scene_xyz": dense_pole_scene,
            # The model is closed-form; there is no integrator and so
            # no integration drift to measure.
            "energy_drift_max": np.asarray(0.0, dtype=np.float64),
            "angmom_drift_max": np.asarray(0.0, dtype=np.float64),
        }
    )
    summary["energy_drift_max"] = 0.0
    summary["angmom_drift_max"] = 0.0
    summary["precession_stats"] = {
        "model": "uniform precession, obliquity held at J2000 value",
        "precession_rate_arcsec_yr": PRECESSION_RATE_ARCSEC_PER_YR,
        "period_yr": round(PERIOD_YR, 1),
        "obliquity_deg": OBLIQUITY_DEG,
        "dense_step_yr": DENSE_STEP_YR,
        "dense_samples": int(len(dense_years)),
        "span_years": [round(float(dense_years[0]), 2), round(float(dense_years[-1]), 2)],
        "sphere_radius_units": radius,
        "stars": [
            {
                "name": star_names[i],
                "ra_deg": float(star_specs[i].ra_deg),
                "dec_deg": float(star_specs[i].dec_deg),
                "closest_year": round(float(closest_year[i]), 2),
                "closest_year_text": format_year(float(closest_year[i])),
                "closest_sep_deg": round(float(closest_sep[i]), 3),
                "window_years": [
                    round(float(stats[i]["window_start_yr"]), 1),
                    round(float(stats[i]["window_end_yr"]), 1),
                ],
                "era_frames": [int(era_start_frame[i]), int(era_end_frame[i])],
            }
            for i in range(len(star_specs))
        ],
    }
    summary["credits"].append("Star data: HYG Database (Astronexus), CC BY-SA 4.0.")

    # Background starfield: HYG slice directions on a far sphere,
    # the retrograde bake's construction.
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

    # Frame manifest: the camera opens close on the moving pole and
    # settles on the circle's centre, per the spec keyframes.
    polaris_idx = star_names.index("Polaris") if "Polaris" in star_names else 0
    anchor_map = {
        "pole": frame_pole_scene,
        "circle": np.repeat(circle_center[None, :], n_frames, axis=0),
        "polaris": star_scene[polaris_idx],
        "nep": np.repeat(nep_scene[None, :], n_frames, axis=0),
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
    # Plain-words clock: the calendar year at each frame, and the
    # live rate stated in years per second from the true schedule.
    for idx, frame in enumerate(manifest["frames"]):
        frame["clock_text"] = format_year(float(t_yr[idx]))
        frame["rate_label"] = _rate_label(float(time_curve["rate_yr_per_sec"][idx]))
    manifest_path = write_frame_manifest(manifest, out_path / "frame_manifest.json")
    summary["frame_manifest_path"] = str(manifest_path)
