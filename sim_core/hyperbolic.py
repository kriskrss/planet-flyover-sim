"""Three visitors bake: interstellar objects on published hyperbolic orbits.

Truth method: each visitor's orbit is taken from its published JPL
Small-Body Database heliocentric elements (eccentricity, perihelion
distance, inclination, longitude of ascending node, argument of
perihelion). The central mass is the Sun alone, one solar mass. Each
visitor is propagated by solving the hyperbolic Kepler equation on a
quarter-day grid across its passage inside the film's window
distance, and its perifocal state is rotated into the ecliptic frame
with the published node, inclination and argument of perihelion.
Speeds come from the vis-viva equation. Every on-screen number is
measured from the propagated samples or taken from the elements:

- Perihelion distance: the smallest sampled distance, refined by a
  parabola through the three samples around the minimum.
- Peak speed: the vis-viva speed at perihelion.
- Hyperbolic excess speed: sqrt(mu / a_h) from the elements, the
  speed the visitor still has when the Sun's pull has faded to
  nothing; the dense samples approach it at the window edge.
- Escape speed at perihelion: sqrt(2 mu / q). At every distance the
  visitor's speed stays above the local escape speed, because its
  squared speed is the escape speed squared plus the excess speed
  squared. That is the plain reason none of the three could stay.
- Days inside 1 AU and inside 3 AU, counted on the dense samples.

The film stitches the three passages into one 30 second shot. Each
visitor gets an equal leg of the film; inside its leg, film time
runs linearly through that visitor's own passage, so the clock on
screen is that visitor's own count of days from its perihelion, and
the stated clock rate is that leg's true rate. The three passages
happened in different years (2017, 2019, 2025); the panel names the
active visitor and its year at all times.

Display mapping: ecliptic positions at the spec's linear_v1 factor
(units_per_phys scene units per AU). The planet rings are reference
circles at each planet's mean distance from the Sun (Mercury to
Jupiter), drawn in the ecliptic plane. The Sun disc, the visitor
disc, the trail thickness and the ring thickness are set for
visibility in the template and disclosed in SCRIPT.md.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from sim_core.catalogues import HYGCatalogue
from sim_core.constants import (
    DAYS_PER_JULIAN_YR,
    G_AU_YR_MSUN,
    KMS_TO_AU_PER_YR,
)
from sim_core.milkyway import (
    CameraAnchorInterpolator,
    build_frame_manifest,
    load_hyg_slice,
    write_frame_manifest,
)

DENSE_STEP_DAYS = 0.25
BG_SPHERE_RADIUS_UNITS = 420.0
MU_SUN = G_AU_YR_MSUN * 1.0

# Reference circles drawn around the Sun: each planet's mean distance
# (semi-major axis, AU). Only the rings the visitors cross inside the
# film's window are drawn.
PLANET_RINGS_AU: list[tuple[str, float]] = [
    ("Mercury", 0.387),
    ("Venus", 0.723),
    ("Earth", 1.000),
    ("Mars", 1.524),
    ("Jupiter", 5.203),
]


def solve_hyperbolic_anomaly(
    mean_anomaly: np.ndarray, eccentricity: float, tol: float = 1e-13
) -> np.ndarray:
    """Solve the hyperbolic Kepler equation M = e sinh(H) - H by Newton.

    The initial guess asinh(M / e) keeps Newton convergent across the
    whole passage for every eccentricity in this film, from 1.20 to
    6.14, including the fast stretch around perihelion.
    """
    e = float(eccentricity)
    M = np.asarray(mean_anomaly, dtype=np.float64)
    H = np.arcsinh(M / e)
    for _ in range(60):
        f = e * np.sinh(H) - H - M
        step = f / (e * np.cosh(H) - 1.0)
        H = H - step
        if float(np.max(np.abs(step))) < tol:
            break
    return H


def _rotation_matrix(node_deg: float, incl_deg: float, arg_peri_deg: float) -> np.ndarray:
    """Perifocal to ecliptic rotation R_z(node) R_x(incl) R_z(arg_peri)."""
    om = np.radians(float(node_deg))
    inc = np.radians(float(incl_deg))
    w = np.radians(float(arg_peri_deg))
    c_om, s_om = np.cos(om), np.sin(om)
    c_i, s_i = np.cos(inc), np.sin(inc)
    c_w, s_w = np.cos(w), np.sin(w)
    rz_om = np.array([[c_om, -s_om, 0.0], [s_om, c_om, 0.0], [0.0, 0.0, 1.0]])
    rx_i = np.array([[1.0, 0.0, 0.0], [0.0, c_i, -s_i], [0.0, s_i, c_i]])
    rz_w = np.array([[c_w, -s_w, 0.0], [s_w, c_w, 0.0], [0.0, 0.0, 1.0]])
    return rz_om @ rx_i @ rz_w


def propagate_hyperbolic(
    *,
    eccentricity: float,
    perihelion_au: float,
    t_days: np.ndarray,
    mu: float = MU_SUN,
) -> dict[str, np.ndarray]:
    """Propagate one hyperbolic passage at the given days from perihelion.

    Positions are perifocal (perihelion on +x, motion toward +y after
    perihelion, z = 0). Velocities are the exact Kepler states for the
    central mass: magnitude from the vis-viva equation, direction
    tangent to the hyperbola.
    """
    e = float(eccentricity)
    q = float(perihelion_au)
    if e <= 1.0:
        raise ValueError(f"hyperbolic propagation needs e > 1, got {e}")
    a_h = q / (e - 1.0)
    n_h = np.sqrt(mu / a_h**3)
    t_yr = np.asarray(t_days, dtype=np.float64) / DAYS_PER_JULIAN_YR
    mean_anom = n_h * t_yr
    H = solve_hyperbolic_anomaly(mean_anom, e)

    cosh_H, sinh_H = np.cosh(H), np.sinh(H)
    r_au = a_h * (e * cosh_H - 1.0)
    x = a_h * (e - cosh_H)
    y = a_h * np.sqrt(e * e - 1.0) * sinh_H
    pos = np.stack([x, y, np.zeros_like(x)], axis=1)

    cos_nu = (e - cosh_H) / (e * cosh_H - 1.0)
    sin_nu = (np.sqrt(e * e - 1.0) * sinh_H) / (e * cosh_H - 1.0)
    p = a_h * (e * e - 1.0)
    h_ang = np.sqrt(mu * p)
    vx = -(mu / h_ang) * sin_nu
    vy = (mu / h_ang) * (e + cos_nu)
    vel = np.stack([vx, vy, np.zeros_like(vx)], axis=1)

    speed_au_yr = np.sqrt(mu * (2.0 / r_au + 1.0 / a_h))
    speed_kms = speed_au_yr / KMS_TO_AU_PER_YR
    return {
        "t_days": np.asarray(t_days, dtype=np.float64),
        "pos_au": pos,
        "vel_au_yr": vel,
        "r_au": r_au,
        "speed_kms": speed_kms,
        "hyp_anomaly": H,
        "a_h_au": np.asarray(a_h, dtype=np.float64),
        "mu": np.asarray(mu, dtype=np.float64),
    }


def window_half_days(eccentricity: float, perihelion_au: float, window_au: float) -> float:
    """Days from perihelion until the visitor reaches window_au distance.

    Solved in closed form from the elements: the true anomaly at the
    window distance gives the hyperbolic anomaly, whose mean anomaly
    divided by the hyperbolic mean motion is the time.
    """
    e = float(eccentricity)
    q = float(perihelion_au)
    a_h = q / (e - 1.0)
    p = a_h * (e * e - 1.0)
    cos_nu = (p / float(window_au) - 1.0) / e
    cos_nu = min(1.0, max(-1.0, cos_nu))
    cosh_H = (e + cos_nu) / (1.0 + e * cos_nu)
    H = float(np.arccosh(cosh_H))
    mean_anom = e * np.sinh(H) - H
    n_h = np.sqrt(MU_SUN / a_h**3)
    return float(mean_anom / n_h * DAYS_PER_JULIAN_YR)


def _refined_min_time(t: np.ndarray, r: np.ndarray, idx: int) -> float:
    """Refine a minimum time by a parabola through three samples."""
    if idx <= 0 or idx >= len(t) - 1:
        return float(t[idx])
    x0, x1, x2 = float(t[idx - 1]), float(t[idx]), float(t[idx + 1])
    y0, y1, y2 = float(r[idx - 1]), float(r[idx]), float(r[idx + 1])
    denom = (x0 - x1) * (x0 - x2) * (x1 - x2)
    if denom == 0.0:
        return x1
    a_coef = (x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)) / denom
    b_coef = (x2 * x2 * (y0 - y1) + x1 * x1 * (y2 - y0) + x0 * x0 * (y1 - y2)) / denom
    if a_coef == 0.0:
        return x1
    return float(-b_coef / (2.0 * a_coef))


def hyperbolic_stats(
    dense_ecl: dict[str, np.ndarray],
    *,
    eccentricity: float,
    perihelion_au: float,
) -> dict[str, Any]:
    """Measure perihelion, peak speed, excess speed and dwell days."""
    e = float(eccentricity)
    q = float(perihelion_au)
    a_h = q / (e - 1.0)
    mu = float(dense_ecl["mu"])
    t = dense_ecl["t_days"]
    r = dense_ecl["r_au"]
    speed = dense_ecl["speed_kms"]
    pos = dense_ecl["pos_au"]
    vel = dense_ecl["vel_au_yr"]
    step_days = float(t[1] - t[0]) if len(t) > 1 else DENSE_STEP_DAYS

    i_min = int(np.argmin(r))
    t_peri = _refined_min_time(t, r, i_min)
    perihelion = float(r[i_min])
    peak_speed = float(np.max(speed))

    excess_speed = float(np.sqrt(mu / a_h) / KMS_TO_AU_PER_YR)
    escape_peri = float(np.sqrt(2.0 * mu / q) / KMS_TO_AU_PER_YR)

    days_inside_1au = float(np.count_nonzero(r < 1.0)) * step_days
    days_inside_3au = float(np.count_nonzero(r < 3.0)) * step_days

    speed2 = np.einsum("ij,ij->i", vel, vel)
    energy = 0.5 * speed2 - mu / r
    energy_ref = mu / (2.0 * a_h)
    energy_drift = float(np.max(np.abs(energy - energy_ref)) / abs(energy_ref))
    angmom_vec = np.cross(pos, vel)
    angmom = np.linalg.norm(angmom_vec, axis=-1)
    angmom_ref = float(np.sqrt(mu * a_h * (e * e - 1.0)))
    angmom_drift = float(np.max(np.abs(angmom - angmom_ref)) / abs(angmom_ref))

    return {
        "perihelion_au": perihelion,
        "perihelion_time_days": t_peri,
        "peak_speed_kms": peak_speed,
        "excess_speed_kms": excess_speed,
        "escape_speed_perihelion_kms": escape_peri,
        "days_inside_1au": days_inside_1au,
        "days_inside_3au": days_inside_3au,
        "energy_drift_max": energy_drift,
        "angmom_drift_max": angmom_drift,
    }


def _rate_label_days(days_per_sec: float) -> str:
    """State one leg's clock rate in plain words from its true rate.

    The line carries the clock's name because the layout solver sizes
    the clock pill from the longer of the clock text and this label;
    the name keeps the pill wide enough for the day count it frames.
    """
    return f"VISITOR CLOCK - 1 SEC = {float(days_per_sec):.0f} DAYS"


def _clock_text(days: float) -> str:
    """Clock readout: days from the active visitor's own perihelion."""
    d = float(days)
    if abs(d) < 0.5:
        return "PERIHELION"
    unit = "DAY" if abs(int(round(d))) == 1 else "DAYS"
    return f"{d:+.0f} {unit}"


def bake_hyperbolic_visitors(
    spec: Any,
    out_path: Path,
    resolved_data: Path,
    time_curve: dict[str, Any],
    npz_payload: dict[str, Any],
    summary: dict[str, Any],
) -> None:
    """Fill npz_payload and summary for a hyperbolic_visitors film."""
    visitors = spec.subjects.visitors
    if len(visitors) != 3:
        raise ValueError(
            f"hyperbolic_visitors films declare exactly three visitors, got {len(visitors)}"
        )
    units_per_phys = float(spec.scale_map.units_per_phys)
    t_sec: np.ndarray = time_curve["t_sec"]
    t_yr: np.ndarray = time_curve["t_yr"]
    n_frames = len(t_sec)
    fps = float(spec.fps)
    leg_len = n_frames // len(visitors)

    rot_mats = [
        _rotation_matrix(v.node_deg, v.inclination_deg, v.arg_peri_deg) for v in visitors
    ]

    active_idx = np.zeros(n_frames, dtype=np.int64)
    frame_pos_au = np.zeros((n_frames, 3), dtype=np.float64)
    frame_dist = np.zeros(n_frames, dtype=np.float64)
    frame_speed = np.zeros(n_frames, dtype=np.float64)
    frame_days = np.zeros(n_frames, dtype=np.float64)
    frame_rate = np.zeros(n_frames, dtype=np.float64)

    stat_rows: list[dict[str, Any]] = []
    energy_drift_max = 0.0
    angmom_drift_max = 0.0

    for k, vis in enumerate(visitors):
        e = float(vis.eccentricity)
        q = float(vis.perihelion_au)
        half = window_half_days(e, q, float(vis.window_au))
        rot = rot_mats[k]

        # Dense grid across the whole window passage, for the trail
        # the template draws and for the dwell-day counts.
        n_dense = int(np.ceil(2.0 * half / DENSE_STEP_DAYS)) + 1
        dense_days = -half + np.arange(n_dense, dtype=np.float64) * DENSE_STEP_DAYS
        dense = propagate_hyperbolic(eccentricity=e, perihelion_au=q, t_days=dense_days)
        dense_pos_ecl = dense["pos_au"] @ rot.T
        dense_vel_ecl = dense["vel_au_yr"] @ rot.T
        dense_ecl = dict(dense)
        dense_ecl["pos_au"] = dense_pos_ecl
        dense_ecl["vel_au_yr"] = dense_vel_ecl
        stats = hyperbolic_stats(dense_ecl, eccentricity=e, perihelion_au=q)
        energy_drift_max = max(energy_drift_max, stats["energy_drift_max"])
        angmom_drift_max = max(angmom_drift_max, stats["angmom_drift_max"])

        npz_payload[f"dense{k}_t_days"] = dense_days
        npz_payload[f"dense{k}_scene_xyz"] = dense_pos_ecl * units_per_phys

        # Frame samples: this visitor's leg of the film, film time
        # running linearly through its own passage.
        leg_start = k * leg_len
        leg_end = leg_start + leg_len if k < len(visitors) - 1 else n_frames
        idxs = np.arange(leg_start, leg_end)
        u = (idxs - leg_start) / max(1, (leg_end - leg_start - 1))
        leg_days = -half + u * (2.0 * half)
        frame = propagate_hyperbolic(eccentricity=e, perihelion_au=q, t_days=leg_days)
        frame_pos_ecl = frame["pos_au"] @ rot.T
        active_idx[idxs] = k
        frame_pos_au[idxs] = frame_pos_ecl
        frame_dist[idxs] = frame["r_au"]
        frame_speed[idxs] = frame["speed_kms"]
        frame_days[idxs] = leg_days
        frame_rate[idxs] = (2.0 * half) / ((leg_end - leg_start) / fps)

        stat_rows.append(
            {
                "name": vis.name,
                "year": int(vis.year),
                "eccentricity": e,
                "perihelion_au_elements": q,
                "inclination_deg": float(vis.inclination_deg),
                "node_deg": float(vis.node_deg),
                "arg_peri_deg": float(vis.arg_peri_deg),
                "window_au": float(vis.window_au),
                "window_half_days": round(half, 2),
                "dense_samples": int(len(dense_days)),
                "perihelion_au": round(stats["perihelion_au"], 4),
                "peak_speed_kms": round(stats["peak_speed_kms"], 2),
                "excess_speed_kms": round(stats["excess_speed_kms"], 2),
                "escape_speed_perihelion_kms": round(
                    stats["escape_speed_perihelion_kms"], 2
                ),
                "days_inside_1au": round(stats["days_inside_1au"], 1),
                "days_inside_3au": round(stats["days_inside_3au"], 1),
            }
        )

    frame_scene = frame_pos_au * units_per_phys
    npz_payload.update(
        {
            "visitor_names": np.asarray([v.name for v in visitors]),
            "visitor_years": np.asarray([int(v.year) for v in visitors], dtype=np.int64),
            "active_idx_frame": active_idx,
            "visitor_pos_au": frame_pos_au,
            "visitor_scene_xyz": frame_scene,
            "dist_au_frame": frame_dist,
            "speed_kms_frame": frame_speed,
            "days_from_peri_frame": frame_days,
            "days_per_sec_frame": frame_rate,
            "stat_perihelion_au": np.asarray([s["perihelion_au"] for s in stat_rows]),
            "stat_peak_speed_kms": np.asarray([s["peak_speed_kms"] for s in stat_rows]),
            "stat_excess_speed_kms": np.asarray([s["excess_speed_kms"] for s in stat_rows]),
            "stat_escape_peri_kms": np.asarray(
                [s["escape_speed_perihelion_kms"] for s in stat_rows]
            ),
            "stat_days_inside_1au": np.asarray([s["days_inside_1au"] for s in stat_rows]),
            "stat_days_inside_3au": np.asarray([s["days_inside_3au"] for s in stat_rows]),
            "stat_q_au": np.asarray([s["perihelion_au_elements"] for s in stat_rows]),
            "ring_names": np.asarray([n for n, _ in PLANET_RINGS_AU]),
            "ring_radii_units": np.asarray(
                [r * units_per_phys for _, r in PLANET_RINGS_AU], dtype=np.float64
            ),
            "units_per_au": np.asarray(units_per_phys, dtype=np.float64),
            "energy_drift_max": np.asarray(energy_drift_max, dtype=np.float64),
            "angmom_drift_max": np.asarray(angmom_drift_max, dtype=np.float64),
        }
    )
    summary["energy_drift_max"] = float(energy_drift_max)
    summary["angmom_drift_max"] = float(angmom_drift_max)
    summary["visitors"] = stat_rows
    summary["credits"].append(
        "Orbital elements: NASA JPL Small-Body Database heliocentric solutions "
        "for 1I/'Oumuamua, 2I/Borisov and 3I/ATLAS."
    )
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

    # Frame manifest: the camera holds on the Sun for the whole shot
    # and pulls back slowly while the three passages play out.
    anchor_map = {
        "sun": np.zeros(3, dtype=np.float64),
        "center": np.zeros(3, dtype=np.float64),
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
    # Plain-words clock: the active visitor's own days from its
    # perihelion, and that leg's true rate in days per second.
    for idx, frame_meta in enumerate(manifest["frames"]):
        frame_meta["clock_text"] = _clock_text(float(frame_days[idx]))
        frame_meta["rate_label"] = _rate_label_days(float(frame_rate[idx]))
    manifest_path = write_frame_manifest(manifest, out_path / "frame_manifest.json")
    summary["frame_manifest_path"] = str(manifest_path)
