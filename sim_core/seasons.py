"""Seasons bake: one true DE421 year of Earth, split at the season boundaries.

Truth method: Earth's heliocentric state is sampled directly from the
NASA JPL DE421 ephemeris on a quarter-day grid from the March equinox
of 2026 to the March equinox of 2027. The season boundaries are the
crossings of the Sun's apparent ecliptic longitude (the geocentric
longitude, measured in the J2000 ecliptic frame) through 0, 90, 180
and 270 degrees, refined by bisection on the ephemeris itself. Each
season's length is the gap between its two bounding crossings,
measured from DE421, not from a fitted ellipse. The same grid gives
the perihelion and aphelion of the span (early January and early
July) with parabolic refinement, and the speeds there.

Conservation check: the two-body energy and angular momentum of
Earth alone wobble at the 1e-3 level across a year, because the Moon
carries Earth around the Earth-Moon barycentre once a month. That
wobble is not orbital decay, so Gate B1's drift is measured on the
Earth-Moon barycentre's heliocentric state, built from the DE421
Earth and Moon states with the repo masses. Its drift across the
span sits at the 1e-5 level, set by the planets' pull.

Display mapping: every sample keeps the true direction of the DE421
position. The drawn radius follows an ellipse with the measured
semi-major axis and the measured eccentricity multiplied by the
spec's declared exaggeration, with the body placed at its true
anomaly for each instant, so the Sun stays at the focus of the drawn
ellipse and the fast and slow stretches of the year land where they
truly fall. Planet size and the Sun disc are set for visibility in
the spec. Every printed number (distances in million kilometres,
speeds, season lengths, dates) is the true DE421 value from this
bake; only the drawn geometry is scaled.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from astropy.time import Time

from sim_core.catalogues import HYGCatalogue, JPLEphemeris
from sim_core.constants import (
    AU_TO_KM,
    DAYS_PER_JULIAN_YR,
    G_AU_YR_MSUN,
    KMS_TO_AU_PER_YR,
    PLANET_MASSES_MSUN,
)
from sim_core.milkyway import (
    CameraAnchorInterpolator,
    build_frame_manifest,
    load_hyg_slice,
    write_frame_manifest,
)

DENSE_STEP_DAYS = 0.25
BG_SPHERE_RADIUS_UNITS = 420.0
OBLIQUITY_DEG = 23.4392911
TWO_PI = 2.0 * np.pi
SEASON_NAMES = ["Spring", "Summer", "Autumn", "Winter"]
C_KM_S = 299792.458

_MONTH_ABBR = (
    "JAN", "FEB", "MAR", "APR", "MAY", "JUN",
    "JUL", "AUG", "SEP", "OCT", "NOV", "DEC",
)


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


def _date_text(jd: float) -> str:
    """Format a Julian date as DD MON YYYY (UTC)."""
    t = Time(float(jd), format="jd", scale="utc")
    y, m, d = t.ymdhms.year, t.ymdhms.month, t.ymdhms.day
    return f"{int(d):02d} {_MONTH_ABBR[int(m) - 1]} {int(y)}"


def ecliptic_rotate(vec: np.ndarray) -> np.ndarray:
    """Rotate equatorial (J2000) vectors into the J2000 ecliptic frame.

    The rotation is about the x-axis by minus the obliquity, the same
    rotation sim_core.retrograde applies before taking ecliptic
    longitudes, so longitudes measured here are true ecliptic
    longitudes.
    """
    v = np.asarray(vec, dtype=np.float64)
    eps = np.radians(OBLIQUITY_DEG)
    x = v[..., 0]
    y = v[..., 1] * np.cos(eps) + v[..., 2] * np.sin(eps)
    z = -v[..., 1] * np.sin(eps) + v[..., 2] * np.cos(eps)
    return np.stack([x, y, z], axis=-1)


def sun_ecliptic_longitude_deg(earth_helio_eq_au: np.ndarray) -> np.ndarray:
    """Apparent ecliptic longitude of the Sun (deg, 0 to 360).

    The input is Earth's heliocentric position in equatorial
    coordinates; the Sun's geocentric direction is its negative,
    rotated into the ecliptic frame.
    """
    geo = ecliptic_rotate(-np.asarray(earth_helio_eq_au, dtype=np.float64))
    return np.degrees(np.arctan2(geo[..., 1], geo[..., 0])) % 360.0


def display_radius(semi_major_au: float, ecc_display: float, nu_rad: np.ndarray) -> np.ndarray:
    """Radius of the drawn ellipse at true anomaly nu."""
    a = float(semi_major_au)
    e = float(ecc_display)
    return a * (1.0 - e * e) / (1.0 + e * np.cos(nu_rad))


def quadrant_index(jd: np.ndarray, crossings_jd: np.ndarray) -> np.ndarray:
    """Season index (0 to 3) of each Julian date, given the 5 boundary dates."""
    idx = np.searchsorted(np.asarray(crossings_jd, dtype=np.float64), np.asarray(jd, dtype=np.float64), side="right") - 1
    return np.clip(idx, 0, 3)


def _parabolic_extremum_jd(jds: np.ndarray, values: np.ndarray, idx: int) -> float:
    """Refine an extremum's Julian date by a parabola through three samples."""
    if idx <= 0 or idx >= len(jds) - 1:
        return float(jds[idx])
    x0, x1, x2 = float(jds[idx - 1]), float(jds[idx]), float(jds[idx + 1])
    y0, y1, y2 = float(values[idx - 1]), float(values[idx]), float(values[idx + 1])
    denom = (x0 - x1) * (x0 - x2) * (x1 - x2)
    if denom == 0.0:
        return x1
    a_coef = (x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)) / denom
    b_coef = (x2 * x2 * (y0 - y1) + x1 * x1 * (y2 - y0) + x0 * x0 * (y1 - y2)) / denom
    if a_coef == 0.0:
        return x1
    return float(-b_coef / (2.0 * a_coef))


def _find_crossings(
    jpl: JPLEphemeris, body: str, dense_jd: np.ndarray, dense_lon_unwrapped: np.ndarray
) -> list[float]:
    """Refine the five season-boundary crossings by bisection on DE421.

    The dense grid brackets each crossing of the unwrapped solar
    longitude through the next multiple of 90 degrees at or above its
    starting value; bisection then reads the ephemeris directly.
    """
    start = float(dense_lon_unwrapped[0])
    # The dense grid opens a day before the declared start, itself the
    # opening March equinox, so the first target is the multiple of
    # 90 degrees the grid start rounds to (360 for a March equinox).
    first = round(start / 90.0) * 90.0
    targets = [first + 90.0 * k for k in range(5)]
    crossings: list[float] = []
    for target in targets:
        idx = np.where(
            (dense_lon_unwrapped[:-1] < target) & (dense_lon_unwrapped[1:] >= target)
        )[0]
        if len(idx) == 0:
            raise ValueError(f"No dense bracket for solar longitude target {target}")
        i = int(idx[0])
        lo, hi = float(dense_jd[i]), float(dense_jd[i + 1])
        base_unwrapped = float(dense_lon_unwrapped[i])
        base_raw = sun_ecliptic_longitude_deg_at(jpl, body, lo)

        # Measure the delta from the bracket start on the raw 0-360
        # longitude; the bracket spans a quarter day, so the longitude
        # moves about a quarter degree and cannot wrap inside it
        # except at the 0-degree target, which the modulo delta
        # handles.
        def g(jd: float) -> float:
            lon = sun_ecliptic_longitude_deg_at(jpl, body, jd)
            delta = (lon - base_raw + 540.0) % 360.0 - 180.0
            return base_unwrapped + delta

        glo = g(lo)
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            gm = g(mid)
            if (glo - target) * (gm - target) <= 0.0:
                hi = mid
            else:
                lo, glo = mid, gm
        crossings.append(0.5 * (lo + hi))
    return crossings


def sun_ecliptic_longitude_deg_at(jpl: JPLEphemeris, body: str, jd: float) -> float:
    pos, _ = jpl.state_heliocentric(body, jd=float(jd))
    return float(sun_ecliptic_longitude_deg(pos))


def bake_seasons(
    spec: Any,
    out_path: Path,
    resolved_data: Path,
    time_curve: dict[str, Any],
    npz_payload: dict[str, Any],
    summary: dict[str, Any],
) -> None:
    """Fill npz_payload and summary for a seasons film."""
    cfg = spec.subjects.seasons
    if cfg is None:
        raise ValueError("seasons films must declare subjects.seasons")
    body = str(cfg.body)
    start_jd = float(cfg.start_jd)
    exaggeration = float(cfg.eccentricity_exaggeration)
    units_per_phys = float(spec.scale_map.units_per_phys)

    t_yr: np.ndarray = time_curve["t_yr"]
    t_sec: np.ndarray = time_curve["t_sec"]
    n_frames = len(t_yr)
    span_days = float(t_yr[-1] - t_yr[0]) * DAYS_PER_JULIAN_YR + float(
        time_curve["rate_yr_per_sec"][-1]
    ) / float(spec.fps) * DAYS_PER_JULIAN_YR
    jd_frame = start_jd + (t_yr - t_yr[0]) * DAYS_PER_JULIAN_YR

    jpl = JPLEphemeris(resolved_data / "de421.bsp")
    try:
        # Dense quarter-day grid across the whole clock span, opened
        # one day early so the opening equinox bracket sits inside it.
        n_dense = int(np.ceil((span_days + 1.5) / DENSE_STEP_DAYS)) + 1
        dense_jd = (start_jd - 1.0) + np.arange(n_dense, dtype=np.float64) * DENSE_STEP_DAYS
        dense_pos_eq = np.empty((n_dense, 3), dtype=np.float64)
        dense_vel_eq = np.empty((n_dense, 3), dtype=np.float64)
        moon_pos_eq = np.empty((n_dense, 3), dtype=np.float64)
        moon_vel_eq = np.empty((n_dense, 3), dtype=np.float64)
        for i, jd in enumerate(dense_jd):
            p, v = jpl.state_heliocentric(body, jd=float(jd))
            dense_pos_eq[i] = p
            dense_vel_eq[i] = v
            pm, vm = jpl.state_heliocentric("Moon", jd=float(jd))
            moon_pos_eq[i] = pm
            moon_vel_eq[i] = vm

        dense_pos = ecliptic_rotate(dense_pos_eq)
        dense_vel = ecliptic_rotate(dense_vel_eq)
        dense_r = np.linalg.norm(dense_pos, axis=1)
        dense_speed_kms = np.linalg.norm(dense_vel, axis=1) / KMS_TO_AU_PER_YR
        lon = sun_ecliptic_longitude_deg(dense_pos_eq)
        lon_unwrapped = np.degrees(np.unwrap(np.radians(lon)))

        crossings = _find_crossings(jpl, body, dense_jd, lon_unwrapped)
        crossings_arr = np.asarray(crossings, dtype=np.float64)
        if abs(crossings[0] - start_jd) > 0.1:
            raise ValueError(
                f"spec start_jd {start_jd} is {abs(crossings[0] - start_jd):.3f} days "
                f"from the DE421 March equinox at {crossings[0]}"
            )
        end_jd = start_jd + span_days
        if abs(crossings[4] - end_jd) > 0.1:
            raise ValueError(
                f"clock span ends {abs(crossings[4] - end_jd):.3f} days from the "
                f"closing March equinox at {crossings[4]}"
            )
        lengths = np.diff(crossings_arr)

        # Perihelion and aphelion inside the year, refined on the grid
        # and then read straight from the ephemeris.
        inside = (dense_jd >= crossings[0]) & (dense_jd <= crossings[4])
        idx_in = np.where(inside)[0]
        i_min_local = int(idx_in[int(np.argmin(dense_r[inside]))])
        i_max_local = int(idx_in[int(np.argmax(dense_r[inside]))])
        jd_peri = _parabolic_extremum_jd(dense_jd, dense_r, i_min_local)
        jd_ap = _parabolic_extremum_jd(dense_jd, dense_r, i_max_local)
        pos_peri_eq, vel_peri_eq = jpl.state_heliocentric(body, jd=jd_peri)
        pos_ap_eq, vel_ap_eq = jpl.state_heliocentric(body, jd=jd_ap)
        pos_peri = ecliptic_rotate(pos_peri_eq)
        r_peri = float(np.linalg.norm(pos_peri))
        r_ap = float(np.linalg.norm(ecliptic_rotate(pos_ap_eq)))
        speed_peri = float(np.linalg.norm(vel_peri_eq)) / KMS_TO_AU_PER_YR
        speed_ap = float(np.linalg.norm(vel_ap_eq)) / KMS_TO_AU_PER_YR

        # Frame states, read straight from DE421 at each frame time.
        frame_pos_eq = np.empty((n_frames, 3), dtype=np.float64)
        frame_vel_eq = np.empty((n_frames, 3), dtype=np.float64)
        for i, jd in enumerate(jd_frame):
            p, v = jpl.state_heliocentric(body, jd=float(jd))
            frame_pos_eq[i] = p
            frame_vel_eq[i] = v
    finally:
        jpl.close()

    frame_pos = ecliptic_rotate(frame_pos_eq)
    frame_vel = ecliptic_rotate(frame_vel_eq)
    frame_r = np.linalg.norm(frame_pos, axis=1)
    frame_speed_kms = np.linalg.norm(frame_vel, axis=1) / KMS_TO_AU_PER_YR

    semi_major = 0.5 * (r_peri + r_ap)
    ecc = (r_ap - r_peri) / (r_ap + r_peri)
    ecc_disp = ecc * exaggeration
    if ecc_disp >= 0.5:
        raise ValueError(f"display eccentricity {ecc_disp} too large")

    # True anomaly measured from the perihelion direction.
    phi_peri = float(np.arctan2(pos_peri[1], pos_peri[0]))

    def display_positions(pos_ecl: np.ndarray) -> np.ndarray:
        r = np.linalg.norm(pos_ecl, axis=1)
        theta = np.arctan2(pos_ecl[:, 1], pos_ecl[:, 0])
        nu = np.unwrap(theta - phi_peri)
        r_disp = display_radius(semi_major, ecc_disp, nu)
        direction = pos_ecl / np.where(r > 0.0, r, 1.0)[:, None]
        return direction * r_disp[:, None] * units_per_phys

    frame_scene = display_positions(frame_pos)
    dense_scene = display_positions(dense_pos)

    # The drawn ellipse itself: one full turn of true anomaly.
    nu_grid = np.linspace(0.0, TWO_PI, 721)
    r_ellipse = display_radius(semi_major, ecc_disp, nu_grid)
    ellipse_scene = np.stack(
        [
            r_ellipse * np.cos(phi_peri + nu_grid),
            r_ellipse * np.sin(phi_peri + nu_grid),
            np.zeros_like(nu_grid),
        ],
        axis=1,
    ) * units_per_phys
    center_scene = np.array(
        [-semi_major * ecc_disp * np.cos(phi_peri), -semi_major * ecc_disp * np.sin(phi_peri), 0.0],
        dtype=np.float64,
    ) * units_per_phys

    quad_frame = quadrant_index(jd_frame, crossings_arr)
    days_in_frame = jd_frame - crossings_arr[quad_frame]
    quad_dense = quadrant_index(dense_jd, crossings_arr)

    # Conservation on the Earth-Moon barycentre (see module docstring).
    m_e = float(PLANET_MASSES_MSUN["Earth"])
    m_m = float(PLANET_MASSES_MSUN["Moon"])
    emb_pos = ecliptic_rotate((m_e * dense_pos_eq + m_m * moon_pos_eq) / (m_e + m_m))
    emb_vel = ecliptic_rotate((m_e * dense_vel_eq + m_m * moon_vel_eq) / (m_e + m_m))
    mu = G_AU_YR_MSUN * 1.0
    emb_r = np.linalg.norm(emb_pos, axis=1)
    energy = 0.5 * np.einsum("ij,ij->i", emb_vel, emb_vel) - mu / emb_r
    angmom = emb_pos[:, 0] * emb_vel[:, 1] - emb_pos[:, 1] * emb_vel[:, 0]
    energy_drift = float(np.max(np.abs(energy - energy[0])) / abs(energy[0]))
    angmom_drift = float(np.max(np.abs(angmom - angmom[0])) / abs(angmom[0]))

    share_within_2x = 100.0 * float(np.count_nonzero(dense_r <= 2.0 * r_peri)) / float(len(dense_r))

    npz_payload.update(
        {
            "kepler_names": np.asarray([body]),
            "star_pos_au": frame_pos,
            "star_scene_xyz": frame_scene,
            "focus_scene_xyz": np.zeros((n_frames, 3), dtype=np.float64),
            "center_scene_xyz": np.tile(center_scene, (n_frames, 1)),
            "dist_au_frame": frame_r,
            "speed_kms_frame": frame_speed_kms,
            "dense_t_yr": t_yr[0] + (dense_jd - start_jd) / DAYS_PER_JULIAN_YR,
            "dense_star_scene_xyz": dense_scene,
            "dense_jd": dense_jd,
            "ellipse_scene_xyz": ellipse_scene,
            "period_yr_measured": np.asarray((crossings[4] - crossings[0]) / DAYS_PER_JULIAN_YR, dtype=np.float64),
            "pericenter_au": np.asarray(r_peri, dtype=np.float64),
            "apocenter_au": np.asarray(r_ap, dtype=np.float64),
            "peak_speed_kms": np.asarray(speed_peri, dtype=np.float64),
            "peak_speed_pct_c": np.asarray(100.0 * speed_peri / C_KM_S, dtype=np.float64),
            "share_within_2x_pct": np.asarray(share_within_2x, dtype=np.float64),
            "central_mass_msun": np.asarray(1.0, dtype=np.float64),
            "semi_major_au": np.asarray(semi_major, dtype=np.float64),
            "eccentricity": np.asarray(ecc, dtype=np.float64),
            "units_per_au": np.asarray(units_per_phys, dtype=np.float64),
            "energy_drift_max": np.asarray(energy_drift, dtype=np.float64),
            "angmom_drift_max": np.asarray(angmom_drift, dtype=np.float64),
            "sun_at_focus": np.asarray(1.0, dtype=np.float64),
            "sun_radius_units": np.asarray(float(cfg.sun_radius_units), dtype=np.float64),
            "star_radius_units": np.asarray(float(cfg.body_radius_units), dtype=np.float64),
            # Seasons truth.
            "dist_mkm_frame": frame_r * (AU_TO_KM / 1.0e6),
            "quadrant_frame": quad_frame.astype(np.int64),
            "days_in_quadrant_frame": days_in_frame,
            "quadrant_dense": quad_dense.astype(np.int64),
            "quadrant_lengths_days": lengths,
            "crossing_jds": crossings_arr,
            "crossing_date_text": np.asarray([_date_text(jd) for jd in crossings]),
            "season_names": np.asarray(SEASON_NAMES),
            "summer_minus_winter_days": np.asarray(float(lengths[1] - lengths[3]), dtype=np.float64),
            "perihelion_jd": np.asarray(jd_peri, dtype=np.float64),
            "aphelion_jd": np.asarray(jd_ap, dtype=np.float64),
            "perihelion_mkm": np.asarray(r_peri * AU_TO_KM / 1.0e6, dtype=np.float64),
            "aphelion_mkm": np.asarray(r_ap * AU_TO_KM / 1.0e6, dtype=np.float64),
            "speed_at_perihelion_kms": np.asarray(speed_peri, dtype=np.float64),
            "speed_at_aphelion_kms": np.asarray(speed_ap, dtype=np.float64),
            "eccentricity_display": np.asarray(ecc_disp, dtype=np.float64),
        }
    )

    summary["energy_drift_max"] = energy_drift
    summary["angmom_drift_max"] = angmom_drift
    summary["seasons"] = {
        "body": body,
        "start_jd": start_jd,
        "crossing_jds": [round(float(x), 6) for x in crossings],
        "crossing_dates": [_date_text(jd) for jd in crossings],
        "quadrant_lengths_days": {
            name: round(float(lengths[i]), 4) for i, name in enumerate(SEASON_NAMES)
        },
        "summer_minus_winter_days": round(float(lengths[1] - lengths[3]), 4),
        "span_days": round(float(crossings[4] - crossings[0]), 4),
        "perihelion": {
            "jd": round(float(jd_peri), 5),
            "date": _date_text(jd_peri),
            "au": round(r_peri, 6),
            "million_km": round(r_peri * AU_TO_KM / 1.0e6, 3),
            "speed_kms": round(speed_peri, 3),
        },
        "aphelion": {
            "jd": round(float(jd_ap), 5),
            "date": _date_text(jd_ap),
            "au": round(r_ap, 6),
            "million_km": round(r_ap * AU_TO_KM / 1.0e6, 3),
            "speed_kms": round(speed_ap, 3),
        },
        "semi_major_au": round(semi_major, 6),
        "eccentricity": round(ecc, 6),
        "eccentricity_display": round(ecc_disp, 6),
        "dense_samples": int(len(dense_jd)),
        "dense_step_days": DENSE_STEP_DAYS,
        "emb_energy_drift_max": energy_drift,
        "emb_angmom_drift_max": angmom_drift,
        "units_per_au": float(units_per_phys),
    }
    summary["credits"].append("Ephemerides: NASA JPL DE421.")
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

    # Frame manifest: the camera holds on the focus (the Sun) while
    # Earth runs its year; the clock shows the calendar date.
    anchor_map = {
        "center": center_scene,
        "focus": np.zeros(3, dtype=np.float64),
        "sun": np.zeros((n_frames, 3), dtype=np.float64),
        body.lower(): frame_scene,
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
    for idx, frame_meta in enumerate(manifest["frames"]):
        frame_meta["clock_text"] = _date_text(float(jd_frame[idx]))
        frame_meta["rate_label"] = _rate_label(float(time_curve["rate_yr_per_sec"][idx]))
    manifest_path = write_frame_manifest(manifest, out_path / "frame_manifest.json")
    summary["frame_manifest_path"] = str(manifest_path)
