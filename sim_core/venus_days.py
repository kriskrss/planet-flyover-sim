"""Venus days bake: one full retrograde spin of Venus on its true DE421 orbit.

Truth method: Venus's heliocentric state is sampled directly from the
NASA JPL DE421 ephemeris on a quarter-day grid over one full star-to-star
spin (243.02 days from the IAU 2018 rotation elements), starting at a
solar noon, when the prime meridian faces the Sun. Three periods are
measured from the ephemeris and the IAU rotation model, not from the
brief:

- the solar day: the next return of solar noon, found as the next
  crossing of the subsolar longitude through zero, refined by bisection
  on DE421 plus the IAU prime-meridian rate;
- the orbital period: the next return of Venus's heliocentric ecliptic
  longitude to its starting value, refined the same way;
- the sidereal spin: 360 degrees of prime-meridian turn from the IAU
  elements (W_dot = -1.4813688 deg/day, retrograde), checked by the
  meridian direction returning to its starting direction.

For a retrograde rotator the three satisfy 1/T_solar = 1/T_sidereal +
1/T_orbit on their mean values; the bake checks that relation and
reports both the mean solar day and the single-interval solar day of
this run, which differs from the mean by the equation of time: Venus
moves faster near perihelion and slower near aphelion, so the
noon-to-noon interval varies through the year.

Two vectors ride on Venus in the render: the meridian arrow follows
the body-fixed prime meridian (the IAU rotation matrix applied to the
body +x axis), and the noon line points from Venus at the Sun. Both
are stored per frame in the ecliptic frame.

Conservation check: the two-body energy and angular momentum of
Venus's heliocentric DE421 state, which drift only at the 1e-5 level
over one spin under the other planets' pull.

Display mapping: every sample keeps the true direction of the DE421
position. The drawn radius follows an ellipse with the measured
semi-major axis and the measured eccentricity multiplied by the
spec's declared exaggeration, with the body placed at its true
anomaly for each instant, so the Sun stays at the focus of the drawn
ellipse. Planet size, the Sun disc and the two arrows are set for
visibility in the spec. Every printed number (distances in million
kilometres, speeds, the three day lengths, dates) is the true value
from this bake; only the drawn geometry is scaled.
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
)
from sim_core.milkyway import (
    CameraAnchorInterpolator,
    build_frame_manifest,
    load_hyg_slice,
    write_frame_manifest,
)
from sim_core.orientation import (
    rotation_matrices_sequence,
    rotation_matrix,
    sidereal_period_days,
    solar_day_days,
    subsolar_lon_deg,
)
from sim_core.seasons import display_radius, ecliptic_rotate

DENSE_STEP_DAYS = 0.25
BG_SPHERE_RADIUS_UNITS = 420.0
TWO_PI = 2.0 * np.pi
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


def sun_dir_icrf(jpl: JPLEphemeris, jd: float) -> np.ndarray:
    """Unit ICRF vector from Venus toward the Sun at a Julian date."""
    pos, _ = jpl.state_heliocentric("Venus", jd=float(jd))
    s = -np.asarray(pos, dtype=np.float64)
    return s / np.linalg.norm(s)


def subsolar_lon_at(jpl: JPLEphemeris, jd: float) -> float:
    """Planetocentric east longitude (deg) of the subsolar point on Venus."""
    return float(subsolar_lon_deg("Venus", float(jd), sun_dir_icrf(jpl, jd)))


def helio_lon_ecl_at(jpl: JPLEphemeris, jd: float) -> float:
    """Heliocentric ecliptic longitude (deg, 0 to 360) of Venus."""
    pos, _ = jpl.state_heliocentric("Venus", jd=float(jd))
    pe = ecliptic_rotate(np.asarray(pos, dtype=np.float64))
    return float(np.degrees(np.arctan2(pe[1], pe[0])) % 360.0)


def meridian_dir_ecl(jd: np.ndarray) -> np.ndarray:
    """Unit ecliptic-frame vectors of Venus's prime meridian (body +x axis)."""
    mats = rotation_matrices_sequence("Venus", np.asarray(jd, dtype=np.float64))
    dirs_icrf = mats[:, :, 0]
    return ecliptic_rotate(dirs_icrf)


def in_plane_sep_deg(dir_a: np.ndarray, dir_b: np.ndarray) -> np.ndarray:
    """Azimuth difference (deg, -180 to 180) of two ecliptic-frame directions."""
    a = np.asarray(dir_a, dtype=np.float64)
    b = np.asarray(dir_b, dtype=np.float64)
    az_a = np.arctan2(a[..., 1], a[..., 0])
    az_b = np.arctan2(b[..., 1], b[..., 0])
    return (np.degrees(az_a - az_b) + 180.0) % 360.0 - 180.0


def stamp_t_sec(period_days: float, days_per_sec: float) -> float:
    """Film time (seconds) at which a period of period_days completes."""
    return float(period_days) / float(days_per_sec)


def _refine_noon_return(jpl: JPLEphemeris, jd_lo: float, jd_hi: float) -> float:
    """Refine the JD where the subsolar longitude crosses zero upward.

    The bracket spans a quarter day, so the longitude moves about 0.8
    degrees inside it and cannot wrap except at the crossing itself,
    which the sign change brackets.
    """
    lo, hi = float(jd_lo), float(jd_hi)
    glo = subsolar_lon_at(jpl, lo)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        gm = subsolar_lon_at(jpl, mid)
        if (glo < 0.0) == (gm < 0.0):
            lo, glo = mid, gm
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _refine_longitude_return(
    jpl: JPLEphemeris, dense_jd: np.ndarray, dense_lon_unwrapped: np.ndarray, target: float
) -> float:
    """Refine the JD where the unwrapped ecliptic longitude reaches target."""
    idx = np.where(
        (dense_lon_unwrapped[:-1] < target) & (dense_lon_unwrapped[1:] >= target)
    )[0]
    if len(idx) == 0:
        raise ValueError(f"No dense bracket for ecliptic longitude target {target}")
    i = int(idx[0])
    lo, hi = float(dense_jd[i]), float(dense_jd[i + 1])
    base_unwrapped = float(dense_lon_unwrapped[i])
    base_raw = helio_lon_ecl_at(jpl, lo)

    def g(jd: float) -> float:
        lon = helio_lon_ecl_at(jpl, jd)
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
    return 0.5 * (lo + hi)


def bake_venus_days(
    spec: Any,
    out_path: Path,
    resolved_data: Path,
    time_curve: dict[str, Any],
    npz_payload: dict[str, Any],
    summary: dict[str, Any],
) -> None:
    """Fill npz_payload and summary for a venus_days film."""
    cfg = spec.subjects.venus_days
    if cfg is None:
        raise ValueError("venus_days films must declare subjects.venus_days")
    body = str(cfg.body)
    if body.strip().lower() != "venus":
        raise ValueError(f"venus_days films must use body Venus, got {body!r}")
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
    days_per_sec = float(time_curve["rate_yr_per_sec"][0]) * DAYS_PER_JULIAN_YR

    # The clock must cover exactly one star-to-star spin.
    spin_period = abs(float(sidereal_period_days(body)))
    if abs(span_days - spin_period) > 0.05:
        raise ValueError(
            f"venus_days clock span {span_days:.4f} days does not cover one "
            f"sidereal spin of {spin_period:.4f} days"
        )

    jpl = JPLEphemeris(resolved_data / "de421.bsp")
    try:
        # The film must open at a solar noon: the subsolar longitude at
        # the start must sit on the prime meridian.
        lon_start = subsolar_lon_at(jpl, start_jd)
        if abs(lon_start) > 0.01:
            raise ValueError(
                f"spec start_jd {start_jd} is not a solar noon: subsolar "
                f"longitude {lon_start:.4f} deg, expected 0"
            )

        # Dense quarter-day grid across the whole clock span, opened one
        # day early so the opening noon bracket sits inside it.
        n_dense = int(np.ceil((span_days + 1.5) / DENSE_STEP_DAYS)) + 1
        dense_jd = (start_jd - 1.0) + np.arange(n_dense, dtype=np.float64) * DENSE_STEP_DAYS
        dense_pos_eq = np.empty((n_dense, 3), dtype=np.float64)
        dense_vel_eq = np.empty((n_dense, 3), dtype=np.float64)
        for i, jd in enumerate(dense_jd):
            p, v = jpl.state_heliocentric(body, jd=float(jd))
            dense_pos_eq[i] = p
            dense_vel_eq[i] = v

        dense_pos = ecliptic_rotate(dense_pos_eq)
        dense_vel = ecliptic_rotate(dense_vel_eq)
        dense_r = np.linalg.norm(dense_pos, axis=1)
        dense_speed_kms = np.linalg.norm(dense_vel, axis=1) / KMS_TO_AU_PER_YR

        # Subsolar longitude on the dense grid (Sun direction from the
        # sampled positions, IAU rotation per date).
        dense_lon_sub = np.empty(n_dense, dtype=np.float64)
        for i, jd in enumerate(dense_jd):
            s = -dense_pos_eq[i] / np.linalg.norm(dense_pos_eq[i])
            dense_lon_sub[i] = subsolar_lon_deg(body, float(jd), s)

        # Solar day: the next noon after the start, where the subsolar
        # longitude crosses zero upward. Skip the start crossing itself.
        noon_idx = np.where(
            (dense_jd[:-1] > start_jd + 50.0)
            & (dense_lon_sub[:-1] < 0.0)
            & (dense_lon_sub[1:] >= 0.0)
        )[0]
        if len(noon_idx) == 0:
            raise ValueError("No dense bracket for the next solar noon")
        i_noon = int(noon_idx[0])
        jd_noon = _refine_noon_return(jpl, float(dense_jd[i_noon]), float(dense_jd[i_noon + 1]))
        solar_day = jd_noon - start_jd

        # Orbital period: the next return of the heliocentric ecliptic
        # longitude to its starting value.
        dense_lon_orb = np.array([helio_lon_ecl_at(jpl, float(jd)) for jd in dense_jd])
        lon_orb_unwrapped = np.degrees(np.unwrap(np.radians(dense_lon_orb)))
        lon_orb_at_start = float(np.interp(start_jd, dense_jd, lon_orb_unwrapped))
        jd_orbit_end = _refine_longitude_return(
            jpl, dense_jd, lon_orb_unwrapped, lon_orb_at_start + 360.0
        )
        orbit_period = jd_orbit_end - start_jd

        # Mean solar day from the relation, and its residual.
        mean_solar_day = abs(float(solar_day_days(body, orbit_period)))
        relation_residual = abs(
            mean_solar_day - 1.0 / (1.0 / spin_period + 1.0 / orbit_period)
        )

        # The spin itself: the meridian direction must return to its
        # starting direction after one sidereal period.
        m_start = meridian_dir_ecl(np.array([start_jd]))[0]
        m_end = meridian_dir_ecl(np.array([start_jd + spin_period]))[0]
        spin_return_deg = float(
            np.degrees(np.arccos(np.clip(np.dot(m_start, m_end), -1.0, 1.0)))
        )
        if spin_return_deg > 0.05:
            raise ValueError(
                f"meridian direction does not return after one spin: "
                f"{spin_return_deg:.4f} deg off"
            )

        # Perihelion and aphelion inside the spin, refined on the grid
        # and then read straight from the ephemeris.
        inside = (dense_jd >= start_jd) & (dense_jd <= start_jd + span_days)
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

    # The two riding vectors, per frame, in the ecliptic frame.
    meridian_dir = meridian_dir_ecl(jd_frame)
    noon_dir = -frame_pos / np.where(frame_r > 0.0, frame_r, 1.0)[:, None]
    sep_deg = in_plane_sep_deg(meridian_dir, noon_dir)
    elapsed_days = jd_frame - start_jd

    # In-plane separation at the measured noon return, read off the
    # frame nearest the stamp: the two arrows must coincide there.
    i_noon_frame = int(np.argmin(np.abs(elapsed_days - solar_day)))
    sep_at_noon_deg = float(sep_deg[i_noon_frame])

    # Conservation on Venus's heliocentric DE421 state.
    mu = G_AU_YR_MSUN * 1.0
    energy = 0.5 * np.einsum("ij,ij->i", dense_vel, dense_vel) - mu / dense_r
    angmom = dense_pos[:, 0] * dense_vel[:, 1] - dense_pos[:, 1] * dense_vel[:, 0]
    energy_drift = float(np.max(np.abs(energy - energy[0])) / abs(energy[0]))
    angmom_drift = float(np.max(np.abs(angmom - angmom[0])) / abs(angmom[0]))

    share_within_2x = 100.0 * float(np.count_nonzero(dense_r <= 2.0 * r_peri)) / float(len(dense_r))

    solar_stamp_t = stamp_t_sec(solar_day, days_per_sec)
    orbit_stamp_t = stamp_t_sec(orbit_period, days_per_sec)
    spin_stamp_t = stamp_t_sec(spin_period, days_per_sec)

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
            "period_yr_measured": np.asarray(orbit_period / DAYS_PER_JULIAN_YR, dtype=np.float64),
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
            "arrow_length_units": np.asarray(float(cfg.arrow_length_units), dtype=np.float64),
            # Venus days truth.
            "dist_mkm_frame": frame_r * (AU_TO_KM / 1.0e6),
            "elapsed_days_frame": elapsed_days,
            "meridian_dir_frame": meridian_dir,
            "noon_dir_frame": noon_dir,
            "meridian_noon_sep_deg_frame": sep_deg,
            "solar_day_days": np.asarray(solar_day, dtype=np.float64),
            "orbit_period_days": np.asarray(orbit_period, dtype=np.float64),
            "spin_period_days": np.asarray(spin_period, dtype=np.float64),
            "mean_solar_day_days": np.asarray(mean_solar_day, dtype=np.float64),
            "solar_day_stamp_t_sec": np.asarray(solar_stamp_t, dtype=np.float64),
            "orbit_stamp_t_sec": np.asarray(orbit_stamp_t, dtype=np.float64),
            "spin_stamp_t_sec": np.asarray(spin_stamp_t, dtype=np.float64),
            "perihelion_jd": np.asarray(jd_peri, dtype=np.float64),
            "aphelion_jd": np.asarray(jd_ap, dtype=np.float64),
            "perihelion_mkm": np.asarray(r_peri * AU_TO_KM / 1.0e6, dtype=np.float64),
            "aphelion_mkm": np.asarray(r_ap * AU_TO_KM / 1.0e6, dtype=np.float64),
            "speed_at_perihelion_kms": np.asarray(speed_peri, dtype=np.float64),
            "speed_at_aphelion_kms": np.asarray(speed_ap, dtype=np.float64),
            "eccentricity_display": np.asarray(ecc_disp, dtype=np.float64),
            "subsolar_lon_start_deg": np.asarray(lon_start, dtype=np.float64),
            "spin_return_deg": np.asarray(spin_return_deg, dtype=np.float64),
            "sep_at_noon_deg": np.asarray(sep_at_noon_deg, dtype=np.float64),
        }
    )

    summary["energy_drift_max"] = energy_drift
    summary["angmom_drift_max"] = angmom_drift
    summary["venus_days"] = {
        "body": body,
        "start_jd": start_jd,
        "start_date": _date_text(start_jd),
        "solar_day_days": round(float(solar_day), 4),
        "solar_day_date": _date_text(jd_noon),
        "orbit_period_days": round(float(orbit_period), 4),
        "orbit_end_date": _date_text(jd_orbit_end),
        "spin_period_days": round(float(spin_period), 4),
        "spin_end_date": _date_text(start_jd + spin_period),
        "mean_solar_day_days": round(float(mean_solar_day), 4),
        "solar_day_relation_residual_days": round(float(relation_residual), 8),
        "solar_stamp_t_sec": round(float(solar_stamp_t), 4),
        "orbit_stamp_t_sec": round(float(orbit_stamp_t), 4),
        "spin_stamp_t_sec": round(float(spin_stamp_t), 4),
        "subsolar_lon_start_deg": round(float(lon_start), 9),
        "spin_return_deg": round(float(spin_return_deg), 6),
        "sep_at_noon_deg": round(float(sep_at_noon_deg), 4),
        "span_days": round(float(span_days), 4),
        "days_per_sec": round(float(days_per_sec), 6),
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
        "energy_drift_max": energy_drift,
        "angmom_drift_max": angmom_drift,
        "units_per_au": float(units_per_phys),
    }
    summary["credits"].append("Ephemerides: NASA JPL DE421.")
    summary["credits"].append("Star data: HYG Database (Astronexus), CC BY-SA 4.0.")
    summary["credits"].append(
        "Rotation: IAU Working Group on Cartographic Coordinates and "
        "Rotational Elements (Archinal et al. 2018)."
    )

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
    # Venus runs one spin; the clock shows the calendar date.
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
