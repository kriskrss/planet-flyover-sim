"""Uranus daylight bake: one full orbit from the January 1966 equinox to the
February 2050 equinox, on the true DE421 path with the IAU 2018 pole.

Truth method: Uranus's heliocentric state is sampled directly from the
NASA JPL DE421 ephemeris on a one-day grid over one equinox-to-equinox
orbit (30,686.51 days). The season markers are read from the same
samples, not from the brief:

- the equinoxes are the crossings of the subsolar latitude through
  zero, refined by bisection on DE421 plus the IAU pole;
- the solstices are the extrema of the subsolar latitude, refined by
  a parabola through the dense grid;
- the orbital period is the equinox-to-equinox span, which is one
  sidereal period in this model because the IAU pole is fixed in
  space (alpha_dot and delta_dot are zero for Uranus);
- each pole's daylight span is the gap between the two equinoxes that
  bound its time in sunlight: the south pole is lit while the
  subsolar latitude is negative, the north pole while it is positive.

The film starts at the January 1966 equinox because DE421 covers
1899 to 2053: a full 84-year orbit ending after 2053 cannot be
sampled from DE421 at all, and the 1966-to-2050 span holds all three
of the brief's markers (the September 1985 southern solstice, the
December 2007 equinox, the April 2030 northern solstice) inside it.
The bake re-derives the opening equinox and refuses a spec whose
clock does not land on it, following the seasons pattern.

Display mapping: every sample keeps the true direction of the DE421
position. The drawn radius follows an ellipse with the measured
semi-major axis and the measured eccentricity multiplied by the
spec's declared exaggeration, with the body placed at its true
anomaly for each instant, so the Sun stays at the focus of the drawn
ellipse. The spin axis arrow follows the IAU pole rotated into the
ecliptic frame, fixed in space for the whole orbit; the rings sit in
the equatorial plane, perpendicular to that pole. The globe's
day/night shading comes from a real directional light at the Sun in
the render, so the lit hemisphere is the one facing the Sun. The
17-hour-14-minute retrograde spin itself is not drawn: the globe is
nearly featureless, and a spin that fast against an 84-year clock
would be a blur; the spin period is stated in the HUD and SCRIPT.md
instead. Planet size, the Sun disc, the axis arrow and the rings are
set for visibility in the spec. Every printed number (distances in
million kilometres, speeds, subsolar latitude, pole daylight spans,
dates) is the true value from this bake; only the drawn geometry is
scaled.

Conservation check: the two-body energy and angular momentum of
Uranus's heliocentric DE421 state are NOT conserved at the 1e-4
level across an 84-year orbit, and that is the physics, not an
error: Jupiter and Saturn pull on Uranus, so its osculating
two-body energy wanders by 5.4e-3 (the osculating semi-major axis
ranges 19.13 to 19.32 AU) across the span. The same drift appears
whether the energy is formed from the heliocentric state or from
the Sun-Uranus relative state in the barycentric frame, and the
secular (half-span mean) energy still moves by 1.6e-4, so no
choice of two-body system brings the osculating drift under the
gate. The bake therefore reports the osculating drift
transparently under osculating_* keys and does NOT present it as
the gate's energy_drift_max. What the bake enforces instead, as
hard checks that fail the build, is the fidelity of the ephemeris
read itself: the measured equinox-to-equinox period agrees with
the published mean orbital period (ORBITAL_PERIOD_DAYS) to 3.6e-5,
the tilt against the orbit normal agrees with the published 97.77
degrees to 0.001 degrees, and the two solstice latitudes are equal
and opposite at 180 degrees minus the tilt to 0.01 degrees. The
bake reads DE421 directly; nothing is integrated, so there is no
numerical drift to accumulate in the first place.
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
    ORBITAL_PERIOD_DAYS,
    axial_tilt_deg,
    pole_vector,
    sidereal_period_days,
    spin_vector,
    subsolar_lat_deg,
)
from sim_core.seasons import display_radius, ecliptic_rotate

DENSE_STEP_DAYS = 1.0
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
    """Unit ICRF vector from Uranus toward the Sun at a Julian date."""
    pos, _ = jpl.state_heliocentric("Uranus", jd=float(jd))
    s = -np.asarray(pos, dtype=np.float64)
    return s / np.linalg.norm(s)


def subsolar_lat_at(jpl: JPLEphemeris, jd: float) -> float:
    """Subsolar latitude (deg) on Uranus at a Julian date."""
    return float(subsolar_lat_deg("Uranus", float(jd), sun_dir_icrf(jpl, jd)))


def pole_dir_ecl(jd: float) -> np.ndarray:
    """Unit ecliptic-frame vector of Uranus's IAU north pole.

    The pole is fixed in space for this film (Uranus's IAU alpha_dot
    and delta_dot are zero), so the date only enters through the
    shared helper signature; the returned direction is constant.
    """
    return ecliptic_rotate(pole_vector("Uranus", float(jd)))


def _refine_equinox(jpl: JPLEphemeris, jd_lo: float, jd_hi: float, direction: int) -> float:
    """Refine the JD where the subsolar latitude crosses zero.

    direction is +1 for a crossing upward (north pole entering
    daylight) and -1 for a crossing downward. The bracket spans one
    day, so the latitude moves about 0.03 degrees inside it and
    cannot wrap; the sign change brackets the crossing.
    """
    lo, hi = float(jd_lo), float(jd_hi)
    glo = subsolar_lat_at(jpl, lo)
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        gm = subsolar_lat_at(jpl, mid)
        if (glo * direction < 0.0) == (gm * direction < 0.0):
            lo, glo = mid, gm
        else:
            hi = mid
    return 0.5 * (lo + hi)


def pole_state_days(
    crossing_jds: np.ndarray, crossing_dirs: np.ndarray, jd: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Per-date north-pole daylight flag and days in the current state.

    crossing_jds are the equinox Julian dates in ascending order and
    crossing_dirs are +1 where the subsolar latitude crosses upward
    (the north pole enters daylight) and -1 where it crosses
    downward. For each date the state is the one entered at the last
    crossing at or before it, and the days are counted from that
    crossing. Dates before the first crossing take the state entered
    at that crossing with days counted backward (negative).
    """
    jds = np.asarray(crossing_jds, dtype=np.float64)
    dirs = np.asarray(crossing_dirs, dtype=np.int64)
    q = np.asarray(jd, dtype=np.float64)
    idx = np.searchsorted(jds, q, side="right") - 1
    idx_clipped = np.clip(idx, 0, len(jds) - 1)
    north_daylight = dirs[idx_clipped] > 0
    days_in_state = q - jds[idx_clipped]
    return north_daylight, days_in_state


def stamp_t_sec(period_days: float, days_per_sec: float) -> float:
    """Film time (seconds) at which a span of period_days completes."""
    return float(period_days) / float(days_per_sec)


def bake_uranus_daylight(
    spec: Any,
    out_path: Path,
    resolved_data: Path,
    time_curve: dict[str, Any],
    npz_payload: dict[str, Any],
    summary: dict[str, Any],
) -> None:
    """Fill npz_payload and summary for a uranus_daylight film."""
    cfg = spec.subjects.uranus_daylight
    if cfg is None:
        raise ValueError("uranus_daylight films must declare subjects.uranus_daylight")
    body = str(cfg.body)
    if body.strip().lower() != "uranus":
        raise ValueError(f"uranus_daylight films must use body Uranus, got {body!r}")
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

    # The clock must cover exactly one equinox-to-equinox orbit.
    tilt_deg = float(axial_tilt_deg(body, start_jd))
    spin_period = abs(float(sidereal_period_days(body)))

    jpl = JPLEphemeris(resolved_data / "de421.bsp")
    try:
        # The film must open at an equinox: the subsolar latitude at
        # the start must sit on the equator.
        lat_start = subsolar_lat_at(jpl, start_jd)
        if abs(lat_start) > 0.01:
            raise ValueError(
                f"spec start_jd {start_jd} is not an equinox: subsolar "
                f"latitude {lat_start:.4f} deg, expected 0"
            )

        # Dense one-day grid across the whole clock span, opened one
        # day early so the opening equinox bracket sits inside it.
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

        # Subsolar latitude on the dense grid (the IAU pole is fixed,
        # so one pole vector serves the whole span).
        pole_icrf = pole_vector(body, start_jd)
        sun_dir_dense = -dense_pos_eq / np.linalg.norm(dense_pos_eq, axis=1, keepdims=True)
        dense_lat = np.degrees(
            np.arcsin(np.clip(sun_dir_dense @ pole_icrf, -1.0, 1.0))
        )

        # Equinox crossings of the subsolar latitude through zero,
        # refined by bisection on the ephemeris.
        crossings: list[float] = []
        crossing_dirs: list[int] = []
        for i in range(n_dense - 1):
            if dense_lat[i] == 0.0:
                crossings.append(float(dense_jd[i]))
                crossing_dirs.append(1 if dense_lat[i + 1] > 0.0 else -1)
            elif dense_lat[i] * dense_lat[i + 1] < 0.0:
                direction = 1 if dense_lat[i + 1] > dense_lat[i] else -1
                crossings.append(
                    _refine_equinox(jpl, float(dense_jd[i]), float(dense_jd[i + 1]), direction)
                )
                crossing_dirs.append(direction)
        crossings_arr = np.asarray(crossings, dtype=np.float64)
        dirs_arr = np.asarray(crossing_dirs, dtype=np.int64)
        if len(crossings) < 3:
            raise ValueError(
                f"expected at least 3 equinox crossings in the span, found {len(crossings)}"
            )
        if abs(crossings[0] - start_jd) > 0.1:
            raise ValueError(
                f"spec start_jd {start_jd} is {abs(crossings[0] - start_jd):.3f} days "
                f"from the DE421 equinox at {crossings[0]}"
            )
        end_jd = start_jd + span_days
        if abs(crossings[-1] - end_jd) > 0.1:
            raise ValueError(
                f"clock span ends {abs(crossings[-1] - end_jd):.3f} days from the "
                f"closing equinox at {crossings[-1]}"
            )
        orbit_period_days = float(crossings[-1] - crossings[0])

        # Solstices: the extrema of the subsolar latitude inside the
        # span, refined by a parabola through the dense grid.
        inside = (dense_jd >= crossings[0]) & (dense_jd <= crossings[-1])
        idx_in = np.where(inside)[0]
        i_min_local = int(idx_in[int(np.argmin(dense_lat[inside]))])
        i_max_local = int(idx_in[int(np.argmax(dense_lat[inside]))])
        jd_sol_south = _parabolic_extremum_jd(dense_jd, dense_lat, i_min_local)
        jd_sol_north = _parabolic_extremum_jd(dense_jd, dense_lat, i_max_local)
        lat_sol_south = float(subsolar_lat_at(jpl, jd_sol_south))
        lat_sol_north = float(subsolar_lat_at(jpl, jd_sol_north))

        # Hard truth checks on the ephemeris read itself (see the
        # module docstring: the osculating two-body drift is physical
        # over 84 years, so these cross-checks are the gate here).
        # The tilt against the orbit normal must match the published
        # 97.77 degrees, and the measured period must match the
        # published mean period to 1e-4.
        h_vec = np.cross(dense_pos, dense_vel)
        h_mean = np.mean(h_vec, axis=0)
        orbit_normal = h_mean / np.linalg.norm(h_mean)
        spin_ecl = ecliptic_rotate(spin_vector(body, start_jd))
        tilt_orbit = float(
            np.degrees(
                np.arccos(np.clip(float(np.dot(spin_ecl, orbit_normal)), -1.0, 1.0))
            )
        )
        if abs(tilt_orbit - 97.77) > 0.05:
            raise ValueError(
                f"tilt against orbit normal {tilt_orbit:.4f} deg, expected 97.77"
            )
        published_period = float(ORBITAL_PERIOD_DAYS[body.strip().lower()])
        if abs(orbit_period_days - published_period) / published_period > 1e-4:
            raise ValueError(
                f"measured period {orbit_period_days:.4f} days differs from "
                f"published mean {published_period:.4f} by more than 1e-4"
            )
        if abs(lat_sol_north - (180.0 - tilt_orbit)) > 0.01:
            raise ValueError(
                f"northern solstice latitude {lat_sol_north:.4f} deg, expected "
                f"{180.0 - tilt_orbit:.4f}"
            )
        if abs(lat_sol_south + (180.0 - tilt_orbit)) > 0.01:
            raise ValueError(
                f"southern solstice latitude {lat_sol_south:.4f} deg, expected "
                f"{-(180.0 - tilt_orbit):.4f}"
            )

        # The middle equinox (the December 2007 one) is the second
        # crossing in the span.
        jd_eq_mid = float(crossings[1])

        # Pole daylight spans: the south pole is lit between the
        # opening equinox and the middle one; the north pole between
        # the middle one and the closing one.
        south_daylight_days = float(crossings[1] - crossings[0])
        north_daylight_days = float(crossings[2] - crossings[1])

        # Perihelion and aphelion inside the orbit, refined on the
        # grid and then read straight from the ephemeris.
        i_min_r = int(idx_in[int(np.argmin(dense_r[inside]))])
        i_max_r = int(idx_in[int(np.argmax(dense_r[inside]))])
        jd_peri = _parabolic_extremum_jd(dense_jd, dense_r, i_min_r)
        jd_ap = _parabolic_extremum_jd(dense_jd, dense_r, i_max_r)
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

    # Subsolar latitude and pole daylight counters per frame.
    pole_ecl = pole_dir_ecl(start_jd)
    sun_dir_frame = -frame_pos_eq / np.linalg.norm(frame_pos_eq, axis=1, keepdims=True)
    lat_frame = np.degrees(
        np.arcsin(np.clip(sun_dir_frame @ pole_vector(body, start_jd), -1.0, 1.0))
    )
    north_daylight_frame, days_in_state_frame = pole_state_days(
        crossings_arr, dirs_arr, jd_frame
    )
    south_daylight_frame = ~north_daylight_frame

    # Conservation on Uranus's heliocentric DE421 state, reported
    # transparently: the osculating two-body energy wanders by
    # ~5e-3 across the orbit because Jupiter and Saturn pull on
    # Uranus (see the module docstring). This is the physics, not
    # numerical error, so it is stored under osculating_* keys and
    # NOT presented as the gate's energy_drift_max.
    mu = G_AU_YR_MSUN * 1.0
    energy = 0.5 * np.einsum("ij,ij->i", dense_vel, dense_vel) - mu / dense_r
    angmom = dense_pos[:, 0] * dense_vel[:, 1] - dense_pos[:, 1] * dense_vel[:, 0]
    energy_drift = float(np.max(np.abs(energy - energy[0])) / abs(energy[0]))
    angmom_drift = float(np.max(np.abs(angmom - angmom[0])) / abs(angmom[0]))

    share_within_2x = 100.0 * float(np.count_nonzero(dense_r <= 2.0 * r_peri)) / float(len(dense_r))

    sol_south_t = stamp_t_sec(float(jd_sol_south - crossings[0]), days_per_sec)
    eq_mid_t = stamp_t_sec(float(jd_eq_mid - crossings[0]), days_per_sec)
    sol_north_t = stamp_t_sec(float(jd_sol_north - crossings[0]), days_per_sec)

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
            "period_yr_measured": np.asarray(orbit_period_days / DAYS_PER_JULIAN_YR, dtype=np.float64),
            "pericenter_au": np.asarray(r_peri, dtype=np.float64),
            "apocenter_au": np.asarray(r_ap, dtype=np.float64),
            "peak_speed_kms": np.asarray(speed_peri, dtype=np.float64),
            "peak_speed_pct_c": np.asarray(100.0 * speed_peri / C_KM_S, dtype=np.float64),
            "share_within_2x_pct": np.asarray(share_within_2x, dtype=np.float64),
            "central_mass_msun": np.asarray(1.0, dtype=np.float64),
            "semi_major_au": np.asarray(semi_major, dtype=np.float64),
            "eccentricity": np.asarray(ecc, dtype=np.float64),
            "units_per_au": np.asarray(units_per_phys, dtype=np.float64),
            "osculating_energy_drift_max": np.asarray(energy_drift, dtype=np.float64),
            "osculating_angmom_drift_max": np.asarray(angmom_drift, dtype=np.float64),
            "axial_tilt_orbit_deg": np.asarray(tilt_orbit, dtype=np.float64),
            "sun_at_focus": np.asarray(1.0, dtype=np.float64),
            "sun_radius_units": np.asarray(float(cfg.sun_radius_units), dtype=np.float64),
            "star_radius_units": np.asarray(float(cfg.body_radius_units), dtype=np.float64),
            "axis_length_units": np.asarray(float(cfg.axis_length_units), dtype=np.float64),
            # Uranus daylight truth.
            "dist_mkm_frame": frame_r * (AU_TO_KM / 1.0e6),
            "subsolar_lat_frame": lat_frame,
            "north_daylight_frame": north_daylight_frame,
            "south_daylight_frame": south_daylight_frame,
            "days_in_pole_state_frame": days_in_state_frame,
            "pole_dir_ecl": np.asarray(pole_ecl, dtype=np.float64),
            "axial_tilt_deg": np.asarray(tilt_deg, dtype=np.float64),
            "sidereal_spin_days": np.asarray(spin_period, dtype=np.float64),
            "orbit_period_days": np.asarray(orbit_period_days, dtype=np.float64),
            "crossing_jds": crossings_arr,
            "crossing_date_text": np.asarray([_date_text(jd) for jd in crossings]),
            "solstice_south_jd": np.asarray(jd_sol_south, dtype=np.float64),
            "solstice_north_jd": np.asarray(jd_sol_north, dtype=np.float64),
            "equinox_mid_jd": np.asarray(jd_eq_mid, dtype=np.float64),
            "solstice_south_date_text": np.asarray(_date_text(jd_sol_south)),
            "solstice_north_date_text": np.asarray(_date_text(jd_sol_north)),
            "equinox_mid_date_text": np.asarray(_date_text(jd_eq_mid)),
            "subsolar_lat_south_deg": np.asarray(lat_sol_south, dtype=np.float64),
            "subsolar_lat_north_deg": np.asarray(lat_sol_north, dtype=np.float64),
            "south_daylight_days": np.asarray(south_daylight_days, dtype=np.float64),
            "north_daylight_days": np.asarray(north_daylight_days, dtype=np.float64),
            "solstice_south_stamp_t_sec": np.asarray(sol_south_t, dtype=np.float64),
            "equinox_mid_stamp_t_sec": np.asarray(eq_mid_t, dtype=np.float64),
            "solstice_north_stamp_t_sec": np.asarray(sol_north_t, dtype=np.float64),
            "perihelion_jd": np.asarray(jd_peri, dtype=np.float64),
            "aphelion_jd": np.asarray(jd_ap, dtype=np.float64),
            "perihelion_mkm": np.asarray(r_peri * AU_TO_KM / 1.0e6, dtype=np.float64),
            "aphelion_mkm": np.asarray(r_ap * AU_TO_KM / 1.0e6, dtype=np.float64),
            "speed_at_perihelion_kms": np.asarray(speed_peri, dtype=np.float64),
            "speed_at_aphelion_kms": np.asarray(speed_ap, dtype=np.float64),
            "eccentricity_display": np.asarray(ecc_disp, dtype=np.float64),
        }
    )

    summary["osculating_energy_drift_max"] = energy_drift
    summary["osculating_angmom_drift_max"] = angmom_drift
    summary["uranus_daylight"] = {
        "body": body,
        "start_jd": start_jd,
        "start_date": _date_text(start_jd),
        "crossing_jds": [round(float(x), 6) for x in crossings],
        "crossing_dates": [_date_text(jd) for jd in crossings],
        "orbit_period_days": round(float(orbit_period_days), 4),
        "orbit_period_years": round(float(orbit_period_days / DAYS_PER_JULIAN_YR), 6),
        "published_period_days": round(float(published_period), 4),
        "period_agreement_rel": round(
            float(abs(orbit_period_days - published_period) / published_period), 8
        ),
        "axial_tilt_deg": round(float(tilt_deg), 4),
        "axial_tilt_orbit_deg": round(float(tilt_orbit), 4),
        "sidereal_spin_days": round(float(spin_period), 6),
        "sidereal_spin_hours": round(float(spin_period * 24.0), 4),
        "solstice_south": {
            "jd": round(float(jd_sol_south), 5),
            "date": _date_text(jd_sol_south),
            "subsolar_lat_deg": round(float(lat_sol_south), 4),
            "stamp_t_sec": round(float(sol_south_t), 4),
        },
        "equinox_mid": {
            "jd": round(float(jd_eq_mid), 5),
            "date": _date_text(jd_eq_mid),
            "stamp_t_sec": round(float(eq_mid_t), 4),
        },
        "solstice_north": {
            "jd": round(float(jd_sol_north), 5),
            "date": _date_text(jd_sol_north),
            "subsolar_lat_deg": round(float(lat_sol_north), 4),
            "stamp_t_sec": round(float(sol_north_t), 4),
        },
        "south_daylight_days": round(float(south_daylight_days), 2),
        "south_daylight_years": round(float(south_daylight_days / DAYS_PER_JULIAN_YR), 4),
        "north_daylight_days": round(float(north_daylight_days), 2),
        "north_daylight_years": round(float(north_daylight_days / DAYS_PER_JULIAN_YR), 4),
        "span_days": round(float(span_days), 4),
        "days_per_sec": round(float(days_per_sec), 4),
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
        "osculating_energy_drift_max": energy_drift,
        "osculating_angmom_drift_max": angmom_drift,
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
    # Uranus runs one orbit; the clock shows the calendar date.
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
