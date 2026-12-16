"""3I/ATLAS over Mars bake: one interstellar comet's 2025 passage
through the inner Solar System, integrated with Mars and Earth.

Truth method: the Sun, Mars, Earth and comet C/2025 N1 (ATLAS)
(3I/ATLAS) are integrated as a four-body system with the Phase 3 A2
IAS15 integrator (order 15, rtol 1e-12) across 122 days centred on
the comet's perihelion, JD 2460916.94 to 2461038.94 (29 August to
29 December 2025). Mars and Earth start from their NASA JPL DE421
heliocentric states at the window start. The comet starts from its
JPL Small-Body Database orbit (solution 55) heliocentric ecliptic
elements: eccentricity 6.12347, perihelion distance 1.35200 AU,
inclination 175.24031 degrees, node 323.02518 degrees, argument of
perihelion 128.79694 degrees, perihelion time JD 2460977.9418
(29 October 2025). Its state at the window start is the exact
hyperbolic Kepler state for those elements, rotated from the
perifocal frame into the ecliptic. Nothing is fitted: the closest
approach to Mars, the closest approach to Earth, the perihelion
distance and date, and the peak speed are all read from the
integrated states on a quarter-day grid, with each extremum refined
by a parabola through the three samples around it. The bake checks
the measured encounters against the published values (Mars: about
0.19 AU on 3 October 2025; Earth: about 1.80 AU on 19 December
2025) and the integrated energy and angular momentum drift against
the Gate B1 tolerance.

Display mapping (declared): heliocentric ecliptic positions at one
linear factor (12.0 scene units per AU), the Sun at the origin.
Mars and Earth are drawn on their true integrated paths; their
osculating orbit ellipses at the window start are drawn faint
underneath. Body disc sizes are set for visibility and disclosed
in SCRIPT.md. Every printed number is the true value from this
bake; only the drawn geometry is scaled.
"""

from __future__ import annotations

import math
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
from sim_core.hyperbolic import _rotation_matrix, propagate_hyperbolic
from sim_core.integrators import ias15_nbody, orbital_elements
from sim_core.milkyway import (
    CameraAnchorInterpolator,
    build_frame_manifest,
    load_hyg_slice,
    write_frame_manifest,
)
from sim_core.seasons import ecliptic_rotate

# Published encounter values (NASA 3I/ATLAS page; JPL SBDB orbit 55).
# The bake must land inside these tolerances or it raises.
PUBLISHED_MARS_MIN_AU = 0.19
PUBLISHED_MARS_MIN_TOL_AU = 0.01
PUBLISHED_MARS_MIN_JD = 2460951.5  # 2025-10-03 00:00 UTC
PUBLISHED_EARTH_MIN_AU = 1.80
PUBLISHED_EARTH_MIN_TOL_AU = 0.05
PUBLISHED_EARTH_MIN_JD = 2461028.5  # 2025-12-19 00:00 UTC
ENCOUNTER_DATE_TOL_DAYS = 2.0
COMET_MASS_MSUN = 1e-18
DENSE_STEP_DAYS = 0.25
BG_SPHERE_RADIUS_UNITS = 420.0
MU_SUN = G_AU_YR_MSUN

_MONTH_ABBR = (
    "JAN", "FEB", "MAR", "APR", "MAY", "JUN",
    "JUL", "AUG", "SEP", "OCT", "NOV", "DEC",
)
_MONTH_FULL = (
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
)

BODY_NAMES = ("Sun", "Mars", "Earth", "3I/ATLAS")


def _date_text(jd: float) -> str:
    """Format a Julian date as DD MON YYYY (UTC)."""
    t = Time(float(jd), format="jd", scale="utc")
    y, m, d = t.ymdhms.year, t.ymdhms.month, t.ymdhms.day
    return f"{int(d):02d} {_MONTH_ABBR[int(m) - 1]} {int(y)}"


def _date_long(jd: float) -> str:
    """Format a Julian date as D Month YYYY (UTC)."""
    t = Time(float(jd), format="jd", scale="utc")
    y, m, d = t.ymdhms.year, t.ymdhms.month, t.ymdhms.day
    return f"{int(d)} {_MONTH_FULL[int(m) - 1]} {int(y)}"


def _rate_label(rate_yr_per_sec: float) -> str:
    """State the live clock rate in plain words from the true rate."""
    days = float(rate_yr_per_sec) * DAYS_PER_JULIAN_YR
    return f"1 SEC = {days:.1f} DAYS"


def _refined_min(jds: np.ndarray, values: np.ndarray) -> tuple[float, float]:
    """Refine a sampled minimum (JD and value) by a parabola fit."""
    idx = int(np.argmin(values))
    if idx <= 0 or idx >= len(jds) - 1:
        return float(jds[idx]), float(values[idx])
    xs = jds[idx - 1: idx + 2] - jds[idx]
    ys = values[idx - 1: idx + 2]
    a_coef, b_coef, c_coef = np.polyfit(xs, ys, 2)
    if a_coef <= 0.0:
        return float(jds[idx]), float(values[idx])
    x_vertex = -b_coef / (2.0 * a_coef)
    if abs(x_vertex) > abs(xs[1] - xs[0]) * 1.5:
        return float(jds[idx]), float(values[idx])
    y_vertex = a_coef * x_vertex ** 2 + b_coef * x_vertex + c_coef
    return float(jds[idx] + x_vertex), float(y_vertex)


def _osculating_ellipse_points(
    rel_pos: np.ndarray, rel_vel: np.ndarray, n_points: int = 361
) -> np.ndarray:
    """Full osculating ellipse (AU, ecliptic) of one integrated body.

    The ellipse is built from the eccentricity vector and angular
    momentum of the given state, so it is the orbit the body is on
    at that instant, drawn whole.
    """
    el = orbital_elements(rel_pos, rel_vel, MU_SUN)
    a = float(el["a"])
    e = float(el["e"])
    if not (a > 0.0 and 0.0 <= e < 1.0):
        raise ValueError(f"osculating ellipse needs a bound orbit, got a={a}, e={e}")
    e_vec = np.asarray(el["e_vec"], dtype=np.float64)
    h_vec = np.asarray(el["h"], dtype=np.float64)
    p_hat = e_vec / np.linalg.norm(e_vec)
    h_hat = h_vec / np.linalg.norm(h_vec)
    q_hat = np.cross(h_hat, p_hat)
    nu = np.linspace(0.0, 2.0 * np.pi, n_points)
    r = a * (1.0 - e * e) / (1.0 + e * np.cos(nu))
    pts = (r * np.cos(nu))[:, None] * p_hat[None, :] + (r * np.sin(nu))[:, None] * q_hat[None, :]
    return pts


def comet_state_at_jd(cfg: Any, jd: float) -> tuple[np.ndarray, np.ndarray]:
    """Heliocentric ecliptic state of the comet at jd from its SBDB elements."""
    prop = propagate_hyperbolic(
        eccentricity=float(cfg.eccentricity),
        perihelion_au=float(cfg.perihelion_au),
        t_days=np.array([float(jd) - float(cfg.perihelion_jd)], dtype=np.float64),
    )
    rot = _rotation_matrix(
        float(cfg.node_deg), float(cfg.inclination_deg), float(cfg.arg_peri_deg)
    )
    pos = rot @ np.asarray(prop["pos_au"][0], dtype=np.float64)
    vel = rot @ np.asarray(prop["vel_au_yr"][0], dtype=np.float64)
    return pos, vel


def bake_mars_flyby(
    spec: Any,
    out_path: Path,
    resolved_data: Path,
    time_curve: dict[str, Any],
    npz_payload: dict[str, Any],
    summary: dict[str, Any],
) -> None:
    """Fill npz_payload and summary for a mars_flyby film."""
    cfg = spec.subjects.mars_flyby
    if cfg is None:
        raise ValueError("mars_flyby films must declare subjects.mars_flyby")
    units_per_phys = float(spec.scale_map.units_per_phys)
    tp_jd = float(cfg.perihelion_jd)
    half_days = float(cfg.window_half_days)
    start_jd = tp_jd - half_days
    end_jd = tp_jd + half_days

    t_yr: np.ndarray = time_curve["t_yr"]
    t_sec: np.ndarray = time_curve["t_sec"]
    n_frames = len(t_yr)
    span_days = float(t_yr[-1] - t_yr[0]) * DAYS_PER_JULIAN_YR + float(
        time_curve["rate_yr_per_sec"][-1]
    ) / float(spec.fps) * DAYS_PER_JULIAN_YR
    if abs(span_days - 2.0 * half_days) > 0.2:
        raise ValueError(
            f"clock span {span_days:.3f} days does not match the declared "
            f"window of {2.0 * half_days:.1f} days"
        )
    jd_frame = start_jd + (t_yr - t_yr[0]) * DAYS_PER_JULIAN_YR
    days_per_sec = float(time_curve["rate_yr_per_sec"][0]) * DAYS_PER_JULIAN_YR

    # --- Initial states at the window start (ecliptic J2000 frame). ---
    jpl = JPLEphemeris(resolved_data / "de421.bsp")
    try:
        mars_pos_eq, mars_vel_eq = jpl.state_heliocentric("Mars", jd=start_jd)
        earth_pos_eq, earth_vel_eq = jpl.state_heliocentric("Earth", jd=start_jd)
    finally:
        jpl.close()
    mars_pos0 = ecliptic_rotate(mars_pos_eq)
    mars_vel0 = ecliptic_rotate(mars_vel_eq)
    earth_pos0 = ecliptic_rotate(earth_pos_eq)
    earth_vel0 = ecliptic_rotate(earth_vel_eq)
    comet_pos0, comet_vel0 = comet_state_at_jd(cfg, start_jd)

    # --- Dense grid and N-body integration. ---
    n_dense = int(np.ceil((end_jd - start_jd) / DENSE_STEP_DAYS)) + 1
    dense_jd = start_jd + np.arange(n_dense, dtype=np.float64) * DENSE_STEP_DAYS
    dense_t_yr = (dense_jd - start_jd) / DAYS_PER_JULIAN_YR
    dense_t_sec = (dense_jd - start_jd) / days_per_sec
    frame_t_yr = t_yr - t_yr[0]
    t_union = np.union1d(frame_t_yr, dense_t_yr)
    frame_idx = np.searchsorted(t_union, frame_t_yr)
    dense_idx = np.searchsorted(t_union, dense_t_yr)
    if not np.allclose(t_union[frame_idx], frame_t_yr):
        raise ValueError("frame times missing from integration grid")
    if not np.allclose(t_union[dense_idx], dense_t_yr):
        raise ValueError("dense times missing from integration grid")

    pos0 = np.stack(
        [np.zeros(3), mars_pos0, earth_pos0, comet_pos0], axis=0
    ).astype(np.float64)
    vel0 = np.stack(
        [np.zeros(3), mars_vel0, earth_vel0, comet_vel0], axis=0
    ).astype(np.float64)
    masses = np.array(
        [
            1.0,
            float(PLANET_MASSES_MSUN["Mars"]),
            float(PLANET_MASSES_MSUN["Earth"]),
            COMET_MASS_MSUN,
        ],
        dtype=np.float64,
    )
    sim = ias15_nbody(
        pos0, vel0, masses, t_union,
        G=G_AU_YR_MSUN, rtol=1e-12, atol=1e-14,
    )
    pos_all = np.asarray(sim["pos"], dtype=np.float64)  # (T, 4, 3) AU, ecliptic
    vel_all = np.asarray(sim["vel"], dtype=np.float64)  # (T, 4, 3) AU/yr
    energy_drift = float(sim["max_energy_drift"])
    angmom_drift = float(sim["max_angmom_drift"])

    def _rel_states(idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        sun_p = pos_all[idx, 0, :]
        sun_v = vel_all[idx, 0, :]
        helio_p = pos_all[idx] - sun_p[:, None, :]
        helio_v = vel_all[idx] - sun_v[:, None, :]
        return helio_p, helio_v

    frame_pos, frame_vel = _rel_states(frame_idx)  # (F, 4, 3)
    dense_pos, dense_vel = _rel_states(dense_idx)  # (D, 4, 3)

    # --- Measured truth from the dense integration. ---
    dense_comet = dense_pos[:, 3, :]
    dense_mars = dense_pos[:, 1, :]
    dense_earth = dense_pos[:, 2, :]
    dense_r = np.linalg.norm(dense_comet, axis=1)
    dense_speed = np.linalg.norm(dense_vel[:, 3, :], axis=1) / KMS_TO_AU_PER_YR
    dense_mars_dist = np.linalg.norm(dense_comet - dense_mars, axis=1)
    dense_earth_dist = np.linalg.norm(dense_comet - dense_earth, axis=1)

    peri_jd, peri_au = _refined_min(dense_jd, dense_r)
    mars_jd, mars_min_au = _refined_min(dense_jd, dense_mars_dist)
    earth_jd, earth_min_au = _refined_min(dense_jd, dense_earth_dist)
    i_peri = int(np.argmin(dense_r))
    peak_speed = float(dense_speed[i_peri])
    days_inside_2au = float(np.count_nonzero(dense_r < 2.0) * DENSE_STEP_DAYS)

    # Osculating elements of the comet at perihelion: the measured
    # eccentricity and excess speed of the integrated orbit.
    el_peri = orbital_elements(dense_pos[i_peri, 3, :], dense_vel[i_peri, 3, :], MU_SUN)
    ecc_measured = float(el_peri["e"])
    a_measured = float(el_peri["a"])
    excess_speed = float(np.sqrt(MU_SUN / abs(a_measured)) / KMS_TO_AU_PER_YR)
    excess_expected = float(np.sqrt(MU_SUN / abs(float(cfg.semi_major_au))) / KMS_TO_AU_PER_YR)

    # Hard truth checks against the published encounter (see the
    # module docstring). A failure here is a wrong bake, not a
    # rounding difference, and it stops the build.
    if abs(mars_min_au - PUBLISHED_MARS_MIN_AU) > PUBLISHED_MARS_MIN_TOL_AU:
        raise ValueError(
            f"measured Mars closest approach {mars_min_au:.4f} AU differs from "
            f"published {PUBLISHED_MARS_MIN_AU} AU by more than {PUBLISHED_MARS_MIN_TOL_AU}"
        )
    if abs(mars_jd - PUBLISHED_MARS_MIN_JD) > ENCOUNTER_DATE_TOL_DAYS + 1.0:
        raise ValueError(
            f"measured Mars closest approach on JD {mars_jd:.2f} is more than "
            f"about {ENCOUNTER_DATE_TOL_DAYS:.0f} days from 3 October 2025"
        )
    if abs(earth_min_au - PUBLISHED_EARTH_MIN_AU) > PUBLISHED_EARTH_MIN_TOL_AU:
        raise ValueError(
            f"measured Earth closest approach {earth_min_au:.4f} AU differs from "
            f"published {PUBLISHED_EARTH_MIN_AU} AU by more than {PUBLISHED_EARTH_MIN_TOL_AU}"
        )
    if abs(earth_jd - PUBLISHED_EARTH_MIN_JD) > ENCOUNTER_DATE_TOL_DAYS + 1.0:
        raise ValueError(
            f"measured Earth closest approach on JD {earth_jd:.2f} is more than "
            f"about {ENCOUNTER_DATE_TOL_DAYS:.0f} days from 19 December 2025"
        )
    if abs(peri_au - float(cfg.perihelion_au)) > 0.005:
        raise ValueError(
            f"measured perihelion {peri_au:.4f} AU differs from the SBDB "
            f"{float(cfg.perihelion_au)} AU by more than 0.005"
        )
    if abs(peri_jd - tp_jd) > 1.0:
        raise ValueError(
            f"measured perihelion on JD {peri_jd:.2f} is more than a day "
            f"from the SBDB perihelion time {tp_jd}"
        )
    if abs(ecc_measured - float(cfg.eccentricity)) > 0.02:
        raise ValueError(
            f"measured eccentricity {ecc_measured:.4f} differs from the SBDB "
            f"{float(cfg.eccentricity)} by more than 0.02"
        )
    if abs(excess_speed - excess_expected) > 0.3:
        raise ValueError(
            f"measured excess speed {excess_speed:.2f} km/s differs from the "
            f"elements value {excess_expected:.2f} km/s by more than 0.3"
        )
    if energy_drift > 1e-4 or angmom_drift > 1e-4:
        raise ValueError(
            f"integrator drift too large: energy {energy_drift:.3e}, angmom {angmom_drift:.3e}"
        )

    mars_min_mkm = mars_min_au * AU_TO_KM / 1.0e6
    mars_min_t_sec = (mars_jd - start_jd) / days_per_sec
    earth_min_t_sec = (earth_jd - start_jd) / days_per_sec
    peri_t_sec = (peri_jd - start_jd) / days_per_sec

    # --- Display mapping: one linear factor, Sun at the origin. ---
    frame_scene = frame_pos * units_per_phys
    dense_scene = dense_pos * units_per_phys
    mars_orbit_scene = _osculating_ellipse_points(mars_pos0, mars_vel0) * units_per_phys
    earth_orbit_scene = _osculating_ellipse_points(earth_pos0, earth_vel0) * units_per_phys

    frame_r = np.linalg.norm(frame_pos[:, 3, :], axis=1)
    frame_speed = np.linalg.norm(frame_vel[:, 3, :], axis=1) / KMS_TO_AU_PER_YR
    frame_mars_dist = np.linalg.norm(frame_pos[:, 3, :] - frame_pos[:, 1, :], axis=1)
    frame_earth_dist = np.linalg.norm(frame_pos[:, 3, :] - frame_pos[:, 2, :], axis=1)
    date_text_frame = np.asarray([_date_text(jd) for jd in jd_frame])
    body_radii = np.array(
        [
            float(cfg.sun_radius_units),
            float(cfg.mars_radius_units),
            float(cfg.earth_radius_units),
            float(cfg.comet_radius_units),
        ],
        dtype=np.float64,
    )

    npz_payload.update(
        {
            "body_names": np.asarray(BODY_NAMES),
            "body_xyz": frame_scene,
            "body_radius_units": body_radii,
            "planet_names": np.asarray(BODY_NAMES),
            "planet_scene_xyz": frame_scene,
            "sun_scene_xyz": frame_scene[:, 0, :],
            "mars_scene_xyz": frame_scene[:, 1, :],
            "earth_scene_xyz": frame_scene[:, 2, :],
            "comet_scene_xyz": frame_scene[:, 3, :],
            "dense_t_yr": dense_t_yr,
            "dense_jd": dense_jd,
            "dense_body_xyz": dense_scene,
            "dense_comet_scene_xyz": dense_scene[:, 3, :],
            "mars_orbit_scene_xyz": mars_orbit_scene,
            "earth_orbit_scene_xyz": earth_orbit_scene,
            "jd_frame": jd_frame,
            "date_text_frame": date_text_frame,
            "dist_sun_au_frame": frame_r,
            "speed_kms_frame": frame_speed,
            "mars_dist_au_frame": frame_mars_dist,
            "earth_dist_au_frame": frame_earth_dist,
            "perihelion_au": np.asarray(peri_au, dtype=np.float64),
            "perihelion_jd": np.asarray(peri_jd, dtype=np.float64),
            "perihelion_t_sec": np.asarray(peri_t_sec, dtype=np.float64),
            "perihelion_date_text": np.asarray(_date_text(peri_jd)),
            "perihelion_date_long": np.asarray(_date_long(peri_jd)),
            "peak_speed_kms": np.asarray(peak_speed, dtype=np.float64),
            "excess_speed_kms": np.asarray(excess_speed, dtype=np.float64),
            "eccentricity_measured": np.asarray(ecc_measured, dtype=np.float64),
            "semi_major_au_measured": np.asarray(a_measured, dtype=np.float64),
            "mars_min_au": np.asarray(mars_min_au, dtype=np.float64),
            "mars_min_mkm": np.asarray(mars_min_mkm, dtype=np.float64),
            "mars_min_jd": np.asarray(mars_jd, dtype=np.float64),
            "mars_min_t_sec": np.asarray(mars_min_t_sec, dtype=np.float64),
            "mars_min_date_text": np.asarray(_date_text(mars_jd)),
            "mars_min_date_long": np.asarray(_date_long(mars_jd)),
            "earth_min_au": np.asarray(earth_min_au, dtype=np.float64),
            "earth_min_jd": np.asarray(earth_jd, dtype=np.float64),
            "earth_min_t_sec": np.asarray(earth_min_t_sec, dtype=np.float64),
            "earth_min_date_text": np.asarray(_date_text(earth_jd)),
            "earth_min_date_long": np.asarray(_date_long(earth_jd)),
            "days_inside_2au": np.asarray(days_inside_2au, dtype=np.float64),
            "window_start_jd": np.asarray(start_jd, dtype=np.float64),
            "window_end_jd": np.asarray(end_jd, dtype=np.float64),
            "sun_radius_units": np.asarray(float(cfg.sun_radius_units), dtype=np.float64),
            "mars_radius_units": np.asarray(float(cfg.mars_radius_units), dtype=np.float64),
            "earth_radius_units": np.asarray(float(cfg.earth_radius_units), dtype=np.float64),
            "comet_radius_units": np.asarray(float(cfg.comet_radius_units), dtype=np.float64),
            "energy_drift_max": np.asarray(energy_drift, dtype=np.float64),
            "angmom_drift_max": np.asarray(angmom_drift, dtype=np.float64),
        }
    )

    summary["energy_drift_max"] = energy_drift
    summary["angmom_drift_max"] = angmom_drift
    summary["mars_flyby"] = {
        "comet": str(cfg.comet),
        "elements_source": "JPL Small-Body Database, C/2025 N1 (ATLAS), orbit 55",
        "eccentricity_elements": float(cfg.eccentricity),
        "eccentricity_measured": round(ecc_measured, 5),
        "perihelion_au_elements": float(cfg.perihelion_au),
        "perihelion_au_measured": round(peri_au, 5),
        "perihelion_jd_measured": round(peri_jd, 3),
        "perihelion_date": _date_long(peri_jd),
        "perihelion_t_sec": round(float(peri_t_sec), 3),
        "peak_speed_kms": round(peak_speed, 2),
        "excess_speed_kms": round(excess_speed, 2),
        "mars_min_au": round(mars_min_au, 4),
        "mars_min_mkm": round(mars_min_mkm, 1),
        "mars_min_jd": round(mars_jd, 3),
        "mars_min_date": _date_long(mars_jd),
        "mars_min_t_sec": round(float(mars_min_t_sec), 3),
        "earth_min_au": round(earth_min_au, 4),
        "earth_min_jd": round(earth_jd, 3),
        "earth_min_date": _date_long(earth_jd),
        "earth_min_t_sec": round(float(earth_min_t_sec), 3),
        "days_inside_2au": round(days_inside_2au, 1),
        "window_start_jd": start_jd,
        "window_end_jd": end_jd,
        "span_days": round(float(span_days), 3),
        "days_per_sec": round(float(days_per_sec), 4),
        "energy_drift_max": energy_drift,
        "angmom_drift_max": angmom_drift,
        "dense_samples": int(len(dense_jd)),
        "dense_step_days": DENSE_STEP_DAYS,
        "units_per_au": float(units_per_phys),
    }
    summary["credits"].append(
        "Comet orbit: NASA JPL Small-Body Database (C/2025 N1 (ATLAS), orbit 55)."
    )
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

    # Frame manifest: the camera holds on the Sun while the comet
    # runs its passage; the clock shows the calendar date.
    anchor_map = {
        "focus": np.zeros(3, dtype=np.float64),
        "sun": frame_scene[:, 0, :],
        "mars": frame_scene[:, 1, :],
        "earth": frame_scene[:, 2, :],
        "comet": frame_scene[:, 3, :],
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
        sun_scene_xyz=frame_scene[:, 0, :],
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
        frame_meta["clock_text"] = str(date_text_frame[idx])
        frame_meta["rate_label"] = _rate_label(float(time_curve["rate_yr_per_sec"][idx]))
    manifest_path = write_frame_manifest(manifest, out_path / "frame_manifest.json")
    summary["frame_manifest_path"] = str(manifest_path)
