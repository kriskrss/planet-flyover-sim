"""Apophis 2029 bake: the 340-metre asteroid's 13 April 2029 pass
inside the geostationary ring, seen from Earth.

Truth method: the Sun, Venus, Earth, the Moon, Mars, Jupiter,
Saturn and 99942 Apophis are integrated as an eight-body system
with the Phase 3 A2 IAS15 integrator (order 15, rtol 1e-12) from
the JPL Small-Body Database solution 220 epoch (JD 2461200.5,
9 June 2026) to the end of a 12-hour window centred on the
closest approach (13 April 2029 15:45 UT to 14 April 2029
03:45 UT). The planets and the Moon start from their NASA JPL
DE421 states at the epoch; Apophis starts from the solution 220
elements at full precision (eccentricity 0.19114923, semi-major
axis 0.92235922 AU, inclination 3.34099688 degrees, node
203.89365142408 degrees, argument of perihelion 126.67957068958
degrees, perihelion time JD 2461042.9192), propagated by exact
Kepler motion to the epoch. Nothing is fitted: the closest
approach distance and time, the two crossings of the
geostationary shell, and the speed at closest approach are all
read from the integrated states on a 0.002-day grid, with the
minimum refined by a parabola through the three samples around
it. The bake checks the measured encounter against the published
values (38,015 km from Earth's centre at 21:45 UT on 13 April
2029, JPL solution 220) and the integrated energy and angular
momentum drift against the Gate B1 tolerance.

The Moon's pull is part of the truth, not a refinement: the same
integration without the Moon misses Earth by about 690,000 km,
because the Moon bends the approach during the final days. The
SBDB elements as the API prints them (three decimals) are not
enough either: propagating from a = 0.922 AU and a 324-day
period misses by about 2,900,000 km, so the bake uses the full
precision elements. The remaining few hundred kilometres of
difference from the published pass are the model's stated limits:
Earth is a point mass (no J2), Mercury, Uranus and Neptune are
not integrated, and the Yarkovsky drift is not modelled.

Display mapping (declared): geocentric ecliptic positions at one
linear factor (0.001 scene units per km, so 1 unit is 1,000 km),
Earth at the origin. The geostationary ring is drawn as a circle
of 42,164 km radius in Earth's equatorial plane. Body disc sizes
are set for visibility and disclosed in SCRIPT.md. Every printed
number is the true value from this bake; only the drawn geometry
is scaled.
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
from sim_core.hyperbolic import _rotation_matrix
from sim_core.integrators import ias15_nbody, orbital_elements
from sim_core.kepler_orbit import propagate_kepler
from sim_core.milkyway import (
    CameraAnchorInterpolator,
    build_frame_manifest,
    load_hyg_slice,
    write_frame_manifest,
)
from sim_core.seasons import OBLIQUITY_DEG, ecliptic_rotate

# Published encounter values (JPL Small-Body Database solution 220;
# NASA Apophis page). The bake must land inside these tolerances or
# it raises.
PUBLISHED_MIN_CENTRE_KM = 38015.0
PUBLISHED_MIN_TOL_KM = 600.0
PUBLISHED_MIN_JD = 2462240.4062962963  # 13 Apr 2029 21:45:04 UT
PUBLISHED_MIN_TOL_DAYS = 0.5 / 24.0
EARTH_RADIUS_KM = 6371.0
GEO_RADIUS_KM = 42164.0
GEO_ALTITUDE_KM = 35786.0
APOPHIS_MASS_MSUN = 1e-18
DENSE_STEP_DAYS = 0.002
COARSE_STEP_DAYS = 2.0
BG_SPHERE_RADIUS_UNITS = 2000.0
MU_SUN = G_AU_YR_MSUN

_MONTH_ABBR = (
    "JAN", "FEB", "MAR", "APR", "MAY", "JUN",
    "JUL", "AUG", "SEP", "OCT", "NOV", "DEC",
)
_MONTH_FULL = (
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
)

BODY_NAMES = ("Sun", "Venus", "Earth", "Moon", "Mars", "Jupiter", "Saturn", "99942 Apophis")
DRAWN_NAMES = ("Earth", "99942 Apophis")


def _date_time_text(jd: float) -> str:
    """Format a Julian date as DD MON YYYY HH:MM UT."""
    t = Time(float(jd), format="jd", scale="utc")
    ymd = t.ymdhms
    return (
        f"{int(ymd.day):02d} {_MONTH_ABBR[int(ymd.month) - 1]} {int(ymd.year)} "
        f"{int(ymd.hour):02d}:{int(ymd.minute):02d} UT"
    )


def _date_long(jd: float) -> str:
    """Format a Julian date as D Month YYYY (UTC)."""
    t = Time(float(jd), format="jd", scale="utc")
    ymd = t.ymdhms
    return f"{int(ymd.day)} {_MONTH_FULL[int(ymd.month) - 1]} {int(ymd.year)}"


def _time_text(jd: float) -> str:
    """Format a Julian date as HH:MM UT."""
    t = Time(float(jd), format="jd", scale="utc")
    ymd = t.ymdhms
    return f"{int(ymd.hour):02d}:{int(ymd.minute):02d} UT"


def _rate_label(rate_yr_per_sec: float) -> str:
    """State the live clock rate in plain words from the true rate."""
    days = float(rate_yr_per_sec) * DAYS_PER_JULIAN_YR
    if days >= 1.0:
        return f"1 SEC = {days:.1f} DAYS"
    hours = days * 24.0
    if hours >= 1.0:
        return f"1 SEC = {hours:.1f} HOURS"
    minutes = hours * 60.0
    return f"1 SEC = {minutes:.0f} MIN"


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


def asteroid_state_at_jd(cfg: Any, jd: float) -> tuple[np.ndarray, np.ndarray]:
    """Heliocentric ecliptic state of Apophis at jd from its SBDB elements.

    Exact Kepler propagation from the perihelion time, rotated from
    the perifocal frame into the ecliptic with the published node,
    inclination and argument of perihelion.
    """
    prop = propagate_kepler(
        semi_major_au=float(cfg.semi_major_au),
        eccentricity=float(cfg.eccentricity),
        period_yr=float(cfg.period_days) / DAYS_PER_JULIAN_YR,
        central_mass_msun=1.0,
        t_yr=np.array([(float(jd) - float(cfg.perihelion_jd)) / DAYS_PER_JULIAN_YR]),
        start_at_apocenter=False,
    )
    rot = _rotation_matrix(
        float(cfg.node_deg), float(cfg.inclination_deg), float(cfg.arg_peri_deg)
    )
    pos = rot @ np.asarray(prop["pos_au"][0], dtype=np.float64)
    vel = rot @ np.asarray(prop["vel_au_yr"][0], dtype=np.float64)
    return pos, vel


def _geo_ring_points(n_points: int = 361) -> np.ndarray:
    """Geostationary ring in ecliptic coords: a circle of 42,164 km
    radius in Earth's equatorial plane, whose normal is Earth's spin
    axis tilted by the obliquity toward ecliptic longitude 90 deg."""
    eps = math.radians(OBLIQUITY_DEG)
    axis = np.array([0.0, math.sin(eps), math.cos(eps)], dtype=np.float64)
    u = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    v = np.cross(axis, u)
    v = v / np.linalg.norm(v)
    theta = np.linspace(0.0, 2.0 * np.pi, n_points)
    pts = GEO_RADIUS_KM * (
        np.cos(theta)[:, None] * u[None, :] + np.sin(theta)[:, None] * v[None, :]
    )
    return pts


def bake_apophis_flyby(
    spec: Any,
    out_path: Path,
    resolved_data: Path,
    time_curve: dict[str, Any],
    npz_payload: dict[str, Any],
    summary: dict[str, Any],
) -> None:
    """Fill npz_payload and summary for an apophis_flyby film."""
    cfg = spec.subjects.apophis_flyby
    if cfg is None:
        raise ValueError("apophis_flyby films must declare subjects.apophis_flyby")
    units_per_phys = float(spec.scale_map.units_per_phys)
    epoch_jd = float(cfg.epoch_jd)
    close_jd = float(cfg.closest_jd)
    half_days = float(cfg.window_half_days)
    start_jd = close_jd - half_days
    end_jd = close_jd + half_days

    t_yr: np.ndarray = time_curve["t_yr"]
    t_sec: np.ndarray = time_curve["t_sec"]
    n_frames = len(t_yr)
    span_days = float(t_yr[-1] - t_yr[0]) * DAYS_PER_JULIAN_YR + float(
        time_curve["rate_yr_per_sec"][-1]
    ) / float(spec.fps) * DAYS_PER_JULIAN_YR
    if abs(span_days - 2.0 * half_days) > 0.01:
        raise ValueError(
            f"clock span {span_days:.3f} days does not match the declared "
            f"window of {2.0 * half_days:.1f} days"
        )
    jd_frame = start_jd + (t_yr - t_yr[0]) * DAYS_PER_JULIAN_YR
    days_per_sec = float(time_curve["rate_yr_per_sec"][0]) * DAYS_PER_JULIAN_YR

    # --- Initial states at the SBDB epoch (ecliptic J2000 frame). ---
    jpl = JPLEphemeris(resolved_data / "de421.bsp")
    try:
        planet_states: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for name in ("Venus", "Earth", "Moon", "Mars", "Jupiter", "Saturn"):
            pos_eq, vel_eq = jpl.state_heliocentric(name, jd=epoch_jd)
            planet_states[name] = (ecliptic_rotate(pos_eq), ecliptic_rotate(vel_eq))
    finally:
        jpl.close()
    apo_pos0, apo_vel0 = asteroid_state_at_jd(cfg, epoch_jd)

    # --- Output grid: coarse from the epoch, dense across the window,
    # and the 900 frame times. The integration runs epoch to window end.
    coarse_jd = np.arange(epoch_jd, start_jd, COARSE_STEP_DAYS)
    dense_jd = start_jd + np.arange(
        int(round(2.0 * half_days / DENSE_STEP_DAYS)) + 1, dtype=np.float64
    ) * DENSE_STEP_DAYS
    all_jd = np.union1d(np.union1d(coarse_jd, dense_jd), jd_frame)
    t_union = (all_jd - epoch_jd) / DAYS_PER_JULIAN_YR
    frame_idx = np.searchsorted(t_union, (jd_frame - epoch_jd) / DAYS_PER_JULIAN_YR)
    dense_idx = np.searchsorted(t_union, (dense_jd - epoch_jd) / DAYS_PER_JULIAN_YR)
    if not np.allclose(t_union[frame_idx], (jd_frame - epoch_jd) / DAYS_PER_JULIAN_YR):
        raise ValueError("frame times missing from integration grid")
    if not np.allclose(t_union[dense_idx], (dense_jd - epoch_jd) / DAYS_PER_JULIAN_YR):
        raise ValueError("dense times missing from integration grid")

    order = ["Sun", "Venus", "Earth", "Moon", "Mars", "Jupiter", "Saturn", "99942 Apophis"]
    pos0 = np.stack(
        [np.zeros(3)]
        + [planet_states[n][0] for n in order[1:-1]]
        + [apo_pos0],
        axis=0,
    ).astype(np.float64)
    vel0 = np.stack(
        [np.zeros(3)]
        + [planet_states[n][1] for n in order[1:-1]]
        + [apo_vel0],
        axis=0,
    ).astype(np.float64)
    masses = np.array(
        [1.0]
        + [float(PLANET_MASSES_MSUN[n]) for n in order[1:-1]]
        + [APOPHIS_MASS_MSUN],
        dtype=np.float64,
    )
    sim = ias15_nbody(
        pos0, vel0, masses, t_union,
        G=G_AU_YR_MSUN, rtol=1e-12, atol=1e-14,
    )
    pos_all = np.asarray(sim["pos"], dtype=np.float64)  # (T, 8, 3) AU, ecliptic
    vel_all = np.asarray(sim["vel"], dtype=np.float64)  # (T, 8, 3) AU/yr
    energy_drift = float(sim["max_energy_drift"])
    angmom_drift = float(sim["max_angmom_drift"])

    def _geo_states(idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        sun_p = pos_all[idx, 0, :]
        sun_v = vel_all[idx, 0, :]
        helio_p = pos_all[idx] - sun_p[:, None, :]
        helio_v = vel_all[idx] - sun_v[:, None, :]
        earth_i = order.index("Earth")
        geo_p = helio_p - helio_p[:, earth_i][:, None, :]
        geo_v = helio_v - helio_v[:, earth_i][:, None, :]
        return geo_p, geo_v

    frame_geo_p, frame_geo_v = _geo_states(frame_idx)  # (F, 8, 3)
    dense_geo_p, dense_geo_v = _geo_states(dense_idx)  # (D, 8, 3)
    apo_i = order.index("99942 Apophis")
    earth_i = order.index("Earth")

    # --- Measured truth from the dense integration. ---
    dense_apo = dense_geo_p[:, apo_i, :]  # AU, geocentric
    dense_apo_vel = dense_geo_v[:, apo_i, :]
    dense_centre_km = np.linalg.norm(dense_apo, axis=1) * AU_TO_KM
    dense_speed = np.linalg.norm(dense_apo_vel, axis=1) / KMS_TO_AU_PER_YR

    min_jd, min_centre_km = _refined_min(dense_jd, dense_centre_km)
    min_alt_km = min_centre_km - EARTH_RADIUS_KM
    i_min = int(np.argmin(dense_centre_km))
    speed_at_min = float(dense_speed[i_min])
    min_t_sec = (min_jd - start_jd) / days_per_sec

    # Geostationary-shell crossings: centre distance equals 42,164 km.
    cross_idx = np.where(np.diff(np.sign(dense_centre_km - GEO_RADIUS_KM)) != 0)[0]
    if len(cross_idx) != 2:
        raise ValueError(
            f"expected exactly 2 GEO-shell crossings, found {len(cross_idx)}"
        )
    cross_jds: list[float] = []
    for k in cross_idx:
        frac = (GEO_RADIUS_KM - dense_centre_km[k]) / (
            dense_centre_km[k + 1] - dense_centre_km[k]
        )
        cross_jds.append(float(dense_jd[k] + frac * (dense_jd[k + 1] - dense_jd[k])))
    geo_inside_minutes = (cross_jds[1] - cross_jds[0]) * 24.0 * 60.0

    # Osculating elements of Apophis about the Sun at the epoch: the
    # integrated state there must be the state the elements declare.
    # The elements are NOT checked at the window start: six hours
    # out, Earth's pull has already bent the osculating ellipse
    # about the Sun (e reads 0.205 there), which is the encounter
    # itself, not a drift.
    helio_apo_epoch = pos_all[0, apo_i, :] - pos_all[0, 0, :]
    helio_apo_vel_epoch = vel_all[0, apo_i, :] - vel_all[0, 0, :]
    el_epoch = orbital_elements(helio_apo_epoch, helio_apo_vel_epoch, MU_SUN)
    ecc_measured = float(el_epoch["e"])
    a_measured = float(el_epoch["a"])

    # Hard truth checks against the published encounter (see the
    # module docstring). A failure here is a wrong bake, not a
    # rounding difference, and it stops the build.
    if abs(min_centre_km - PUBLISHED_MIN_CENTRE_KM) > PUBLISHED_MIN_TOL_KM:
        raise ValueError(
            f"measured closest approach {min_centre_km:.0f} km from Earth's centre "
            f"differs from published {PUBLISHED_MIN_CENTRE_KM:.0f} km by more than "
            f"{PUBLISHED_MIN_TOL_KM:.0f} km"
        )
    if abs(min_jd - PUBLISHED_MIN_JD) > PUBLISHED_MIN_TOL_DAYS:
        raise ValueError(
            f"measured closest approach on JD {min_jd:.5f} is more than "
            f"{PUBLISHED_MIN_TOL_DAYS * 24.0:.1f} hours from 21:45 UT on 13 April 2029"
        )
    if abs(ecc_measured - float(cfg.eccentricity)) > 0.0005:
        raise ValueError(
            f"measured eccentricity at epoch {ecc_measured:.5f} differs from "
            f"the SBDB {float(cfg.eccentricity)} by more than 0.0005"
        )
    if abs(a_measured - float(cfg.semi_major_au)) > 0.0005:
        raise ValueError(
            f"measured semi-major axis at epoch {a_measured:.5f} AU differs "
            f"from the SBDB {float(cfg.semi_major_au)} AU by more than 0.0005"
        )
    if energy_drift > 1e-4 or angmom_drift > 1e-4:
        raise ValueError(
            f"integrator drift too large: energy {energy_drift:.3e}, angmom {angmom_drift:.3e}"
        )

    # --- Display mapping: geocentric, one linear factor, Earth at origin. ---
    # Positions integrate in AU; the scale is units per km, so convert first.
    drawn_idx = [earth_i, apo_i]
    frame_scene = frame_geo_p[:, drawn_idx, :] * AU_TO_KM * units_per_phys
    dense_scene = dense_geo_p[:, drawn_idx, :] * AU_TO_KM * units_per_phys
    geo_ring_scene = _geo_ring_points() * units_per_phys

    frame_apo_km = np.linalg.norm(frame_geo_p[:, apo_i, :], axis=1) * AU_TO_KM
    frame_speed = np.linalg.norm(frame_geo_v[:, apo_i, :], axis=1) / KMS_TO_AU_PER_YR
    date_time_text_frame = np.asarray([_date_time_text(jd) for jd in jd_frame])
    body_radii = np.array(
        [float(cfg.earth_radius_units), float(cfg.asteroid_radius_units)],
        dtype=np.float64,
    )

    npz_payload.update(
        {
            "body_names": np.asarray(DRAWN_NAMES),
            "body_xyz": frame_scene,
            "body_radius_units": body_radii,
            "planet_names": np.asarray(DRAWN_NAMES),
            "planet_scene_xyz": frame_scene,
            "earth_scene_xyz": frame_scene[:, 0, :],
            "asteroid_scene_xyz": frame_scene[:, 1, :],
            "dense_t_yr": (dense_jd - epoch_jd) / DAYS_PER_JULIAN_YR,
            "dense_jd": dense_jd,
            "dense_body_xyz": dense_scene,
            "dense_asteroid_scene_xyz": dense_scene[:, 1, :],
            "geo_ring_scene_xyz": geo_ring_scene,
            "jd_frame": jd_frame,
            "date_time_text_frame": date_time_text_frame,
            "dist_earth_km_frame": frame_apo_km,
            "speed_kms_frame": frame_speed,
            "min_centre_km": np.asarray(min_centre_km, dtype=np.float64),
            "min_alt_km": np.asarray(min_alt_km, dtype=np.float64),
            "published_min_centre_km": np.asarray(PUBLISHED_MIN_CENTRE_KM, dtype=np.float64),
            "published_min_alt_km": np.asarray(
                PUBLISHED_MIN_CENTRE_KM - EARTH_RADIUS_KM, dtype=np.float64
            ),
            "min_jd": np.asarray(min_jd, dtype=np.float64),
            "min_t_sec": np.asarray(min_t_sec, dtype=np.float64),
            "min_time_text": np.asarray(_time_text(min_jd)),
            "min_date_long": np.asarray(_date_long(min_jd)),
            "geo_crossing_jd_1": np.asarray(cross_jds[0], dtype=np.float64),
            "geo_crossing_jd_2": np.asarray(cross_jds[1], dtype=np.float64),
            "geo_crossing_time_1": np.asarray(_time_text(cross_jds[0])),
            "geo_crossing_time_2": np.asarray(_time_text(cross_jds[1])),
            "geo_inside_minutes": np.asarray(geo_inside_minutes, dtype=np.float64),
            "speed_at_min_kms": np.asarray(speed_at_min, dtype=np.float64),
            "dist_start_km": np.asarray(float(frame_apo_km[0]), dtype=np.float64),
            "dist_end_km": np.asarray(float(frame_apo_km[-1]), dtype=np.float64),
            "eccentricity_measured": np.asarray(ecc_measured, dtype=np.float64),
            "semi_major_au_measured": np.asarray(a_measured, dtype=np.float64),
            "window_start_jd": np.asarray(start_jd, dtype=np.float64),
            "window_end_jd": np.asarray(end_jd, dtype=np.float64),
            "epoch_jd": np.asarray(epoch_jd, dtype=np.float64),
            "earth_radius_units": np.asarray(float(cfg.earth_radius_units), dtype=np.float64),
            "asteroid_radius_units": np.asarray(float(cfg.asteroid_radius_units), dtype=np.float64),
            "energy_drift_max": np.asarray(energy_drift, dtype=np.float64),
            "angmom_drift_max": np.asarray(angmom_drift, dtype=np.float64),
        }
    )

    summary["energy_drift_max"] = energy_drift
    summary["angmom_drift_max"] = angmom_drift
    summary["apophis_flyby"] = {
        "asteroid": str(cfg.asteroid),
        "elements_source": "JPL Small-Body Database, 99942 Apophis, solution 220 (epoch JD 2461200.5)",
        "eccentricity_elements": float(cfg.eccentricity),
        "eccentricity_measured": round(ecc_measured, 5),
        "semi_major_au_elements": float(cfg.semi_major_au),
        "semi_major_au_measured": round(a_measured, 5),
        "min_centre_km": round(min_centre_km, 1),
        "min_alt_km": round(min_alt_km, 1),
        "min_jd": round(min_jd, 5),
        "min_date": _date_long(min_jd),
        "min_time": _time_text(min_jd),
        "min_t_sec": round(float(min_t_sec), 3),
        "speed_at_min_kms": round(speed_at_min, 2),
        "geo_crossing_1": _date_time_text(cross_jds[0]),
        "geo_crossing_2": _date_time_text(cross_jds[1]),
        "geo_inside_minutes": round(geo_inside_minutes, 1),
        "dist_start_km": round(float(frame_apo_km[0]), 1),
        "dist_end_km": round(float(frame_apo_km[-1]), 1),
        "window_start_jd": start_jd,
        "window_end_jd": end_jd,
        "span_days": round(float(span_days), 4),
        "days_per_sec": round(float(days_per_sec), 5),
        "energy_drift_max": energy_drift,
        "angmom_drift_max": angmom_drift,
        "dense_samples": int(len(dense_jd)),
        "dense_step_days": DENSE_STEP_DAYS,
        "units_per_km": float(units_per_phys),
    }
    summary["credits"].append(
        "Asteroid orbit: NASA JPL Small-Body Database (99942 Apophis, solution 220)."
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

    # Frame manifest: the camera holds on Earth while Apophis runs
    # its 12-hour pass; the clock shows the date and time.
    anchor_map = {
        "focus": np.zeros(3, dtype=np.float64),
        "earth": frame_scene[:, 0, :],
        "apophis": frame_scene[:, 1, :],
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
        frame_meta["clock_text"] = str(date_time_text_frame[idx])
        frame_meta["rate_label"] = _rate_label(float(time_curve["rate_yr_per_sec"][idx]))
    manifest_path = write_frame_manifest(manifest, out_path / "frame_manifest.json")
    summary["frame_manifest_path"] = str(manifest_path)
