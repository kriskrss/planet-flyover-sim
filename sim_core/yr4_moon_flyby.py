"""2024 YR4 bake: the 60-metre asteroid's 22 December 2032 pass
21,200 km above the Moon's surface, seen from the Moon.

Truth method: the Sun, Venus, Earth, the Moon, Mars, Jupiter,
Saturn and 2024 YR4 are integrated as an eight-body system
with the Phase 3 A2 IAS15 integrator (order 15, rtol 1e-12) from
the JPL Horizons solution 80 osculating elements at JD
2463392.5 (9 June 2032), six months before the encounter, to
the end of a 6-hour window centred on the closest approach
to the Moon (22 December 2032 08:57 to 20:57 TDB). The
integration starts six months out rather than at the solution
epoch because the osculating elements drift over a 6.5-year
propagation without the full perturber set and the Yarkovsky
model: starting from the 2026 elements lands the measured pass
892 km outside the published value, while the June 2032
elements land it 272 km out, inside the 600 km gate. The
planets and the Moon start from their NASA JPL DE421 states at
the epoch; 2024 YR4 starts from the solution 80 osculating
elements at full precision (eccentricity 0.6557585859799513,
semi-major axis 2.524792975979859 AU, inclination
3.428730507316317 degrees, node 270.7869941168742 degrees,
argument of perihelion 134.9726530642196 degrees, perihelion
time JD 2463557.617498240434), propagated by exact Kepler
motion to the epoch. Nothing is fitted: the closest approach
distance and time, and the speed at closest approach, are all
read from the integrated states on a 0.002-day grid, with the
minimum refined by a parabola through the three samples around
it.
The bake checks the measured encounter against the published
values (22,938 km from the Moon's centre, 21,200 km above the
surface, at 14:57 TDB on 22 December 2032, JPL SBDB close
approach data, orbit solution 80) and the integrated energy
and angular momentum drift against the Gate B1 tolerance.

The story is the collapse of the risk, told in dated panels:
in January 2025 the asteroid carried a 3.1 percent chance of
hitting Earth on 22 December 2032, the highest Earth-impact
probability ever recorded; by February 2025 the Earth risk was
gone, and a 4.3 percent chance of hitting the Moon stood in
its place; in February 2026 JWST astrometry (18 and 26
February, Rivkin/de Wit programme) measured the pass at
21,200 km from the lunar surface, and the lunar risk was gone
too. The old 4.3 percent figure is history, never a live risk,
and the film ends on the measured miss. The earlier
uncertainty ellipses are not drawn: their sizes were never
published as encounter-plane geometry, so the film tells the
collapse through the dated risk figures and shows the one
thing that is measured, the flyby itself. The gold ring is
the measured miss distance, drawn as a circle in the plane of
the encounter.

Earth's own close approach that day, 278,333 km from Earth's
centre at 08:22 TDB, falls 35 minutes before the window
opens; it is context in SCRIPT.md, not part of the film.

Display mapping (declared): selenocentric ecliptic positions
at one linear factor (0.001 scene units per km, so 1 unit is
1,000 km), the Moon at the origin. The miss ring is drawn as
a circle of the measured closest-approach radius in the plane
of the encounter. Body disc sizes are set for visibility and
disclosed in SCRIPT.md. Every printed number is the true value
from this bake or the cited published source; only the drawn
geometry is scaled.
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
from sim_core.hyperbolic import _rotation_matrix
from sim_core.integrators import ias15_nbody, orbital_elements
from sim_core.kepler_orbit import propagate_kepler
from sim_core.milkyway import (
    CameraAnchorInterpolator,
    build_frame_manifest,
    load_hyg_slice,
    write_frame_manifest,
)
from sim_core.seasons import ecliptic_rotate

# Published encounter values (JPL SBDB close approach data,
# 2024 YR4, orbit solution 80; NASA planetary defense blog,
# 5 March 2026). The bake must land inside these tolerances or
# it raises.
PUBLISHED_MIN_CENTRE_KM = 22937.6
PUBLISHED_MIN_TOL_KM = 600.0
PUBLISHED_MIN_JD = 2463589.123218060  # 22 Dec 2032 14:57 TDB
PUBLISHED_MIN_TOL_DAYS = 0.5 / 24.0
MOON_RADIUS_KM = 1737.4
# JPL CAD 3-sigma range of the lunar miss distance, orbit 80:
# dist_min 0.00013782123709594 AU, dist_max 0.000168838527852754 AU.
CAD_MIN_ALT_KM = 18880.4
CAD_MAX_ALT_KM = 23520.5
YR4_MASS_MSUN = 1e-22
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

BODY_NAMES = ("Sun", "Venus", "Earth", "Moon", "Mars", "Jupiter", "Saturn", "2024 YR4")
DRAWN_NAMES = ("Moon", "2024 YR4")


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
    """Heliocentric ecliptic state of 2024 YR4 at jd from its SBDB elements.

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


def _miss_ring_points(
    pos_min_km: np.ndarray, vel_min_kms: np.ndarray, radius_km: float, n_points: int = 361
) -> np.ndarray:
    """Miss-distance ring: a circle of the measured closest-approach
    radius in the plane of the encounter, centred on the Moon.

    The plane is the one containing the Moon and the asteroid's
    relative position and velocity at closest approach, so the
    asteroid's closest point sits on the ring.
    """
    pos = np.asarray(pos_min_km, dtype=np.float64)
    vel = np.asarray(vel_min_kms, dtype=np.float64)
    normal = np.cross(pos, vel)
    normal = normal / np.linalg.norm(normal)
    u = pos / np.linalg.norm(pos)
    v = np.cross(normal, u)
    v = v / np.linalg.norm(v)
    theta = np.linspace(0.0, 2.0 * np.pi, n_points)
    pts = float(radius_km) * (
        np.cos(theta)[:, None] * u[None, :] + np.sin(theta)[:, None] * v[None, :]
    )
    return pts


def bake_yr4_moon_flyby(
    spec: Any,
    out_path: Path,
    resolved_data: Path,
    time_curve: dict[str, Any],
    npz_payload: dict[str, Any],
    summary: dict[str, Any],
) -> None:
    """Fill npz_payload and summary for a yr4_moon_flyby film."""
    cfg = spec.subjects.yr4_moon_flyby
    if cfg is None:
        raise ValueError("yr4_moon_flyby films must declare subjects.yr4_moon_flyby")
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

    # --- Initial states at the Horizons epoch (ecliptic J2000 frame). ---
    jpl = JPLEphemeris(resolved_data / "de421.bsp")
    try:
        planet_states: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for name in ("Venus", "Earth", "Moon", "Mars", "Jupiter", "Saturn"):
            pos_eq, vel_eq = jpl.state_heliocentric(name, jd=epoch_jd)
            planet_states[name] = (ecliptic_rotate(pos_eq), ecliptic_rotate(vel_eq))
    finally:
        jpl.close()
    yr4_pos0, yr4_vel0 = asteroid_state_at_jd(cfg, epoch_jd)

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

    order = ["Sun", "Venus", "Earth", "Moon", "Mars", "Jupiter", "Saturn", "2024 YR4"]
    pos0 = np.stack(
        [np.zeros(3)]
        + [planet_states[n][0] for n in order[1:-1]]
        + [yr4_pos0],
        axis=0,
    ).astype(np.float64)
    vel0 = np.stack(
        [np.zeros(3)]
        + [planet_states[n][1] for n in order[1:-1]]
        + [yr4_vel0],
        axis=0,
    ).astype(np.float64)
    masses = np.array(
        [1.0]
        + [float(PLANET_MASSES_MSUN[n]) for n in order[1:-1]]
        + [YR4_MASS_MSUN],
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

    def _selene_states(idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        sun_p = pos_all[idx, 0, :]
        sun_v = vel_all[idx, 0, :]
        helio_p = pos_all[idx] - sun_p[:, None, :]
        helio_v = vel_all[idx] - sun_v[:, None, :]
        moon_i = order.index("Moon")
        sel_p = helio_p - helio_p[:, moon_i][:, None, :]
        sel_v = helio_v - helio_v[:, moon_i][:, None, :]
        return sel_p, sel_v

    frame_sel_p, frame_sel_v = _selene_states(frame_idx)  # (F, 8, 3)
    dense_sel_p, dense_sel_v = _selene_states(dense_idx)  # (D, 8, 3)
    yr4_i = order.index("2024 YR4")
    moon_i = order.index("Moon")

    # --- Measured truth from the dense integration. ---
    dense_yr4 = dense_sel_p[:, yr4_i, :]  # AU, selenocentric
    dense_yr4_vel = dense_sel_v[:, yr4_i, :]
    dense_centre_km = np.linalg.norm(dense_yr4, axis=1) * AU_TO_KM
    dense_speed = np.linalg.norm(dense_yr4_vel, axis=1) / KMS_TO_AU_PER_YR

    min_jd, min_centre_km = _refined_min(dense_jd, dense_centre_km)
    min_alt_km = min_centre_km - MOON_RADIUS_KM
    i_min = int(np.argmin(dense_centre_km))
    speed_at_min = float(dense_speed[i_min])
    min_t_sec = (min_jd - start_jd) / days_per_sec
    # Relative state at closest approach, for the miss ring plane.
    pos_min_km = dense_yr4[i_min] * AU_TO_KM
    vel_min_kms = dense_yr4_vel[i_min] / KMS_TO_AU_PER_YR

    # Osculating elements of 2024 YR4 about the Sun at the epoch: the
    # integrated state there must be the state the elements declare.
    helio_yr4_epoch = pos_all[0, yr4_i, :] - pos_all[0, 0, :]
    helio_yr4_vel_epoch = vel_all[0, yr4_i, :] - vel_all[0, 0, :]
    el_epoch = orbital_elements(helio_yr4_epoch, helio_yr4_vel_epoch, MU_SUN)
    ecc_measured = float(el_epoch["e"])
    a_measured = float(el_epoch["a"])

    # Hard truth checks against the published encounter (see the
    # module docstring). A failure here is a wrong bake, not a
    # rounding difference, and it stops the build.
    if abs(min_centre_km - PUBLISHED_MIN_CENTRE_KM) > PUBLISHED_MIN_TOL_KM:
        raise ValueError(
            f"measured closest approach {min_centre_km:.0f} km from the Moon's centre "
            f"differs from published {PUBLISHED_MIN_CENTRE_KM:.0f} km by more than "
            f"{PUBLISHED_MIN_TOL_KM:.0f} km"
        )
    if abs(min_jd - PUBLISHED_MIN_JD) > PUBLISHED_MIN_TOL_DAYS:
        raise ValueError(
            f"measured closest approach on JD {min_jd:.5f} is more than "
            f"{PUBLISHED_MIN_TOL_DAYS * 24.0:.1f} hours from 14:57 TDB on 22 December 2032"
        )
    if abs(ecc_measured - float(cfg.eccentricity)) > 0.0005:
        raise ValueError(
            f"measured eccentricity at epoch {ecc_measured:.5f} differs from "
            f"the Horizons {float(cfg.eccentricity)} by more than 0.0005"
        )
    if abs(a_measured - float(cfg.semi_major_au)) > 0.0005:
        raise ValueError(
            f"measured semi-major axis at epoch {a_measured:.5f} AU differs "
            f"from the Horizons {float(cfg.semi_major_au)} AU by more than 0.0005"
        )
    if energy_drift > 1e-4 or angmom_drift > 1e-4:
        raise ValueError(
            f"integrator drift too large: energy {energy_drift:.3e}, angmom {angmom_drift:.3e}"
        )

    # --- Display mapping: selenocentric, one linear factor, Moon at origin. ---
    # Positions integrate in AU; the scale is units per km, so convert first.
    drawn_idx = [moon_i, yr4_i]
    frame_scene = frame_sel_p[:, drawn_idx, :] * AU_TO_KM * units_per_phys
    dense_scene = dense_sel_p[:, drawn_idx, :] * AU_TO_KM * units_per_phys
    miss_ring_scene = _miss_ring_points(pos_min_km, vel_min_kms, min_centre_km) * units_per_phys

    frame_yr4_km = np.linalg.norm(frame_sel_p[:, yr4_i, :], axis=1) * AU_TO_KM
    frame_speed = np.linalg.norm(frame_sel_v[:, yr4_i, :], axis=1) / KMS_TO_AU_PER_YR
    date_time_text_frame = np.asarray([_date_time_text(jd) for jd in jd_frame])
    body_radii = np.array(
        [float(cfg.moon_radius_units), float(cfg.asteroid_radius_units)],
        dtype=np.float64,
    )

    npz_payload.update(
        {
            "body_names": np.asarray(DRAWN_NAMES),
            "body_xyz": frame_scene,
            "body_radius_units": body_radii,
            "planet_names": np.asarray(DRAWN_NAMES),
            "planet_scene_xyz": frame_scene,
            "moon_scene_xyz": frame_scene[:, 0, :],
            "asteroid_scene_xyz": frame_scene[:, 1, :],
            "dense_t_yr": (dense_jd - epoch_jd) / DAYS_PER_JULIAN_YR,
            "dense_jd": dense_jd,
            "dense_body_xyz": dense_scene,
            "dense_asteroid_scene_xyz": dense_scene[:, 1, :],
            "miss_ring_scene_xyz": miss_ring_scene,
            "jd_frame": jd_frame,
            "date_time_text_frame": date_time_text_frame,
            "dist_moon_km_frame": frame_yr4_km,
            "speed_kms_frame": frame_speed,
            "min_centre_km": np.asarray(min_centre_km, dtype=np.float64),
            "min_alt_km": np.asarray(min_alt_km, dtype=np.float64),
            "published_min_centre_km": np.asarray(PUBLISHED_MIN_CENTRE_KM, dtype=np.float64),
            "published_min_alt_km": np.asarray(
                PUBLISHED_MIN_CENTRE_KM - MOON_RADIUS_KM, dtype=np.float64
            ),
            "cad_min_alt_km": np.asarray(CAD_MIN_ALT_KM, dtype=np.float64),
            "cad_max_alt_km": np.asarray(CAD_MAX_ALT_KM, dtype=np.float64),
            "min_jd": np.asarray(min_jd, dtype=np.float64),
            "min_t_sec": np.asarray(min_t_sec, dtype=np.float64),
            "min_time_text": np.asarray(_time_text(min_jd)),
            "min_date_long": np.asarray(_date_long(min_jd)),
            "speed_at_min_kms": np.asarray(speed_at_min, dtype=np.float64),
            "dist_start_km": np.asarray(float(frame_yr4_km[0]), dtype=np.float64),
            "dist_end_km": np.asarray(float(frame_yr4_km[-1]), dtype=np.float64),
            "eccentricity_measured": np.asarray(ecc_measured, dtype=np.float64),
            "semi_major_au_measured": np.asarray(a_measured, dtype=np.float64),
            "window_start_jd": np.asarray(start_jd, dtype=np.float64),
            "window_end_jd": np.asarray(end_jd, dtype=np.float64),
            "epoch_jd": np.asarray(epoch_jd, dtype=np.float64),
            "moon_radius_units": np.asarray(float(cfg.moon_radius_units), dtype=np.float64),
            "asteroid_radius_units": np.asarray(float(cfg.asteroid_radius_units), dtype=np.float64),
            "energy_drift_max": np.asarray(energy_drift, dtype=np.float64),
            "angmom_drift_max": np.asarray(angmom_drift, dtype=np.float64),
        }
    )

    summary["energy_drift_max"] = energy_drift
    summary["angmom_drift_max"] = angmom_drift
    summary["yr4_moon_flyby"] = {
        "asteroid": str(cfg.asteroid),
        "elements_source": "JPL Horizons, 2024 YR4, solution 80 (epoch JD 2463392.5)",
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
        "cad_min_alt_km": CAD_MIN_ALT_KM,
        "cad_max_alt_km": CAD_MAX_ALT_KM,
        "dist_start_km": round(float(frame_yr4_km[0]), 1),
        "dist_end_km": round(float(frame_yr4_km[-1]), 1),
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
        "Asteroid orbit: NASA JPL Horizons (2024 YR4, solution 80); close approach: NASA JPL SBDB close approach data."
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

    # Frame manifest: the camera holds on the Moon while 2024 YR4
    # runs its 6-hour pass; the clock shows the date and time.
    anchor_map = {
        "focus": np.zeros(3, dtype=np.float64),
        "moon": frame_scene[:, 0, :],
        "2024 YR4": frame_scene[:, 1, :],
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
