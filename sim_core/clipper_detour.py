"""Europa Clipper detour bake: the 2.9-billion-km route to Jupiter, drawn
as three patched-conic Lambert legs through the published waypoints.

Truth method: the Sun, Earth, Mars and Jupiter run their true NASA JPL
DE421 heliocentric states at every frame. Europa Clipper flies three
heliocentric Lambert transfer ellipses, one per leg, solved from the
published waypoint positions and dates:

  leg 1  Earth -> Mars    launch 14 Oct 2024 16:06 UTC to Mars assist 1 Mar 2025
  leg 2  Mars -> Earth    Mars assist to Earth assist 3 Dec 2026 20:14 UTC
  leg 3  Earth -> Jupiter Earth assist to Jupiter arrival 1 Apr 2030

Each leg is the prograde (counter-clockwise), zero-revolution Lambert
root: the single-sweep ellipse through both waypoints in the published
flight time. The roots are found by scanning the universal-variable
time equation, not by Newton from zero, because the Mars-to-Earth leg
has three roots and only one is the flown shape (the others dive
inside Mercury's orbit or loop more than once). The bake checks the
chosen roots hard: every leg must end within 1 km of its waypoint,
stay on a zero-revolution ellipse, keep perihelion outside 0.8 AU,
and the three legs together must total within 5 percent of the
published 2.9-billion-km route.

What this reconstruction is not: the flown ephemeris. The real
trajectory carries a deep-space maneuver between the assists, and
the assist altitudes themselves (Mars 884 km, Earth 3,228 km) are
planet-frame close approaches that a heliocentric patched conic
cannot reproduce. Those altitudes are published facts carried in
the HUD cards and SCRIPT.md, not derived here. The Earth-assist
altitude was re-checked against NASA's live report at build time
(10 Dec 2026): 2,006 miles (3,228 km) at 3:14 p.m. EST, 3 Dec 2026,
west of Africa, spacecraft healthy. Both assists are past events
in this film, not upcoming ones.

Display mapping (declared): heliocentric ecliptic positions at one
linear factor (units_per_phys scene units per AU), the Sun at the
origin. Planet orbit rings are the planets' true DE421 paths over
one orbital period from the launch date. Body disc sizes are set
for visibility and disclosed in SCRIPT.md. Every printed number is
the true value from this bake or the cited published source.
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
)
from sim_core.milkyway import (
    CameraAnchorInterpolator,
    build_frame_manifest,
    load_hyg_slice,
    write_frame_manifest,
)
from sim_core.seasons import ecliptic_rotate

# Published route length (NASA: 1.8 billion miles / 2.9 billion km).
# The bake must land inside this tolerance or it raises.
PUBLISHED_ROUTE_KM = 2.9e9
PUBLISHED_ROUTE_TOL_FRAC = 0.05
DENSE_STEP_DAYS = 0.5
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

BODY_NAMES = ("Sun", "Earth", "Mars", "Jupiter", "Europa Clipper")
PLANET_NAMES = ("Sun", "Earth", "Mars", "Jupiter")


def _date_text(jd: float) -> str:
    """Format a Julian date as DD MON YYYY (UTC)."""
    t = Time(float(jd), format="jd", scale="utc")
    return f"{t.datetime.day:02d} {_MONTH_ABBR[t.datetime.month - 1]} {t.datetime.year}"


def _date_long(jd: float) -> str:
    """Format a Julian date as D Month YYYY (UTC)."""
    t = Time(float(jd), format="jd", scale="utc")
    return f"{t.datetime.day} {_MONTH_FULL[t.datetime.month - 1]} {t.datetime.year}"


def _rate_label(rate_yr_per_sec: float) -> str:
    """Format a clock rate as DAYS / SEC for the HUD rate line."""
    return f"{float(rate_yr_per_sec) * DAYS_PER_JULIAN_YR:.1f} DAYS / SEC"


# --- Universal-variable Lambert solver (Bate, Mueller & White). ---

def _stumpff_c(z: float) -> float:
    if z > 1e-8:
        return (1.0 - math.cos(math.sqrt(z))) / z
    if z < -1e-8:
        return (math.cosh(math.sqrt(-z)) - 1.0) / (-z)
    return 0.5 - z / 24.0 + z * z / 720.0


def _stumpff_s(z: float) -> float:
    if z > 1e-8:
        s = math.sqrt(z)
        return (s - math.sin(s)) / (s ** 3)
    if z < -1e-8:
        s = math.sqrt(-z)
        return (math.sinh(s) - s) / (s ** 3)
    return 1.0 / 6.0 - z / 120.0 + z * z / 5040.0


def _lambert_dt(z: float, r1n: float, r2n: float, a_param: float, mu: float) -> float | None:
    c = _stumpff_c(z)
    s = _stumpff_s(z)
    y = r1n + r2n + a_param * (z * s - 1.0) / math.sqrt(c)
    if y < 0:
        return None
    x = math.sqrt(y / c)
    return (x ** 3 * s + a_param * math.sqrt(y)) / math.sqrt(mu)


def _lambert_roots(r1: np.ndarray, r2: np.ndarray, dt_yr: float, mu: float = MU_SUN) -> list[dict[str, Any]]:
    """Every root of the Lambert time equation for both transfer senses.

    Each root is one (transfer-angle, z) pair that flies r1 -> r2 in
    dt_yr: the departure velocity, semi-major axis, eccentricity and
    the heliocentric longitude swept, in degrees. The caller picks
    the physically sensible root; this function only enumerates.
    """
    r1n = float(np.linalg.norm(r1))
    r2n = float(np.linalg.norm(r2))
    cos_dnu = min(1.0, max(-1.0, float(np.dot(r1, r2) / (r1n * r2n))))
    dnu_ccw = math.acos(cos_dnu)
    if (r1[0] * r2[1] - r1[1] * r2[0]) < 0:
        dnu_ccw = 2.0 * math.pi - dnu_ccw
    roots: list[dict[str, Any]] = []
    for dnu in (dnu_ccw, 2.0 * math.pi - dnu_ccw):
        if dnu < 1e-9 or dnu > 2.0 * math.pi - 1e-9:
            continue
        sin_dnu = math.sin(dnu)
        denom = 1.0 - math.cos(dnu)
        if abs(denom) < 1e-12:
            continue
        a_param = sin_dnu * math.sqrt(r1n * r2n / denom)
        zs = np.concatenate([np.linspace(-50.0, -0.01, 400),
                             np.linspace(0.01, 400.0, 3000)])
        prev_z: float | None = None
        prev_dt: float | None = None
        found: list[float] = []
        for z_val in zs:
            dt_z = _lambert_dt(float(z_val), r1n, r2n, a_param, mu)
            if dt_z is None:
                prev_z, prev_dt = None, None
                continue
            if prev_dt is not None and (prev_dt - dt_yr) * (dt_z - dt_yr) < 0:
                lo, hi = prev_z, float(z_val)
                flo = prev_dt - dt_yr
                for _ in range(100):
                    mid = 0.5 * (lo + hi)
                    fm = _lambert_dt(mid, r1n, r2n, a_param, mu)
                    if fm is None:
                        break
                    if flo * (fm - dt_yr) <= 0:
                        hi = mid
                    else:
                        lo, flo = mid, fm - dt_yr
                found.append(0.5 * (lo + hi))
            prev_z, prev_dt = float(z_val), dt_z
        for z in found:
            c = _stumpff_c(z)
            s = _stumpff_s(z)
            y = r1n + r2n + a_param * (z * s - 1.0) / math.sqrt(c)
            f = 1.0 - y / r1n
            g = a_param * math.sqrt(y / mu)
            gdot = 1.0 - y / r2n
            v1 = (r2 - f * r1) / g
            v2 = (gdot * r2 - r1) / g
            energy = float(np.dot(v1, v1) / 2.0 - mu / r1n)
            a_semi = -mu / (2.0 * energy) if energy < 0 else float("inf")
            e_vec = np.cross(v1, np.cross(r1, v1)) / mu - r1 / r1n
            ecc = float(np.linalg.norm(e_vec))
            period_yr = float(a_semi ** 1.5) if a_semi > 0 else float("inf")
            roots.append({
                "dnu_deg": float(math.degrees(dnu)),
                "prograde": bool(abs(dnu - dnu_ccw) < 1e-9),
                "v1_au_yr": v1,
                "v2_au_yr": v2,
                "a_au": float(a_semi),
                "e": ecc,
                "period_yr": period_yr,
            })
    return roots


def _select_leg_root(roots: list[dict[str, Any]], dt_yr: float, leg_name: str) -> dict[str, Any]:
    """Pick the flown leg: prograde, zero-revolution, lowest eccentricity.

    Prograde means the counter-clockwise sweep (the Solar System turns
    that way). Zero-revolution means the orbital period exceeds the
    flight time, so the leg is a single sweep with no full loop.
    Anything else is a mathematical root, not the flown path.
    """
    cands = [r for r in roots if r["prograde"] and r["period_yr"] > dt_yr]
    if not cands:
        raise ValueError(f"{leg_name}: no prograde zero-revolution Lambert root")
    cands.sort(key=lambda r: (r["e"], r["a_au"]))
    return cands[0]


def _kepler_propagate(r0: np.ndarray, v0: np.ndarray, dt_yr: np.ndarray,
                      mu: float = MU_SUN) -> tuple[np.ndarray, float, float]:
    """Propagate an elliptical state; positions at each dt (AU, ecliptic).

    Mean anomaly is reduced mod 2 pi before solving Kepler's equation,
    so multi-revolution flight times stay exact.
    """
    r0n = float(np.linalg.norm(r0))
    v02 = float(np.dot(v0, v0))
    energy = v02 / 2.0 - mu / r0n
    a = -mu / (2.0 * energy)
    if a <= 0:
        raise ValueError("kepler propagation needs a bound ellipse")
    e_vec = np.cross(v0, np.cross(r0, v0)) / mu - r0 / r0n
    e = float(np.linalg.norm(e_vec))
    p_hat = e_vec / e if e > 1e-9 else r0 / r0n
    h_vec = np.cross(r0, v0)
    h_hat = h_vec / np.linalg.norm(h_vec)
    q_hat = np.cross(h_hat, p_hat)
    cos_e0 = float(np.dot(r0, p_hat)) / a + e
    sin_e0 = float(np.dot(r0, q_hat)) / (a * math.sqrt(1.0 - e * e))
    e0 = math.atan2(sin_e0, cos_e0)
    m0 = e0 - e * math.sin(e0)
    n_mean = math.sqrt(mu / a ** 3)
    out = np.empty((len(dt_yr), 3), dtype=np.float64)
    for idx, dt in enumerate(dt_yr):
        m = (m0 + n_mean * float(dt)) % (2.0 * math.pi)
        ecc_anom = m if e < 0.8 else math.pi
        for _ in range(100):
            f = ecc_anom - e * math.sin(ecc_anom) - m
            fp = 1.0 - e * math.cos(ecc_anom)
            step = f / fp
            ecc_anom -= step
            if abs(step) < 1e-13:
                break
        x_pf = a * (math.cos(ecc_anom) - e)
        y_pf = a * math.sqrt(1.0 - e * e) * math.sin(ecc_anom)
        out[idx] = x_pf * p_hat + y_pf * q_hat
    return out, a, e


def bake_clipper_detour(
    spec: Any,
    out_path: Path,
    resolved_data: Path,
    time_curve: dict[str, Any],
    npz_payload: dict[str, Any],
    summary: dict[str, Any],
) -> None:
    """Fill npz_payload and summary for a clipper_detour film."""
    cfg = spec.subjects.clipper_detour
    if cfg is None:
        raise ValueError("clipper_detour films must declare subjects.clipper_detour")
    units_per_phys = float(spec.scale_map.units_per_phys)

    launch_jd = float(Time(str(cfg.launch_utc), scale="utc").jd)
    mars_jd = float(Time(str(cfg.mars_assist_utc), scale="utc").jd)
    earth_jd = float(Time(str(cfg.earth_assist_utc), scale="utc").jd)
    arrival_jd = float(Time(str(cfg.arrival_utc), scale="utc").jd)

    t_yr: np.ndarray = time_curve["t_yr"]
    t_sec: np.ndarray = time_curve["t_sec"]
    n_frames = len(t_yr)
    span_days = float(t_yr[-1] - t_yr[0]) * DAYS_PER_JULIAN_YR + float(
        time_curve["rate_yr_per_sec"][-1]
    ) / float(spec.fps) * DAYS_PER_JULIAN_YR
    if abs(span_days - (arrival_jd - launch_jd)) > 0.2:
        raise ValueError(
            f"clock span {span_days:.3f} days does not match the declared "
            f"window of {arrival_jd - launch_jd:.1f} days"
        )
    jd_frame = launch_jd + (t_yr - t_yr[0]) * DAYS_PER_JULIAN_YR
    days_per_sec = float(time_curve["rate_yr_per_sec"][0]) * DAYS_PER_JULIAN_YR

    # --- True planet states from DE421, heliocentric ecliptic. ---
    jpl = JPLEphemeris(resolved_data / "de421.bsp")
    try:
        frame_pos = np.zeros((n_frames, 4, 3), dtype=np.float64)
        for f_idx, jd_val in enumerate(jd_frame):
            for b_idx, body in enumerate(("Earth", "Mars", "Jupiter")):
                p_eq, _ = jpl.state_heliocentric(body, jd=float(jd_val))
                frame_pos[f_idx, b_idx + 1, :] = ecliptic_rotate(p_eq)
        waypoint_pos: dict[str, np.ndarray] = {}
        waypoint_vel: dict[str, np.ndarray] = {}
        for body, jd_val in (("Earth", launch_jd), ("Mars", mars_jd),
                             ("Earth", earth_jd), ("Jupiter", arrival_jd)):
            p_eq, v_eq = jpl.state_heliocentric(body, jd=float(jd_val))
            waypoint_pos[(body, jd_val)] = ecliptic_rotate(p_eq)
            waypoint_vel[(body, jd_val)] = ecliptic_rotate(v_eq)
    finally:
        jpl.close()

    r_launch = waypoint_pos[("Earth", launch_jd)]
    r_mars = waypoint_pos[("Mars", mars_jd)]
    r_earth = waypoint_pos[("Earth", earth_jd)]
    r_jup = waypoint_pos[("Jupiter", arrival_jd)]
    v_earth_launch = waypoint_vel[("Earth", launch_jd)]
    v_mars = waypoint_vel[("Mars", mars_jd)]
    v_earth_flyby = waypoint_vel[("Earth", earth_jd)]
    v_jup = waypoint_vel[("Jupiter", arrival_jd)]

    # --- Lambert legs through the published waypoints. ---
    legs = [
        ("leg1_earth_mars", r_launch, r_mars, mars_jd - launch_jd,
         v_earth_launch, v_mars),
        ("leg2_mars_earth", r_mars, r_earth, earth_jd - mars_jd,
         v_mars, v_earth_flyby),
        ("leg3_earth_jupiter", r_earth, r_jup, arrival_jd - earth_jd,
         v_earth_flyby, v_jup),
    ]
    leg_bounds_jd = [launch_jd, mars_jd, earth_jd, arrival_jd]
    leg_info: list[dict[str, Any]] = []
    clipper_frame = np.zeros((n_frames, 3), dtype=np.float64)
    clipper_vel_frame = np.zeros((n_frames, 3), dtype=np.float64)
    dense_parts: list[np.ndarray] = []
    dense_jd_parts: list[np.ndarray] = []
    total_arc_km = 0.0
    for leg_idx, (leg_name, r1, r2, dt_days, v_dep_planet, v_arr_planet) in enumerate(legs):
        dt_yr = dt_days / DAYS_PER_JULIAN_YR
        roots = _lambert_roots(r1, r2, dt_yr)
        root = _select_leg_root(roots, dt_yr, leg_name)
        v1 = np.asarray(root["v1_au_yr"], dtype=np.float64)
        v2 = np.asarray(root["v2_au_yr"], dtype=np.float64)
        if root["e"] >= 0.95:
            raise ValueError(f"{leg_name}: selected root eccentricity {root['e']:.3f} too high")
        # Dense sampling for the trail and the arc-length truth check.
        n_dense = int(math.ceil(dt_days / DENSE_STEP_DAYS)) + 1
        dense_dt = np.linspace(0.0, dt_yr, n_dense)
        dense_pts, a_leg, e_leg = _kepler_propagate(r1, v1, dense_dt)
        dense_jd = leg_bounds_jd[leg_idx] + dense_dt * DAYS_PER_JULIAN_YR
        end_err_km = float(np.linalg.norm(dense_pts[-1] - r2) * AU_TO_KM)
        if end_err_km > 1.0:
            raise ValueError(f"{leg_name}: endpoint error {end_err_km:.1f} km over 1 km")
        rmag = np.linalg.norm(dense_pts, axis=1)
        if float(rmag.min()) < 0.8:
            raise ValueError(f"{leg_name}: perihelion {float(rmag.min()):.2f} AU under 0.8 AU")
        arc_km = float(np.sum(np.linalg.norm(np.diff(dense_pts, axis=0), axis=1)) * AU_TO_KM)
        total_arc_km += arc_km
        # Frame sampling inside this leg's window.
        f_mask = (jd_frame >= leg_bounds_jd[leg_idx] - 1e-9) & (
            jd_frame <= leg_bounds_jd[leg_idx + 1] + 1e-9)
        f_idx = np.nonzero(f_mask)[0]
        f_dt = (jd_frame[f_idx] - leg_bounds_jd[leg_idx]) / DAYS_PER_JULIAN_YR
        f_pts, _, _ = _kepler_propagate(r1, v1, f_dt)
        clipper_frame[f_idx] = f_pts
        # Velocity at frames by finite difference on the dense leg.
        dense_vel = np.gradient(dense_pts, dense_dt, axis=0)
        for k, fi in enumerate(f_idx):
            j = int(np.searchsorted(dense_jd, jd_frame[fi]))
            j = max(1, min(j, len(dense_pts) - 1))
            clipper_vel_frame[fi] = dense_vel[j]
        v_inf_dep = float(np.linalg.norm(v1 - v_dep_planet) / KMS_TO_AU_PER_YR)
        v_inf_arr = float(np.linalg.norm(v2 - v_arr_planet) / KMS_TO_AU_PER_YR)
        leg_info.append({
            "name": leg_name,
            "start_jd": float(leg_bounds_jd[leg_idx]),
            "end_jd": float(leg_bounds_jd[leg_idx + 1]),
            "start_date": _date_long(leg_bounds_jd[leg_idx]),
            "end_date": _date_long(leg_bounds_jd[leg_idx + 1]),
            "duration_days": round(float(dt_days), 2),
            "transfer_angle_deg": round(float(root["dnu_deg"]), 2),
            "semi_major_au": round(float(root["a_au"]), 4),
            "eccentricity": round(float(root["e"]), 4),
            "period_days": round(float(root["period_yr"]) * DAYS_PER_JULIAN_YR, 1),
            "perihelion_au": round(float(rmag.min()), 3),
            "aphelion_au": round(float(rmag.max()), 3),
            "arc_km": round(arc_km, 1),
            "arc_billion_km": round(arc_km / 1e9, 4),
            "endpoint_error_km": round(end_err_km, 3),
            "v_inf_departure_kms": round(v_inf_dep, 2),
            "v_inf_arrival_kms": round(v_inf_arr, 2),
            "departure_speed_kms": round(float(np.linalg.norm(v1)) / KMS_TO_AU_PER_YR, 2),
            "arrival_speed_kms": round(float(np.linalg.norm(v2)) / KMS_TO_AU_PER_YR, 2),
        })
        dense_parts.append(dense_pts)
        dense_jd_parts.append(dense_jd)

    # --- Hard truth checks against the published route. ---
    route_frac_err = abs(total_arc_km - PUBLISHED_ROUTE_KM) / PUBLISHED_ROUTE_KM
    if route_frac_err > PUBLISHED_ROUTE_TOL_FRAC:
        raise ValueError(
            f"reconstructed route {total_arc_km / 1e9:.3f} billion km differs from "
            f"published {PUBLISHED_ROUTE_KM / 1e9:.1f} billion km by "
            f"{100.0 * route_frac_err:.1f}% (tolerance {100.0 * PUBLISHED_ROUTE_TOL_FRAC:.0f}%)"
        )
    # Continuity at the leg joints follows from the per-leg endpoint
    # checks above: every leg ends within 1 km of its waypoint, and
    # the next leg starts from that same waypoint position.
    # Jupiter at the LAUNCH date, not the arrival date: the distance
    # between the two planets on the day Clipper left. (An earlier
    # draft mixed epochs here and reported 943 million km; the
    # same-epoch value is 4.48 AU, 670 million km.)
    jupiter_launch_pos = frame_pos[0, 3, :]
    earth_jup_launch_au = float(np.linalg.norm(jupiter_launch_pos - r_launch))
    earth_jup_launch_mkm = earth_jup_launch_au * AU_TO_KM / 1e6

    # --- Display mapping: one linear factor, Sun at the origin. ---
    frame_scene = np.zeros((n_frames, 5, 3), dtype=np.float64)
    frame_scene[:, 1:4, :] = frame_pos[:, 1:4, :] * units_per_phys
    frame_scene[:, 4, :] = clipper_frame * units_per_phys
    dense_clipper = np.vstack(dense_parts)
    dense_jd_all = np.concatenate(dense_jd_parts)
    dense_t_yr = (dense_jd_all - launch_jd) / DAYS_PER_JULIAN_YR
    dense_scene = dense_clipper * units_per_phys

    # Planet orbit rings: true DE421 paths over one orbital period
    # from the launch date (not osculating ellipses).
    jpl = JPLEphemeris(resolved_data / "de421.bsp")
    try:
        ring_periods = {"Earth": 365.25, "Mars": 686.98, "Jupiter": 4332.59}
        rings: dict[str, np.ndarray] = {}
        for body, period_days in ring_periods.items():
            n_ring = 720
            ring_jd = launch_jd + np.linspace(0.0, period_days, n_ring)
            ring_pts = np.zeros((n_ring, 3), dtype=np.float64)
            for k, jd_val in enumerate(ring_jd):
                p_eq, _ = jpl.state_heliocentric(body, jd=float(jd_val))
                ring_pts[k] = ecliptic_rotate(p_eq)
            rings[body] = ring_pts * units_per_phys
    finally:
        jpl.close()

    frame_r = np.linalg.norm(clipper_frame, axis=1)
    frame_speed = np.linalg.norm(clipper_vel_frame, axis=1) / KMS_TO_AU_PER_YR
    frame_earth_dist = np.linalg.norm(clipper_frame - frame_pos[:, 1, :], axis=1)
    frame_mars_dist = np.linalg.norm(clipper_frame - frame_pos[:, 2, :], axis=1)
    frame_jup_dist = np.linalg.norm(clipper_frame - frame_pos[:, 3, :], axis=1)
    date_text_frame = np.asarray([_date_text(jd) for jd in jd_frame])
    body_radii = np.array(
        [
            float(cfg.sun_radius_units),
            float(cfg.earth_radius_units),
            float(cfg.mars_radius_units),
            float(cfg.jupiter_radius_units),
            float(cfg.clipper_radius_units),
        ],
        dtype=np.float64,
    )
    mars_t_sec = float((mars_jd - launch_jd) / days_per_sec)
    earth_t_sec = float((earth_jd - launch_jd) / days_per_sec)

    npz_payload.update(
        {
            "body_names": np.asarray(BODY_NAMES),
            "body_xyz": frame_scene,
            "body_radius_units": body_radii,
            "planet_names": np.asarray(PLANET_NAMES),
            "planet_scene_xyz": frame_scene[:, 0:4, :],
            "sun_scene_xyz": frame_scene[:, 0, :],
            "earth_scene_xyz": frame_scene[:, 1, :],
            "mars_scene_xyz": frame_scene[:, 2, :],
            "jupiter_scene_xyz": frame_scene[:, 3, :],
            "clipper_scene_xyz": frame_scene[:, 4, :],
            "dense_t_yr": dense_t_yr,
            "dense_jd": dense_jd_all,
            "dense_body_xyz": dense_scene,
            "dense_clipper_scene_xyz": dense_scene,
            "earth_orbit_scene_xyz": rings["Earth"],
            "mars_orbit_scene_xyz": rings["Mars"],
            "jupiter_orbit_scene_xyz": rings["Jupiter"],
            "jd_frame": jd_frame,
            "date_text_frame": date_text_frame,
            "dist_sun_au_frame": frame_r,
            "speed_kms_frame": frame_speed,
            "earth_dist_au_frame": frame_earth_dist,
            "mars_dist_au_frame": frame_mars_dist,
            "jupiter_dist_au_frame": frame_jup_dist,
            "launch_jd": np.asarray(launch_jd, dtype=np.float64),
            "mars_assist_jd": np.asarray(mars_jd, dtype=np.float64),
            "earth_assist_jd": np.asarray(earth_jd, dtype=np.float64),
            "arrival_jd": np.asarray(arrival_jd, dtype=np.float64),
            "mars_assist_t_sec": np.asarray(mars_t_sec, dtype=np.float64),
            "earth_assist_t_sec": np.asarray(earth_t_sec, dtype=np.float64),
            "mars_assist_date_text": np.asarray(_date_text(mars_jd)),
            "earth_assist_date_text": np.asarray(_date_text(earth_jd)),
            "route_length_km": np.asarray(total_arc_km, dtype=np.float64),
            "route_length_billion_km": np.asarray(total_arc_km / 1e9, dtype=np.float64),
            "earth_jupiter_launch_au": np.asarray(earth_jup_launch_au, dtype=np.float64),
            "earth_jupiter_launch_mkm": np.asarray(earth_jup_launch_mkm, dtype=np.float64),
            "sun_radius_units": np.asarray(float(cfg.sun_radius_units), dtype=np.float64),
            "earth_radius_units": np.asarray(float(cfg.earth_radius_units), dtype=np.float64),
            "mars_radius_units": np.asarray(float(cfg.mars_radius_units), dtype=np.float64),
            "jupiter_radius_units": np.asarray(float(cfg.jupiter_radius_units), dtype=np.float64),
            "clipper_radius_units": np.asarray(float(cfg.clipper_radius_units), dtype=np.float64),
            "window_start_jd": np.asarray(launch_jd, dtype=np.float64),
            "window_end_jd": np.asarray(arrival_jd, dtype=np.float64),
        }
    )

    summary["clipper_detour"] = {
        "spacecraft": "Europa Clipper",
        "launch_utc": str(cfg.launch_utc),
        "launch_date": _date_long(launch_jd),
        "mars_assist_utc": str(cfg.mars_assist_utc),
        "mars_assist_date": _date_long(mars_jd),
        "mars_assist_altitude_km_published": float(cfg.mars_assist_altitude_km),
        "mars_assist_t_sec": round(mars_t_sec, 3),
        "earth_assist_utc": str(cfg.earth_assist_utc),
        "earth_assist_date": _date_long(earth_jd),
        "earth_assist_altitude_km_published": float(cfg.earth_assist_altitude_km),
        "earth_assist_t_sec": round(earth_t_sec, 3),
        "arrival_utc": str(cfg.arrival_utc),
        "arrival_date": _date_long(arrival_jd),
        "jupiter_arrival": "April 2030",
        "europa_flybys_planned": int(cfg.europa_flybys),
        "europa_closest_km": float(cfg.europa_closest_km),
        "legs": leg_info,
        "route_length_km": round(total_arc_km, 1),
        "route_length_billion_km": round(total_arc_km / 1e9, 4),
        "route_published_billion_km": 2.9,
        "route_fractional_error": round(route_frac_err, 4),
        "earth_jupiter_distance_launch_au": round(earth_jup_launch_au, 4),
        "earth_jupiter_distance_launch_mkm": round(earth_jup_launch_mkm, 1),
        "span_days": round(float(span_days), 3),
        "days_per_sec": round(float(days_per_sec), 4),
        "window_start_jd": launch_jd,
        "window_end_jd": arrival_jd,
    }
    summary["credits"].append(
        "Trajectory: patched-conic Lambert reconstruction through the published "
        "waypoints (NASA Europa Clipper fact sheet; NASA Earth gravity-assist "
        "report, 3 Dec 2026)."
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

    # Frame manifest: the camera holds on the Sun while Clipper runs
    # its three legs; the clock shows the calendar date.
    anchor_map = {
        "focus": np.zeros(3, dtype=np.float64),
        "sun": frame_scene[:, 0, :],
        "earth": frame_scene[:, 1, :],
        "mars": frame_scene[:, 2, :],
        "jupiter": frame_scene[:, 3, :],
        "clipper": frame_scene[:, 4, :],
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
