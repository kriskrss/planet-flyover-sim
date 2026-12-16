"""Jupiter's Two-Way Moon Cloud bake: 115 moons from the pinned JPL catalogue.

Truth method: every moon of Jupiter in the Phase 2 B1 pinned
satellite catalogue (data/jpl_satellites_v1.npz, NASA/JPL Solar
System Dynamics mean elements) is propagated on its own Kepler
orbit from the catalogue elements (semi-major axis, eccentricity,
inclination, node, argument of periapsis, mean anomaly at epoch,
period). The catalogue frame is used as drawn: the eight regular
moons lie within 1.1 degrees of one plane in it, so the film draws
that plane as Jupiter's equatorial plane, and the irregulars'
inclinations are measured from the same plane, which is what makes
the outer swarm read as a tilted sphere around a flat disc.

The bake measures, from the catalogue itself rather than the brief:
the inner/outer counts and the prograde/retrograde split (8 regular,
15 irregular prograde, 92 irregular retrograde, 115 in total);
Jupiter's gravitational parameter as the median of n squared a
cubed over the moons, checked against the JPL value; the sign of
each moon's orbital angular momentum against its catalogue
retrograde flag; and the flatness of the regular moons. The film
covers 7.5 days at one constant clock rate of 0.25 days per second
while the camera pulls back fifteen-fold, from a field radius of
1.9 million km (Callisto's orbit fills the frame) to 28.1 million
km (the whole swarm is in view). The direction contrast reads from
the motion and the HUD counters, not from a variable clock.

Display mapping (declared): one linear factor, 1 scene unit per
1,000,000 km, Jupiter at the origin. The drawn orbit ellipses are
the true catalogue orbits at that scale (eccentricity exaggeration
1.0). Jupiter's disc and the moon markers are enlarged so they stay
readable; every printed number is the true value from this bake.
The inner moons are featured heroes only while the camera is close
enough to read them as discs (presence masks in the truth file);
past that point the swarm is the subject and the moons persist as
points. The outer trails fade in with camera distance.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from sim_core.catalogues import HYGCatalogue, SatelliteCatalogue
from sim_core.constants import DAYS_PER_JULIAN_YR
from sim_core.kepler_orbit import solve_kepler_eccentric_anomaly
from sim_core.milkyway import (
    CameraAnchorInterpolator,
    build_frame_manifest,
    load_hyg_slice,
    write_frame_manifest,
)

# Jupiter's gravitational parameter, km^3/s^2 (JPL). The bake derives
# the same number from the catalogue's periods and axes and checks
# the two against each other; the JPL value is what the velocities
# and the energy checks use.
MU_JUPITER_KM3_S2 = 126686534.0
# Catalogue epoch for the mean elements (J2000).
CATALOGUE_EPOCH_JD = 2451545.0
# The film opens 2026-01-01 00:00 UTC.
NOMINAL_START_JD = 2461041.5
KM_PER_UNIT = 1_000_000.0
BG_SPHERE_RADIUS_UNITS = 420.0
TWO_PI = 2.0 * np.pi
# Camera pull-back: field radius 1.87 -> 28.05 million km, exactly 15x.
CAM_DIST_START = 5.54
CAM_DIST_END = 83.10
# Presence safety: a hero stays featured only while its disc is at
# least 6 px with a 5 percent margin (B0 diameter formula:
# d_px = 3200 * radius_units / z_cam at 1080 px width).
PRESENCE_MARGIN = 0.95
GALILEAN_NAMES = ("Io", "Europa", "Ganymede", "Callisto")
FAMILY_HEADS = ("Himalia", "Ananke", "Carme", "Pasiphae")
TRAIL_POINTS = 361


def _pq_vectors(inc_deg: float, node_deg: float, peri_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """Perifocal P/Q unit vectors, the same rotation the catalogue uses.

    P points at periapsis, Q is 90 degrees ahead in the orbital
    plane; both are expressed in the catalogue frame.
    """
    inc = math.radians(float(inc_deg))
    node = math.radians(float(node_deg))
    argp = math.radians(float(peri_deg))
    cn, sn = math.cos(node), math.sin(node)
    ci, si = math.cos(inc), math.sin(inc)
    cw, sw = math.cos(argp), math.sin(argp)
    p = np.array(
        [cn * cw - sn * sw * ci, sn * cw + cn * sw * ci, sw * si],
        dtype=np.float64,
    )
    q = np.array(
        [-cn * sw - sn * cw * ci, -sn * sw + cn * cw * ci, cw * si],
        dtype=np.float64,
    )
    return p, q


def propagate_moon(
    rec: dict[str, Any],
    jd_array: np.ndarray,
    mu_km3_s2: float = MU_JUPITER_KM3_S2,
) -> tuple[np.ndarray, np.ndarray]:
    """Analytic Kepler states (pos km, vel km/s) for one catalogue moon.

    Mean anomaly advances linearly from the catalogue M0 at the
    catalogue epoch; Kepler's equation is solved with the repo
    solver. Positions reproduce SatelliteCatalogue.propagate_orbit_km
    (pinned by test); velocities are the exact perifocal states for
    the same elements, which the catalogue does not return.
    """
    a = float(rec["a_km"])
    ecc = float(rec["e"])
    period = float(rec["period_days"])
    jd = np.asarray(jd_array, dtype=np.float64)
    n_rad_per_day = TWO_PI / period
    mean_anom = math.radians(float(rec["M_deg"])) + n_rad_per_day * (jd - CATALOGUE_EPOCH_JD)
    ecc_anom = solve_kepler_eccentric_anomaly(mean_anom, ecc)
    cos_e, sin_e = np.cos(ecc_anom), np.sin(ecc_anom)
    r_km = a * (1.0 - ecc * cos_e)
    p_vec, q_vec = _pq_vectors(float(rec["inc_deg"]), float(rec["node_deg"]), float(rec["peri_deg"]))
    b = a * math.sqrt(max(1.0 - ecc * ecc, 1e-12))
    x_orb = a * (cos_e - ecc)
    y_orb = b * sin_e
    pos = np.outer(x_orb, p_vec) + np.outer(y_orb, q_vec)
    cos_nu = (cos_e - ecc) / (1.0 - ecc * cos_e)
    sin_nu = (math.sqrt(max(1.0 - ecc * ecc, 1e-12)) * sin_e) / (1.0 - ecc * cos_e)
    h = math.sqrt(mu_km3_s2 * a * (1.0 - ecc * ecc))
    vx_pf = -(mu_km3_s2 / h) * sin_nu
    vy_pf = (mu_km3_s2 / h) * (ecc + cos_nu)
    vel = np.outer(vx_pf, p_vec) + np.outer(vy_pf, q_vec)
    return pos, vel


def orbit_trail_km(rec: dict[str, Any], n_points: int = TRAIL_POINTS) -> np.ndarray:
    """Closed orbit polyline for one moon, sampled over one period."""
    period = float(rec["period_days"])
    mean_grid = np.linspace(0.0, TWO_PI, n_points)
    jd_grid = CATALOGUE_EPOCH_JD + mean_grid / (TWO_PI / period)
    pos, _ = propagate_moon(rec, jd_grid)
    return pos


def _energy_angmom_drift(rec: dict[str, Any], mu_km3_s2: float) -> tuple[float, float]:
    """Max relative drift of two-body energy and |L| over one period.

    Sampled on a 200-point mean-anomaly grid; analytic Kepler states
    hold both to solver round-off.
    """
    period = float(rec["period_days"])
    mean_grid = np.linspace(0.0, TWO_PI, 200)
    jd_grid = CATALOGUE_EPOCH_JD + mean_grid / (TWO_PI / period)
    pos, vel = propagate_moon(rec, jd_grid, mu_km3_s2)
    r = np.linalg.norm(pos, axis=1)
    energy = 0.5 * np.sum(vel * vel, axis=1) - mu_km3_s2 / r
    angmom = np.cross(pos, vel)
    l_mag = np.linalg.norm(angmom, axis=1)
    e_drift = float((np.max(energy) - np.min(energy)) / max(abs(float(np.mean(energy))), 1e-12))
    l_drift = float((np.max(l_mag) - np.min(l_mag)) / max(float(np.mean(l_mag)), 1e-12))
    return e_drift, l_drift


def _rate_label(days_per_sec: float) -> str:
    """State the live clock rate in plain words from the true rate."""
    if days_per_sec < 1.0:
        hours = days_per_sec * 24.0
        return f"1 SEC = {hours:.0f} HOURS"
    return f"1 SEC = {days_per_sec:.1f} DAYS"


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


def bake_jupiter_moon_cloud(
    spec: Any,
    out_path: Path,
    resolved_data: Path,
    time_curve: dict[str, Any],
    npz_payload: dict[str, Any],
    summary: dict[str, Any],
) -> None:
    """Fill npz_payload and summary for a jupiter_moon_cloud film."""
    cfg = spec.subjects.jupiter_moon_cloud
    if cfg is None:
        raise ValueError("jupiter_moon_cloud films must declare subjects.jupiter_moon_cloud")
    parent = str(cfg.parent)
    start_jd = float(cfg.start_jd)
    days_per_sec = float(cfg.clock_days_per_sec)
    jupiter_radius = float(cfg.jupiter_radius_units)
    galilean_radius = float(cfg.galilean_radius_units)
    moonlet_radius = float(cfg.moonlet_radius_units)
    irregular_radius = float(cfg.irregular_radius_units)
    units_per_km = 1.0 / KM_PER_UNIT
    if abs(float(spec.scale_map.units_per_phys) - units_per_km) > 1e-12:
        raise ValueError(
            f"scale_map.units_per_phys {spec.scale_map.units_per_phys} is not 1 unit per "
            f"1,000,000 km ({units_per_km}); the moon distances are in km"
        )

    t_yr: np.ndarray = time_curve["t_yr"]
    t_sec: np.ndarray = time_curve["t_sec"]
    n_frames = len(t_yr)
    span_days = float(t_yr[-1] - t_yr[0]) * DAYS_PER_JULIAN_YR + float(
        time_curve["rate_yr_per_sec"][-1]
    ) / float(spec.fps) * DAYS_PER_JULIAN_YR
    if abs(span_days - spec.duration_sec * days_per_sec) > 0.05:
        raise ValueError(
            f"clock span {span_days:.4f} days is not {spec.duration_sec * days_per_sec:.2f} days "
            f"at {days_per_sec} days/sec; fix the spec clock rate"
        )
    elapsed_days_frame = (t_yr - t_yr[0]) * DAYS_PER_JULIAN_YR
    jd_frame = start_jd + elapsed_days_frame

    # --- Catalogue counts and Kepler consistency (hard checks). ---
    cat = SatelliteCatalogue(resolved_data / "jpl_satellites_v1.npz")
    moons = cat.list_moons(parent=parent)
    regular = [r for r in moons if r["group"] == "regular"]
    irr_pro = [r for r in moons if r["group"] == "irregular_prograde"]
    irr_ret = [r for r in moons if r["group"] == "irregular_retrograde"]
    n_regular = len(regular)
    n_irr_pro = len(irr_pro)
    n_irr_ret = len(irr_ret)
    n_total = len(moons)
    n_prograde = n_regular + n_irr_pro
    n_outer = n_irr_pro + n_irr_ret
    if (n_regular, n_irr_pro, n_irr_ret, n_total) != (8, 15, 92, 115):
        raise ValueError(
            f"catalogue counts changed: regular {n_regular}, irregular prograde {n_irr_pro}, "
            f"irregular retrograde {n_irr_ret}, total {n_total}; expected 8/15/92/115"
        )
    mu_each = np.array(
        [(TWO_PI / r["period_days"]) ** 2 * r["a_km"] ** 3 / 86400.0**2 for r in moons],
        dtype=np.float64,
    )
    mu_median = float(np.median(mu_each))
    mu_max_dev = float(np.max(np.abs(mu_each - mu_median)) / mu_median)
    if abs(mu_median - MU_JUPITER_KM3_S2) / MU_JUPITER_KM3_S2 > 0.01:
        raise ValueError(
            f"catalogue median mu {mu_median:.6g} differs from JPL {MU_JUPITER_KM3_S2:.6g} "
            f"by more than 1 percent"
        )
    if mu_max_dev > 0.02:
        raise ValueError(f"catalogue mu spread {mu_max_dev:.3%} exceeds 2 percent")
    farthest = max(moons, key=lambda r: r["a_km"])
    widest = max(moons, key=lambda r: r["a_km"] * (1.0 + r["e"]))

    # --- Propagation: frame states, trails, conservation. ---
    moon_names = [str(r["name"]) for r in moons]
    moon_groups = [str(r["group"]) for r in moons]
    moon_retro = np.array([bool(r["retrograde"]) for r in moons], dtype=bool)
    moon_a_km = np.array([float(r["a_km"]) for r in moons], dtype=np.float64)
    moon_e = np.array([float(r["e"]) for r in moons], dtype=np.float64)
    moon_inc = np.array([float(r["inc_deg"]) for r in moons], dtype=np.float64)
    moon_period = np.array([float(r["period_days"]) for r in moons], dtype=np.float64)
    moon_radius = np.array(
        [
            galilean_radius if r["name"] in GALILEAN_NAMES else moonlet_radius
            if r["group"] == "regular"
            else irregular_radius
            for r in moons
        ],
        dtype=np.float64,
    )
    moon_scene = np.zeros((n_frames, n_total, 3), dtype=np.float64)
    moon_vel = np.zeros((n_frames, n_total, 3), dtype=np.float64)
    trail_scene = np.zeros((n_total, TRAIL_POINTS, 3), dtype=np.float64)
    max_energy_drift = 0.0
    max_angmom_drift = 0.0
    for idx, rec in enumerate(moons):
        pos_km, vel_kms = propagate_moon(rec, jd_frame)
        moon_scene[:, idx, :] = pos_km * units_per_km
        moon_vel[:, idx, :] = vel_kms
        trail_scene[idx] = orbit_trail_km(rec) * units_per_km
        e_drift, l_drift = _energy_angmom_drift(rec, MU_JUPITER_KM3_S2)
        max_energy_drift = max(max_energy_drift, e_drift)
        max_angmom_drift = max(max_angmom_drift, l_drift)
    if max_energy_drift > 1e-6 or max_angmom_drift > 1e-6:
        raise ValueError(
            f"Kepler state drift too large: energy {max_energy_drift:.3e}, "
            f"angmom {max_angmom_drift:.3e}"
        )
    # Direction check: every moon's angular momentum sign must match
    # its catalogue retrograde flag, at the opening frame.
    lz_frame0 = (
        moon_scene[0, :, 0] * moon_vel[0, :, 1] - moon_scene[0, :, 1] * moon_vel[0, :, 0]
    )
    sign_ok = np.all((lz_frame0 < 0.0) == moon_retro)
    if not sign_ok:
        bad = [moon_names[i] for i in range(n_total) if (lz_frame0[i] < 0.0) != bool(moon_retro[i])]
        raise ValueError(f"angular momentum sign disagrees with catalogue for: {bad}")
    # Flatness check: the regular moons stay within 2 percent of their
    # orbit radius out of the shared plane across the whole film.
    reg_idx = [i for i, g in enumerate(moon_groups) if g == "regular"]
    flatness = float(
        np.max(np.abs(moon_scene[:, reg_idx, 2]) / moon_a_km[reg_idx] * KM_PER_UNIT)
    )
    if flatness > 0.02:
        raise ValueError(f"regular moons leave the shared plane: max |z|/a = {flatness:.4f}")

    # --- Framing guard: Callisto starts near the top of its orbit. ---
    callisto_idx = moon_names.index("Callisto")
    callisto_angle = math.degrees(
        math.atan2(moon_scene[0, callisto_idx, 1], moon_scene[0, callisto_idx, 0])
    )
    if abs(callisto_angle - 90.0) > 25.0:
        raise ValueError(
            f"Callisto starts at {callisto_angle:.1f} degrees, more than 25 degrees from "
            f"screen-top; its disc would clip the frame edge in the opening"
        )

    # --- Camera and field radius. ---
    tan_half = _tan_half_fov(spec.camera)
    anchor_map = {
        "moon_cloud": np.zeros(3, dtype=np.float64),
        "jupiter": np.zeros(3, dtype=np.float64),
    }
    cam_interp = CameraAnchorInterpolator.from_camera_spec(
        spec.camera, width=spec.resolution[0], height=spec.resolution[1]
    )
    camera_poses = cam_interp.evaluate_sequence(t_sec, anchor_map)
    dist_frame = np.array([float(p["dist"]) for p in camera_poses], dtype=np.float64)
    field_radius_mkm = dist_frame * tan_half
    pull_ratio = float(field_radius_mkm[-1] / field_radius_mkm[0])
    if abs(pull_ratio - 15.0) > 0.1:
        raise ValueError(f"pull-back ratio {pull_ratio:.3f} is not 15.0")
    if abs(field_radius_mkm[-1] - 28.0) > 0.5:
        raise ValueError(f"closing field radius {field_radius_mkm[-1]:.2f} M km is not 28 M km")

    # --- Presence: heroes are featured only while their discs read. ---
    # B0 diameter: d_px = 3200 * radius_units / z_cam at 1080 px width.
    def _dist_limit(radius_units: float) -> float:
        return 3200.0 * float(radius_units) / 6.0 * PRESENCE_MARGIN

    jupiter_presence = dist_frame < _dist_limit(jupiter_radius)
    moon_presence = np.zeros((n_frames, n_total), dtype=bool)
    for idx in range(n_total):
        moon_presence[:, idx] = dist_frame < _dist_limit(float(moon_radius[idx]))

    npz_payload.update(
        {
            "moon_names": np.asarray(moon_names),
            "moon_groups": np.asarray(moon_groups),
            "moon_retrograde": moon_retro,
            "moon_a_km": moon_a_km,
            "moon_e": moon_e,
            "moon_inc_deg": moon_inc,
            "moon_period_days": moon_period,
            "moon_scene_xyz": moon_scene.astype(np.float32),
            "moon_trail_scene_xyz": trail_scene.astype(np.float32),
            "moon_radius_units": moon_radius,
            "moon_presence_frame": moon_presence,
            "jupiter_radius_units": np.asarray(jupiter_radius, dtype=np.float64),
            "jupiter_presence_frame": jupiter_presence,
            "field_radius_mkm_frame": field_radius_mkm,
            "camera_dist_frame": dist_frame,
            "elapsed_days_frame": elapsed_days_frame,
            "start_jd": np.asarray(start_jd, dtype=np.float64),
            "mu_jupiter_km3_s2": np.asarray(MU_JUPITER_KM3_S2, dtype=np.float64),
            "mu_median_measured": np.asarray(mu_median, dtype=np.float64),
            "mu_max_deviation": np.asarray(mu_max_dev, dtype=np.float64),
            "energy_drift_max": np.asarray(max_energy_drift, dtype=np.float64),
            "angmom_drift_max": np.asarray(max_angmom_drift, dtype=np.float64),
            "count_regular": np.asarray(n_regular, dtype=np.int64),
            "count_irregular_prograde": np.asarray(n_irr_pro, dtype=np.int64),
            "count_irregular_retrograde": np.asarray(n_irr_ret, dtype=np.int64),
            "count_total": np.asarray(n_total, dtype=np.int64),
            "count_prograde": np.asarray(n_prograde, dtype=np.int64),
            "count_outer": np.asarray(n_outer, dtype=np.int64),
            "farthest_moon_name": np.asarray(str(farthest["name"])),
            "farthest_moon_a_mkm": np.asarray(float(farthest["a_km"]) / 1e6, dtype=np.float64),
            "widest_moon_name": np.asarray(str(widest["name"])),
            "widest_apocenter_mkm": np.asarray(
                float(widest["a_km"] * (1.0 + widest["e"])) / 1e6, dtype=np.float64
            ),
            "callisto_start_angle_deg": np.asarray(callisto_angle, dtype=np.float64),
            "regular_flatness_max": np.asarray(flatness, dtype=np.float64),
            "pull_back_ratio": np.asarray(pull_ratio, dtype=np.float64),
            "field_radius_start_mkm": np.asarray(float(field_radius_mkm[0]), dtype=np.float64),
            "field_radius_end_mkm": np.asarray(float(field_radius_mkm[-1]), dtype=np.float64),
            "clock_days_per_sec": np.asarray(days_per_sec, dtype=np.float64),
            "span_days": np.asarray(float(span_days), dtype=np.float64),
        }
    )

    summary["energy_drift_max"] = max_energy_drift
    summary["angmom_drift_max"] = max_angmom_drift
    summary["jupiter_moon_cloud"] = {
        "parent": parent,
        "start_jd": start_jd,
        "count_regular": n_regular,
        "count_irregular_prograde": n_irr_pro,
        "count_irregular_retrograde": n_irr_ret,
        "count_total": n_total,
        "count_prograde": n_prograde,
        "count_outer": n_outer,
        "regular_names": [str(r["name"]) for r in regular],
        "mu_jupiter_km3_s2": MU_JUPITER_KM3_S2,
        "mu_median_measured": round(mu_median, 1),
        "mu_max_deviation_pct": round(mu_max_dev * 100.0, 3),
        "farthest_moon": str(farthest["name"]),
        "farthest_moon_a_mkm": round(float(farthest["a_km"]) / 1e6, 2),
        "widest_moon": str(widest["name"]),
        "widest_apocenter_mkm": round(float(widest["a_km"] * (1.0 + widest["e"])) / 1e6, 2),
        "callisto_start_angle_deg": round(callisto_angle, 2),
        "regular_flatness_max": round(flatness, 4),
        "field_radius_start_mkm": round(float(field_radius_mkm[0]), 2),
        "field_radius_end_mkm": round(float(field_radius_mkm[-1]), 2),
        "pull_back_ratio": round(pull_ratio, 3),
        "clock_days_per_sec": days_per_sec,
        "span_days": round(float(span_days), 4),
        "camera_dist_start": round(float(dist_frame[0]), 2),
        "camera_dist_end": round(float(dist_frame[-1]), 2),
        "energy_drift_max": max_energy_drift,
        "angmom_drift_max": max_angmom_drift,
        "dense_trail_points": TRAIL_POINTS,
    }
    summary["credits"].append(
        "Moons: NASA/JPL Solar System Dynamics, Planetary Satellite Mean Elements "
        "(pinned catalogue data/jpl_satellites_v1.npz); Sheppard and Jewitt, Nature 423, 261-265 (2003)."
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

    # Frame manifest: the camera pulls back from Jupiter while the
    # moons run; the clock shows the elapsed day count.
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
        frame_meta["clock_text"] = f"DAY {float(elapsed_days_frame[idx]):.1f}"
        frame_meta["rate_label"] = _rate_label(days_per_sec)
    manifest_path = write_frame_manifest(manifest, out_path / "frame_manifest.json")
    summary["frame_manifest_path"] = str(manifest_path)
