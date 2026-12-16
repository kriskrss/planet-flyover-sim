"""Saturn Gains 128 Moons in One Day bake: 274 moons from the pinned JPL catalogue.

Truth method: every moon of Saturn in the Phase 2 B1 pinned
satellite catalogue (data/jpl_satellites_v1.npz, NASA/JPL Solar
System Dynamics mean elements) is propagated on its own Kepler
orbit from the catalogue elements (semi-major axis, eccentricity,
inclination, node, argument of periapsis, mean anomaly at epoch,
period). The catalogue was retrieved 2026-12-06 and holds 292
Saturnian moons. The film is set on 11 March 2025, the day the
IAU Minor Planet Center recognised 128 new moons at once (MPEC
2025-E153, 2025-E154, 2025-E155), taking Saturn from 146 to 274
confirmed moons. The bake splits the catalogue into three sets
by announcement date, each verified against the published record:

- pre-2025: 145 catalogue moons (146 confirmed moons on 10 March
  2025, minus S/2009 S 1, a 300 m B-ring moonlet the JPL elements
  page does not carry; it is added below from its published
  semi-major axis and period, so the film still plots all 146).
- new-2025: the 128 moons announced 11 March 2025, identified by
  designation from the announcement record (Wikipedia, Moons of
  Saturn, year-announced column, cross-checked against the IAU
  announcement of 11 March 2025 and the three-circular split of
  61 + 34 + 33): S/2023 S 1-50, S/2020 S 11-44, S/2019 S 22-44,
  S/2004 S 54-61, S/2005 S 6-7, S/2006 S 21-29, S/2007 S 10-11.
- post-2025: 19 catalogue moons announced after the film's date
  (11 on 16 March 2026, 7 on 9 April 2026, and S/2009 S 2 on
  17 June 2026), excluded from the film.

The bake measures, from the catalogue itself rather than the
brief: the three-way split (145 + 128 + 19 = 292); Saturn's
gravitational parameter as the median of n squared a cubed over
the moons, checked against the JPL value; the sign of each moon's
orbital angular momentum against its catalogue retrograde flag;
and the flatness of the regular moons. The film covers one day,
11 March 2025, at one constant clock rate of 1 day per 30 seconds
while the camera pulls back fifteen-fold, from a field radius of
2.0 million km (Titan's orbit fills the frame) to 30.0 million km
(the whole swarm is in view). The 128 new moons light up one by
one from the innermost out between 6 and 24 seconds, and the
confirmed-moons counter ticks 146 to 274 in step with them.

Display mapping (declared): one linear factor, 1 scene unit per
1,000,000 km, Saturn at the origin. The drawn orbit ellipses are
the true catalogue orbits at that scale (eccentricity exaggeration
1.0). The catalogue frame is used as drawn: the regular moons lie
within 1.6 degrees of one plane in it, so the film draws that
plane as Saturn's equatorial plane, and the irregulars'
inclinations are measured from the same plane. Saturn's disc, its
display ring and the moon markers are enlarged so they stay
readable; every printed number is the true value from this bake.
The widest orbit tips reach past the closing frame edge; the
script says so.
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

# Saturn's gravitational parameter, km^3/s^2 (JPL). The bake derives
# the same number from the catalogue's periods and axes and checks
# the two against each other; the JPL value is what the velocities
# and the energy checks use.
MU_SATURN_KM3_S2 = 37931207.0
# Catalogue epoch for the mean elements (J2000).
CATALOGUE_EPOCH_JD = 2451545.0
# The film opens 11 March 2025 00:00 UTC, the announcement day.
NOMINAL_START_JD = 2460745.5
KM_PER_UNIT = 1_000_000.0
BG_SPHERE_RADIUS_UNITS = 420.0
TWO_PI = 2.0 * np.pi
# Camera pull-back: field radius 2.0 -> 30.0 million km, exactly 15x.
CAM_DIST_START = 5.93
CAM_DIST_END = 88.89
# Presence safety: a hero stays featured only while its disc is at
# least 6 px with a 5 percent margin (B0 diameter formula:
# d_px = 3200 * radius_units / z_cam at 1080 px width).
PRESENCE_MARGIN = 0.95
# The 128 new moons light up between 6 and 24 seconds, innermost
# first, each scaling in over 0.5 s (15 frames).
REVEAL_START_SEC = 6.0
REVEAL_END_SEC = 24.0
REVEAL_FRAMES = 15
# Counts on the announcement day, from the published record.
COUNT_BEFORE = 146
COUNT_NEW = 128
COUNT_AFTER = 274
# Confirmed moons of the other planets on 11 March 2025:
# Jupiter 95, Uranus 28, Neptune 16, Mars 2, Earth 1.
COUNT_OTHERS_2025 = 142

# The 128 moons announced 11 March 2025 (MPEC 2025-E153/154/155),
# by provisional designation. S/2023 S 1-50, S/2020 S 11-44,
# S/2019 S 22-44, S/2004 S 54-61, S/2005 S 6-7, S/2006 S 21-29,
# S/2007 S 10-11. Source: the year-announced column of the Moons
# of Saturn list, cross-checked against the IAU announcement.
NEW_2025_NAMES: frozenset[str] = frozenset(
    [f"S2023_S_{i}" for i in range(1, 51)]
    + [f"S2020_S_{i}" for i in range(11, 45)]
    + [f"S2019_S_{i}" for i in range(22, 45)]
    + [f"S2004_S_{i}" for i in range(54, 62)]
    + ["S2005_S_6", "S2005_S_7"]
    + [f"S2006_S_{i}" for i in range(21, 30)]
    + ["S2007_S_10", "S2007_S_11"]
)

# Catalogue moons announced after the film's date, excluded:
# 11 on 16 March 2026 (MPEC 2026-F14), 7 on 9 April 2026, and
# S/2009 S 2 on 17 June 2026 (MPEC 2026-M19).
POST_2025_NAMES: frozenset[str] = frozenset(
    [f"S2020_S_{i}" for i in range(45, 50)]
    + [f"S2023_S_{i}" for i in range(51, 64)]
    + ["S2009_S_2"]
)

# S/2009 S 1: a 300 m moonlet in the B ring, announced 2009 and
# counted in the 146, but absent from the JPL mean-elements page.
# Added from its published orbit (Wikipedia, Moons of Saturn):
# semi-major axis 116,914 km, period +0.47203 d, near-circular
# and equatorial. Its mean anomaly at epoch is a display choice;
# it sits inside the rings at any phase.
S2009_S1_RECORD: dict[str, Any] = {
    "name": "S2009_S_1",
    "code": "S2009_S_1",
    "parent": "Saturn",
    "a_km": 116914.0,
    "e": 0.0,
    "peri_deg": 0.0,
    "M_deg": 0.0,
    "inc_deg": 0.0,
    "node_deg": 0.0,
    "period_days": 0.47203,
    "retrograde": False,
    "group": "regular",
    "gm_km3_s2": 0.0,
    "radius_km": 0.15,
    "epoch_jd": CATALOGUE_EPOCH_JD,
}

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
    mu_km3_s2: float = MU_SATURN_KM3_S2,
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


def bake_saturn_moons(
    spec: Any,
    out_path: Path,
    resolved_data: Path,
    time_curve: dict[str, Any],
    npz_payload: dict[str, Any],
    summary: dict[str, Any],
) -> None:
    """Fill npz_payload and summary for a saturn_moons film."""
    cfg = spec.subjects.saturn_moons
    if cfg is None:
        raise ValueError("saturn_moons films must declare subjects.saturn_moons")
    parent = str(cfg.parent)
    start_jd = float(cfg.start_jd)
    days_per_sec = float(cfg.clock_days_per_sec)
    saturn_radius = float(cfg.saturn_radius_units)
    titan_radius = float(cfg.titan_radius_units)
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

    # --- Catalogue split by announcement date (hard checks). ---
    if len(NEW_2025_NAMES) != COUNT_NEW:
        raise ValueError(f"new-2025 list holds {len(NEW_2025_NAMES)} names, expected {COUNT_NEW}")
    cat = SatelliteCatalogue(resolved_data / "jpl_satellites_v1.npz")
    moons_cat = cat.list_moons(parent=parent)
    cat_names = {str(r["name"]) for r in moons_cat}
    missing_new = sorted(n for n in NEW_2025_NAMES if n not in cat_names)
    if missing_new:
        raise ValueError(f"new-2025 names missing from the catalogue: {missing_new}")
    missing_post = sorted(n for n in POST_2025_NAMES if n not in cat_names)
    if missing_post:
        raise ValueError(f"post-2025 names missing from the catalogue: {missing_post}")
    overlap = NEW_2025_NAMES & POST_2025_NAMES
    if overlap:
        raise ValueError(f"names in both the new and post sets: {sorted(overlap)}")
    # The film's moons: everything in the catalogue except the
    # post-2025 batch, plus S/2009 S 1 from its published orbit.
    film_recs = [r for r in moons_cat if str(r["name"]) not in POST_2025_NAMES]
    film_recs.append(dict(S2009_S1_RECORD))
    n_pre = len([r for r in film_recs if str(r["name"]) not in NEW_2025_NAMES])
    n_new = len([r for r in film_recs if str(r["name"]) in NEW_2025_NAMES])
    n_post = len(POST_2025_NAMES)
    n_total = len(film_recs)
    if (n_pre, n_new, n_post, n_total) != (COUNT_BEFORE, COUNT_NEW, len(POST_2025_NAMES), COUNT_AFTER):
        raise ValueError(
            f"catalogue split changed: pre-2025 {n_pre}, new-2025 {n_new}, "
            f"post-2025 {n_post}, film total {n_total}; "
            f"expected {COUNT_BEFORE}/{COUNT_NEW}/{len(POST_2025_NAMES)}/{COUNT_AFTER}"
        )
    # Group counts are catalogue metadata, measured not asserted.
    regular = [r for r in film_recs if r["group"] == "regular"]
    irr_pro = [r for r in film_recs if r["group"] == "irregular_prograde"]
    irr_ret = [r for r in film_recs if r["group"] == "irregular_retrograde"]
    n_regular = len(regular)
    n_irr_pro = len(irr_pro)
    n_irr_ret = len(irr_ret)
    n_prograde = n_regular + n_irr_pro
    n_outer = n_irr_pro + n_irr_ret
    new_pro = len([r for r in film_recs if str(r["name"]) in NEW_2025_NAMES and not bool(r["retrograde"])])
    new_ret = n_new - new_pro
    mu_each = np.array(
        [(TWO_PI / r["period_days"]) ** 2 * r["a_km"] ** 3 / 86400.0**2 for r in moons_cat],
        dtype=np.float64,
    )
    mu_median = float(np.median(mu_each))
    mu_max_dev = float(np.max(np.abs(mu_each - mu_median)) / mu_median)
    if abs(mu_median - MU_SATURN_KM3_S2) / MU_SATURN_KM3_S2 > 0.01:
        raise ValueError(
            f"catalogue median mu {mu_median:.6g} differs from JPL {MU_SATURN_KM3_S2:.6g} "
            f"by more than 1 percent"
        )
    if mu_max_dev > 0.02:
        raise ValueError(f"catalogue mu spread {mu_max_dev:.3%} exceeds 2 percent")
    # S/2009 S 1's published a and period must imply the same mu.
    s1_mu = (TWO_PI / float(S2009_S1_RECORD["period_days"])) ** 2 * float(S2009_S1_RECORD["a_km"]) ** 3 / 86400.0**2
    if abs(s1_mu - MU_SATURN_KM3_S2) / MU_SATURN_KM3_S2 > 0.01:
        raise ValueError(f"S/2009 S 1 implied mu {s1_mu:.6g} differs from JPL by more than 1 percent")
    farthest = max(film_recs, key=lambda r: r["a_km"])
    widest = max(film_recs, key=lambda r: r["a_km"] * (1.0 + r["e"]))

    # --- Reveal schedule: new moons light up innermost-first. ---
    fps = float(spec.fps)
    reveal_start_frame = int(round(REVEAL_START_SEC * fps))
    reveal_end_frame = int(round(REVEAL_END_SEC * fps))
    new_order = sorted(
        [r for r in film_recs if str(r["name"]) in NEW_2025_NAMES],
        key=lambda r: float(r["a_km"]),
    )
    step_frames = (reveal_end_frame - reveal_start_frame) / max(1, len(new_order))
    reveal_frame = np.full(n_total, -1, dtype=np.int64)
    moon_names_all = [str(r["name"]) for r in film_recs]
    name_to_idx = {n: i for i, n in enumerate(moon_names_all)}
    for order_i, rec in enumerate(new_order):
        reveal_frame[name_to_idx[str(rec["name"])]] = int(round(reveal_start_frame + order_i * step_frames))
    if int(np.max(reveal_frame)) > reveal_end_frame:
        raise ValueError("last reveal lands past the reveal window; fix the schedule")
    count_new_frame = np.array(
        [int(np.sum((reveal_frame >= 0) & (reveal_frame <= f))) for f in range(n_frames)],
        dtype=np.int64,
    )
    count_frame = (COUNT_BEFORE + count_new_frame).astype(np.int64)
    if int(count_frame[0]) != COUNT_BEFORE or int(count_frame[-1]) != COUNT_AFTER:
        raise ValueError(
            f"counter endpoints {int(count_frame[0])} -> {int(count_frame[-1])} "
            f"are not {COUNT_BEFORE} -> {COUNT_AFTER}"
        )
    if int(np.max(count_new_frame)) != COUNT_NEW:
        raise ValueError(f"counter reaches {int(np.max(count_new_frame))} new moons, expected {COUNT_NEW}")

    # --- Propagation: frame states, trails, conservation. ---
    moon_names = moon_names_all
    moon_groups = [str(r["group"]) for r in film_recs]
    moon_is_new = np.array([str(r["name"]) in NEW_2025_NAMES for r in film_recs], dtype=bool)
    moon_retro = np.array([bool(r["retrograde"]) for r in film_recs], dtype=bool)
    moon_a_km = np.array([float(r["a_km"]) for r in film_recs], dtype=np.float64)
    moon_e = np.array([float(r["e"]) for r in film_recs], dtype=np.float64)
    moon_inc = np.array([float(r["inc_deg"]) for r in film_recs], dtype=np.float64)
    moon_period = np.array([float(r["period_days"]) for r in film_recs], dtype=np.float64)
    moon_radius = np.array(
        [
            titan_radius if r["name"] == "Titan" else moonlet_radius
            if r["group"] == "regular"
            else irregular_radius
            for r in film_recs
        ],
        dtype=np.float64,
    )
    moon_scene = np.zeros((n_frames, n_total, 3), dtype=np.float64)
    moon_vel = np.zeros((n_frames, n_total, 3), dtype=np.float64)
    trail_scene = np.zeros((n_total, TRAIL_POINTS, 3), dtype=np.float64)
    max_energy_drift = 0.0
    max_angmom_drift = 0.0
    for idx, rec in enumerate(film_recs):
        pos_km, vel_kms = propagate_moon(rec, jd_frame)
        moon_scene[:, idx, :] = pos_km * units_per_km
        moon_vel[:, idx, :] = vel_kms
        trail_scene[idx] = orbit_trail_km(rec) * units_per_km
        e_drift, l_drift = _energy_angmom_drift(rec, MU_SATURN_KM3_S2)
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
    # Flatness check: the regular moons stay within 3 percent of their
    # orbit radius out of the shared plane across the whole film.
    # (Jupiter's bar is 2 percent; Saturn's is 3 because Mimas is
    # inclined 1.6 degrees, so sin(1.6) = 0.028 sets the floor.)
    reg_idx = [i for i, g in enumerate(moon_groups) if g == "regular"]
    flatness = float(
        np.max(np.abs(moon_scene[:, reg_idx, 2]) / moon_a_km[reg_idx] * KM_PER_UNIT)
    )
    if flatness > 0.03:
        raise ValueError(f"regular moons leave the shared plane: max |z|/a = {flatness:.4f}")

    # --- Framing guard: Titan's orbit must fit the opening field. ---
    titan_idx = moon_names.index("Titan")
    titan_angle = math.degrees(
        math.atan2(moon_scene[0, titan_idx, 1], moon_scene[0, titan_idx, 0])
    )
    titan_a_mkm = float(moon_a_km[titan_idx]) / 1e6

    # --- Camera and field radius. ---
    tan_half = _tan_half_fov(spec.camera)
    anchor_map = {
        "moon_cloud": np.zeros(3, dtype=np.float64),
        "saturn": np.zeros(3, dtype=np.float64),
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
    if abs(field_radius_mkm[-1] - 30.0) > 0.5:
        raise ValueError(f"closing field radius {field_radius_mkm[-1]:.2f} M km is not 30 M km")
    if abs(field_radius_mkm[0] - 2.0) > 0.1:
        raise ValueError(f"opening field radius {field_radius_mkm[0]:.2f} M km is not 2 M km")
    if titan_a_mkm >= float(field_radius_mkm[0]):
        raise ValueError(
            f"Titan's orbit {titan_a_mkm:.2f} M km does not fit the opening field "
            f"{float(field_radius_mkm[0]):.2f} M km"
        )

    # --- Presence: heroes are featured only while their discs read. ---
    # B0 diameter: d_px = 3200 * radius_units / z_cam at 1080 px width.
    def _dist_limit(radius_units: float) -> float:
        return 3200.0 * float(radius_units) / 6.0 * PRESENCE_MARGIN

    saturn_presence = dist_frame < _dist_limit(saturn_radius)
    moon_presence = np.zeros((n_frames, n_total), dtype=bool)
    for idx in range(n_total):
        limit = _dist_limit(float(moon_radius[idx]))
        revealed = np.arange(n_frames) >= max(0, int(reveal_frame[idx]))
        moon_presence[:, idx] = revealed & (dist_frame < limit)

    npz_payload.update(
        {
            "moon_names": np.asarray(moon_names),
            "moon_groups": np.asarray(moon_groups),
            "moon_is_new": moon_is_new,
            "moon_reveal_frame": reveal_frame,
            "moon_retrograde": moon_retro,
            "moon_a_km": moon_a_km,
            "moon_e": moon_e,
            "moon_inc_deg": moon_inc,
            "moon_period_days": moon_period,
            "moon_scene_xyz": moon_scene.astype(np.float32),
            "moon_trail_scene_xyz": trail_scene.astype(np.float32),
            "moon_radius_units": moon_radius,
            "moon_presence_frame": moon_presence,
            "count_frame": count_frame,
            "count_new_frame": count_new_frame,
            "saturn_radius_units": np.asarray(saturn_radius, dtype=np.float64),
            "saturn_presence_frame": saturn_presence,
            "field_radius_mkm_frame": field_radius_mkm,
            "camera_dist_frame": dist_frame,
            "elapsed_days_frame": elapsed_days_frame,
            "start_jd": np.asarray(start_jd, dtype=np.float64),
            "mu_saturn_km3_s2": np.asarray(MU_SATURN_KM3_S2, dtype=np.float64),
            "mu_median_measured": np.asarray(mu_median, dtype=np.float64),
            "mu_max_deviation": np.asarray(mu_max_dev, dtype=np.float64),
            "energy_drift_max": np.asarray(max_energy_drift, dtype=np.float64),
            "angmom_drift_max": np.asarray(max_angmom_drift, dtype=np.float64),
            "count_pre2025": np.asarray(n_pre, dtype=np.int64),
            "count_new2025": np.asarray(n_new, dtype=np.int64),
            "count_post2025": np.asarray(n_post, dtype=np.int64),
            "count_total": np.asarray(n_total, dtype=np.int64),
            "count_regular": np.asarray(n_regular, dtype=np.int64),
            "count_irregular_prograde": np.asarray(n_irr_pro, dtype=np.int64),
            "count_irregular_retrograde": np.asarray(n_irr_ret, dtype=np.int64),
            "count_prograde": np.asarray(n_prograde, dtype=np.int64),
            "count_outer": np.asarray(n_outer, dtype=np.int64),
            "count_new_prograde": np.asarray(new_pro, dtype=np.int64),
            "count_new_retrograde": np.asarray(new_ret, dtype=np.int64),
            "count_others_2025": np.asarray(COUNT_OTHERS_2025, dtype=np.int64),
            "farthest_moon_name": np.asarray(str(farthest["name"])),
            "farthest_moon_a_mkm": np.asarray(float(farthest["a_km"]) / 1e6, dtype=np.float64),
            "widest_moon_name": np.asarray(str(widest["name"])),
            "widest_apocenter_mkm": np.asarray(
                float(widest["a_km"] * (1.0 + widest["e"])) / 1e6, dtype=np.float64
            ),
            "titan_start_angle_deg": np.asarray(titan_angle, dtype=np.float64),
            "titan_a_mkm": np.asarray(titan_a_mkm, dtype=np.float64),
            "regular_flatness_max": np.asarray(flatness, dtype=np.float64),
            "pull_back_ratio": np.asarray(pull_ratio, dtype=np.float64),
            "field_radius_start_mkm": np.asarray(float(field_radius_mkm[0]), dtype=np.float64),
            "field_radius_end_mkm": np.asarray(float(field_radius_mkm[-1]), dtype=np.float64),
            "clock_days_per_sec": np.asarray(days_per_sec, dtype=np.float64),
            "span_days": np.asarray(float(span_days), dtype=np.float64),
            "reveal_start_frame": np.asarray(reveal_start_frame, dtype=np.int64),
            "reveal_end_frame": np.asarray(reveal_end_frame, dtype=np.int64),
            "reveal_frames": np.asarray(REVEAL_FRAMES, dtype=np.int64),
        }
    )

    summary["energy_drift_max"] = max_energy_drift
    summary["angmom_drift_max"] = max_angmom_drift
    summary["saturn_moons"] = {
        "parent": parent,
        "start_jd": start_jd,
        "count_pre2025": n_pre,
        "count_new2025": n_new,
        "count_post2025": n_post,
        "count_total": n_total,
        "count_regular": n_regular,
        "count_irregular_prograde": n_irr_pro,
        "count_irregular_retrograde": n_irr_ret,
        "count_prograde": n_prograde,
        "count_outer": n_outer,
        "count_new_prograde": new_pro,
        "count_new_retrograde": new_ret,
        "count_others_2025": COUNT_OTHERS_2025,
        "regular_names": [str(r["name"]) for r in regular],
        "mu_saturn_km3_s2": MU_SATURN_KM3_S2,
        "mu_median_measured": round(mu_median, 1),
        "mu_max_deviation_pct": round(mu_max_dev * 100.0, 3),
        "s2009_s1_implied_mu": round(float(s1_mu), 1),
        "farthest_moon": str(farthest["name"]),
        "farthest_moon_a_mkm": round(float(farthest["a_km"]) / 1e6, 2),
        "widest_moon": str(widest["name"]),
        "widest_apocenter_mkm": round(float(widest["a_km"] * (1.0 + widest["e"])) / 1e6, 2),
        "titan_start_angle_deg": round(titan_angle, 2),
        "titan_a_mkm": round(titan_a_mkm, 2),
        "regular_flatness_max": round(flatness, 4),
        "field_radius_start_mkm": round(float(field_radius_mkm[0]), 2),
        "field_radius_end_mkm": round(float(field_radius_mkm[-1]), 2),
        "pull_back_ratio": round(pull_ratio, 3),
        "clock_days_per_sec": days_per_sec,
        "span_days": round(float(span_days), 4),
        "camera_dist_start": round(float(dist_frame[0]), 2),
        "camera_dist_end": round(float(dist_frame[-1]), 2),
        "reveal_start_sec": REVEAL_START_SEC,
        "reveal_end_sec": REVEAL_END_SEC,
        "reveal_frames": REVEAL_FRAMES,
        "energy_drift_max": max_energy_drift,
        "angmom_drift_max": max_angmom_drift,
        "dense_trail_points": TRAIL_POINTS,
    }
    summary["credits"].append(
        "Moons: NASA/JPL Solar System Dynamics, Planetary Satellite Mean Elements "
        "(pinned catalogue data/jpl_satellites_v1.npz); Ashton et al., Planetary Science "
        "Journal (2025); IAU Minor Planet Center MPEC 2025-E153, 2025-E154, 2025-E155 "
        "(11 March 2025); S/2009 S 1 orbit from its published semi-major axis and period."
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

    # Frame manifest: the camera pulls back from Saturn while the
    # moons run; the clock shows the time of day on 11 March 2025.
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
        day_frac = float(elapsed_days_frame[idx])
        hh = int(day_frac * 24.0)
        mm = int((day_frac * 24.0 - hh) * 60.0)
        frame_meta["clock_text"] = f"11 MAR 2025 {hh:02d}:{mm:02d}"
        frame_meta["rate_label"] = "1 SEC = 48 MINUTES"
    manifest_path = write_frame_manifest(manifest, out_path / "frame_manifest.json")
    summary["frame_manifest_path"] = str(manifest_path)
