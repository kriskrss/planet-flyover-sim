"""S2 Kepler bake: one star on a published Kepler orbit around an empty point.

Truth method: the orbit of the star S2 around Sagittarius A* is taken
from the published orbital elements (Gillessen et al. 2017 and the
GRAVITY collaboration's S2 results): period 16.05 years, semi-major
axis 970 AU, eccentricity 0.885, and a central mass of 4.15 million
solar masses. S2 starts at apocenter and is propagated by solving
Kepler's equation on a half-day grid across two full orbits. The
focus of the ellipse is the system's barycentre. No body sits at the
focus in the truth data, because nothing shines at that point. The
central mass enters the bake through the vis-viva speeds only.

The published elements are rounded values from the orbit fits. The
bake applies the set as published: positions follow the published
period and semi-major axis, and speeds follow the published central
mass through the vis-viva equation. Every on-screen number is
measured from the propagated samples:

- Period: the time between the two pericenter passages inside the
  span, refined by a parabolic fit to the distance samples around
  each passage.
- Pericenter and apocenter distances: the extreme sampled distances.
- Peak speed: the vis-viva speed at pericenter, and its share of the
  speed of light.
- The share of each orbit spent within twice the pericenter
  distance, counted on the dense samples of the first full orbit.
- Conservation check: the specific orbital energy and angular
  momentum of the sampled states. Vis-viva states conserve both by
  construction; the bake measures the drift to prove it.

Display mapping: focus-centred positions at the spec's linear_v1
factor (units_per_phys scene units per AU). The star disc, the trail
thickness and the focus marker are set for visibility in the
template and disclosed in SCRIPT.md.

The calendar-anchored variant (Halley's Comet, film 7 of the Brief
45 slate) declares start_epoch_yr on the orbit: the film opens on
the apocenter passage of that date (9 December 2023 for Halley),
the clock shows calendar years, and the bake also measures the
apocenter speed, the share of the orbit spent beyond a declared
reference distance (Neptune's 30.1 AU for Halley), and the calendar
years of the neighbouring pericenter passages. The Sun sits at the
focus for that variant, so the template draws it there.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import astropy.constants as const
import astropy.units as u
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

DENSE_STEP_DAYS = 0.5
BG_SPHERE_RADIUS_UNITS = 420.0
CLOCK_TEXT_FMT = "+{:.1f} YR"
C_KM_S = float(const.c.to(u.km / u.s).value)
TWO_PI = 2.0 * np.pi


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


_MONTH_NAMES = (
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
)


def _epoch_month_year(epoch_yr: float) -> str:
    """Name the month and year a decimal calendar year falls in."""
    year = int(np.floor(epoch_yr))
    month = int(np.floor((epoch_yr - year) * 12.0)) + 1
    month = min(12, max(1, month))
    return f"{_MONTH_NAMES[month - 1]} {year}"


def solve_kepler_eccentric_anomaly(
    mean_anomaly: np.ndarray, eccentricity: float, tol: float = 1e-13
) -> np.ndarray:
    """Solve Kepler's equation M = E - e sin(E) by Newton iteration.

    The initial guess is the standard high-eccentricity start (pi when
    e > 0.8), which keeps Newton convergent across the whole orbit at
    e = 0.885, including the fast pericenter stretch.
    """
    e = float(eccentricity)
    M = np.mod(np.asarray(mean_anomaly, dtype=np.float64), TWO_PI)
    E = np.pi * np.ones_like(M) if e > 0.8 else M + e * np.sin(M)
    for _ in range(60):
        f = E - e * np.sin(E) - M
        step = f / (1.0 - e * np.cos(E))
        E = E - step
        if float(np.max(np.abs(step))) < tol:
            break
    return E


def propagate_kepler(
    *,
    semi_major_au: float,
    eccentricity: float,
    period_yr: float,
    central_mass_msun: float,
    t_yr: np.ndarray,
    start_at_apocenter: bool = True,
) -> dict[str, np.ndarray]:
    """Propagate one Kepler orbit at the given times (years from start).

    Positions are focus-centred in the orbital plane (pericenter on
    +x, z = 0). Velocities are the exact Kepler states for the central
    mass: magnitude from the vis-viva equation, direction tangent to
    the ellipse. The time law follows the published period.
    """
    a = float(semi_major_au)
    e = float(eccentricity)
    period = float(period_yr)
    mu = G_AU_YR_MSUN * float(central_mass_msun)
    t = np.asarray(t_yr, dtype=np.float64)

    n = TWO_PI / period
    m0 = np.pi if start_at_apocenter else 0.0
    mean_anom = m0 + n * t
    E = solve_kepler_eccentric_anomaly(mean_anom, e)

    cos_E, sin_E = np.cos(E), np.sin(E)
    r_au = a * (1.0 - e * cos_E)
    x = a * (cos_E - e)
    y = a * np.sqrt(1.0 - e * e) * sin_E
    pos = np.stack([x, y, np.zeros_like(x)], axis=1)

    # True anomaly and the perifocal velocity state for this mass.
    cos_nu = (cos_E - e) / (1.0 - e * cos_E)
    sin_nu = (np.sqrt(1.0 - e * e) * sin_E) / (1.0 - e * cos_E)
    p = a * (1.0 - e * e)
    h = np.sqrt(mu * p)
    vx = -(mu / h) * sin_nu
    vy = (mu / h) * (e + cos_nu)
    vel = np.stack([vx, vy, np.zeros_like(vx)], axis=1)

    speed_au_yr = np.sqrt(mu * (2.0 / r_au - 1.0 / a))
    speed_kms = speed_au_yr / KMS_TO_AU_PER_YR
    return {
        "t_yr": t,
        "pos_au": pos,
        "vel_au_yr": vel,
        "r_au": r_au,
        "speed_kms": speed_kms,
        "ecc_anomaly": E,
        "mu": np.asarray(mu, dtype=np.float64),
    }


def _passage_time(t: np.ndarray, r: np.ndarray, idx: int) -> float:
    """Refine an extremum time by a parabola through three samples."""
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


def kepler_stats(
    dense: dict[str, np.ndarray],
    *,
    semi_major_au: float,
    eccentricity: float,
    period_yr: float,
    central_mass_msun: float,
    ref_distance_au: float | None = None,
) -> dict[str, Any]:
    """Measure period, extremes, peak speed and dwell share from samples."""
    t = dense["t_yr"]
    r = dense["r_au"]
    speed = dense["speed_kms"]
    pos = dense["pos_au"]
    vel = dense["vel_au_yr"]
    mu = float(dense["mu"])
    a = float(semi_major_au)
    period = float(period_yr)

    i_min = int(np.argmin(r))
    i_max = int(np.argmax(r))
    pericenter = float(r[i_min])
    apocenter = float(r[i_max])

    # Pericenter passages: local minima of r in each orbit of the span.
    # The span starts at apocenter, so passages sit near P/2 and 3P/2.
    passage_times: list[float] = []
    for centre in (0.5 * period, 1.5 * period):
        lo = int(np.searchsorted(t, centre - 0.25 * period))
        hi = int(np.searchsorted(t, centre + 0.25 * period))
        if hi - lo < 3:
            continue
        j = lo + int(np.argmin(r[lo:hi]))
        passage_times.append(_passage_time(t, r, j))
    if len(passage_times) >= 2:
        measured_period = float(passage_times[1] - passage_times[0])
    elif passage_times:
        measured_period = float(2.0 * passage_times[0])
    else:
        measured_period = period

    peak_speed = float(np.max(speed))
    peak_pct_c = 100.0 * peak_speed / C_KM_S
    apocenter_speed = float(np.min(speed))

    # Dwell share beyond a declared reference distance, counted the
    # same way when the caller declares one (Halley beyond Neptune).
    share_beyond_ref: float | None = None
    if ref_distance_au is not None:
        first_orbit = t < (t[0] + period)
        beyond = r[first_orbit] > float(ref_distance_au)
        share_beyond_ref = 100.0 * float(np.count_nonzero(beyond)) / float(
            np.count_nonzero(first_orbit)
        )

    # Dwell share inside twice the pericenter distance, counted on the
    # dense samples of the first full orbit (uniform grid: the sample
    # share is the time share).
    first_orbit = t < (t[0] + period)
    inside = r[first_orbit] <= 2.0 * pericenter
    share_within_2x = 100.0 * float(np.count_nonzero(inside)) / float(
        np.count_nonzero(first_orbit)
    )

    # Conservation of the sampled states.
    speed2 = np.einsum("ij,ij->i", vel, vel)
    energy = 0.5 * speed2 - mu / r
    energy_ref = -mu / (2.0 * a)
    energy_drift = float(np.max(np.abs(energy - energy_ref)) / abs(energy_ref))
    angmom = pos[:, 0] * vel[:, 1] - pos[:, 1] * vel[:, 0]
    angmom_ref = float(np.sqrt(mu * a * (1.0 - float(eccentricity) ** 2)))
    angmom_drift = float(np.max(np.abs(angmom - angmom_ref)) / abs(angmom_ref))

    result: dict[str, Any] = {
        "period_yr_measured": measured_period,
        "pericenter_au": pericenter,
        "apocenter_au": apocenter,
        "peak_speed_kms": peak_speed,
        "apocenter_speed_kms": apocenter_speed,
        "peak_speed_pct_c": peak_pct_c,
        "share_within_2x_pct": share_within_2x,
        "energy_drift_max": energy_drift,
        "angmom_drift_max": angmom_drift,
        "pericenter_passage_times_yr": passage_times,
    }
    if share_beyond_ref is not None:
        result["share_beyond_ref_pct"] = share_beyond_ref
    return result


def bake_kepler_orbit(
    spec: Any,
    out_path: Path,
    resolved_data: Path,
    time_curve: dict[str, Any],
    npz_payload: dict[str, Any],
    summary: dict[str, Any],
) -> None:
    """Fill npz_payload and summary for a kepler_orbit film."""
    orbits = spec.subjects.kepler_orbits
    if len(orbits) != 1:
        raise ValueError(
            f"kepler_orbit films declare exactly one kepler_orbits entry, got {len(orbits)}"
        )
    orb = orbits[0]
    a = float(orb.semi_major_au)
    e = float(orb.eccentricity)
    period = float(orb.period_yr)
    mass = float(orb.central_mass_msun)
    calendar = orb.start_epoch_yr is not None
    start_epoch = float(orb.start_epoch_yr) if calendar else None

    t_yr: np.ndarray = time_curve["t_yr"]
    t_sec: np.ndarray = time_curve["t_sec"]
    rel_yr = t_yr - t_yr[0]
    # The dense grid covers the full clock schedule span: the last
    # frame sits one frame step before the schedule end, so add it back.
    span_yr = float(rel_yr[-1]) + float(time_curve["rate_yr_per_sec"][-1]) / float(
        spec.fps
    )
    min_span = float(orb.orbits) * period
    if span_yr < min_span - 1e-6:
        raise ValueError(
            f"kepler_orbit span must cover {float(orb.orbits):g} full orbit(s) "
            f"({min_span:.2f} yr), got {span_yr:.3f} yr"
        )

    n_dense = int(np.ceil(span_yr * DAYS_PER_JULIAN_YR / DENSE_STEP_DAYS)) + 1
    dense_t = np.arange(n_dense, dtype=np.float64) * (DENSE_STEP_DAYS / DAYS_PER_JULIAN_YR)
    dense = propagate_kepler(
        semi_major_au=a,
        eccentricity=e,
        period_yr=period,
        central_mass_msun=mass,
        t_yr=dense_t,
    )
    stats = kepler_stats(
        dense,
        semi_major_au=a,
        eccentricity=e,
        period_yr=period,
        central_mass_msun=mass,
        ref_distance_au=(
            float(orb.reference_ring_au) if orb.reference_ring_au is not None else None
        ),
    )

    frame = propagate_kepler(
        semi_major_au=a,
        eccentricity=e,
        period_yr=period,
        central_mass_msun=mass,
        t_yr=rel_yr,
    )

    units_per_phys = float(spec.scale_map.units_per_phys)
    frame_scene = frame["pos_au"] * units_per_phys
    dense_scene = dense["pos_au"] * units_per_phys
    n_frames = len(t_yr)

    # One full orbit of dense samples, closed, for the faint reference
    # ellipse the template draws under the bright trail.
    one_orbit = dense_t <= period + 1e-9
    ellipse_scene = dense_scene[one_orbit]

    # Ellipse centre in scene units (focus at the origin, pericenter
    # toward +x, so the centre sits at x = -a e).
    center_scene = np.array([-a * e * units_per_phys, 0.0, 0.0], dtype=np.float64)

    npz_payload.update(
        {
            "kepler_names": np.asarray([orb.name]),
            "star_pos_au": frame["pos_au"],
            "star_scene_xyz": frame_scene,
            "focus_scene_xyz": np.zeros((n_frames, 3), dtype=np.float64),
            "center_scene_xyz": np.tile(center_scene, (n_frames, 1)),
            "dist_au_frame": frame["r_au"],
            "speed_kms_frame": frame["speed_kms"],
            "dense_t_yr": dense_t + t_yr[0],
            "dense_star_scene_xyz": dense_scene,
            "ellipse_scene_xyz": ellipse_scene,
            "period_yr_measured": np.asarray(stats["period_yr_measured"], dtype=np.float64),
            "pericenter_au": np.asarray(stats["pericenter_au"], dtype=np.float64),
            "apocenter_au": np.asarray(stats["apocenter_au"], dtype=np.float64),
            "peak_speed_kms": np.asarray(stats["peak_speed_kms"], dtype=np.float64),
            "peak_speed_pct_c": np.asarray(stats["peak_speed_pct_c"], dtype=np.float64),
            "share_within_2x_pct": np.asarray(stats["share_within_2x_pct"], dtype=np.float64),
            "central_mass_msun": np.asarray(mass, dtype=np.float64),
            "semi_major_au": np.asarray(a, dtype=np.float64),
            "eccentricity": np.asarray(e, dtype=np.float64),
            "units_per_au": np.asarray(units_per_phys, dtype=np.float64),
            "energy_drift_max": np.asarray(stats["energy_drift_max"], dtype=np.float64),
            "angmom_drift_max": np.asarray(stats["angmom_drift_max"], dtype=np.float64),
        }
    )
    if orb.sun_at_focus:
        # Display radii for the Sun-at-focus variant (Halley): the
        # Sun disc and the comet disc are sized so the comet still
        # clears the Sun's disc at pericenter, and both are
        # disclosed as scaled for visibility in SCRIPT.md.
        npz_payload["sun_at_focus"] = np.asarray(1.0, dtype=np.float64)
        npz_payload["sun_radius_units"] = np.asarray(0.42, dtype=np.float64)
        npz_payload["star_radius_units"] = np.asarray(0.15, dtype=np.float64)
    if orb.reference_ring_au is not None:
        ring_r = float(orb.reference_ring_au) * units_per_phys
        ring_ang = np.linspace(0.0, TWO_PI, 361)
        npz_payload["reference_ring_scene_xyz"] = np.stack(
            [ring_r * np.cos(ring_ang), ring_r * np.sin(ring_ang), np.zeros(361)],
            axis=1,
        )
        npz_payload["ref_distance_au"] = np.asarray(
            float(orb.reference_ring_au), dtype=np.float64
        )
        npz_payload["share_beyond_ref_pct"] = np.asarray(
            stats["share_beyond_ref_pct"], dtype=np.float64
        )
    if calendar:
        passages = stats["pericenter_passage_times_yr"]
        half_span = float(passages[0]) if passages else 0.5 * float(stats["period_yr_measured"])
        npz_payload["start_epoch_yr"] = np.asarray(start_epoch, dtype=np.float64)
        npz_payload["aphelion_speed_kms"] = np.asarray(
            stats["apocenter_speed_kms"], dtype=np.float64
        )
        npz_payload["aphelion_date_text"] = np.asarray(_epoch_month_year(start_epoch))
        npz_payload["next_perihelion_yr"] = np.asarray(
            start_epoch + half_span, dtype=np.float64
        )
        npz_payload["prev_perihelion_yr"] = np.asarray(
            start_epoch - half_span, dtype=np.float64
        )
    summary["energy_drift_max"] = float(stats["energy_drift_max"])
    summary["angmom_drift_max"] = float(stats["angmom_drift_max"])
    summary["kepler_orbit"] = {
        "name": orb.name,
        "central_mass_msun": mass,
        "period_yr_elements": period,
        "semi_major_au": a,
        "eccentricity": e,
        "span_years": round(float(span_yr), 4),
        "dense_samples": int(len(dense_t)),
        "dense_step_days": DENSE_STEP_DAYS,
        "period_yr_measured": round(float(stats["period_yr_measured"]), 4),
        "pericenter_au": round(float(stats["pericenter_au"]), 3),
        "apocenter_au": round(float(stats["apocenter_au"]), 3),
        "peak_speed_kms": round(float(stats["peak_speed_kms"]), 1),
        "peak_speed_pct_c": round(float(stats["peak_speed_pct_c"]), 3),
        "share_within_2x_pct": round(float(stats["share_within_2x_pct"]), 2),
        "units_per_au": float(units_per_phys),
    }
    if orb.reference_ring_au is not None:
        summary["kepler_orbit"]["aphelion_speed_kms"] = round(
            float(stats["apocenter_speed_kms"]), 3
        )
        summary["kepler_orbit"]["ref_distance_au"] = float(orb.reference_ring_au)
        summary["kepler_orbit"]["share_beyond_ref_pct"] = round(
            float(stats["share_beyond_ref_pct"]), 2
        )
    if calendar:
        passages = stats["pericenter_passage_times_yr"]
        half_span = float(passages[0]) if passages else 0.5 * float(stats["period_yr_measured"])
        summary["kepler_orbit"]["start_epoch_yr"] = start_epoch
        summary["kepler_orbit"]["aphelion_date_text"] = _epoch_month_year(start_epoch)
        summary["kepler_orbit"]["next_perihelion_yr"] = round(start_epoch + half_span, 3)
        summary["kepler_orbit"]["prev_perihelion_yr"] = round(start_epoch - half_span, 3)
    if orb.elements_source:
        summary["credits"].append(f"Orbital elements: {orb.elements_source}.")
    else:
        summary["credits"].append(
            "Orbital elements: Gillessen et al. 2017 and the GRAVITY collaboration (S2)."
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

    # Frame manifest: camera targets are the ellipse centre for the
    # wide beats and S2 itself through the pericenter whips.
    anchor_map = {
        "center": center_scene,
        "focus": np.zeros(3, dtype=np.float64),
        orb.name.lower().replace(" ", "_"): frame_scene,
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
    # Plain-words clock: elapsed years with one decimal, and the live
    # rate stated in months per second from the true schedule. The
    # calendar-anchored variant shows the calendar year instead, so
    # the count runs through the years the panel names.
    for idx, frame_meta in enumerate(manifest["frames"]):
        if calendar:
            frame_meta["clock_text"] = f"YEAR {float(t_yr[idx]):.1f}"
        else:
            frame_meta["clock_text"] = CLOCK_TEXT_FMT.format(float(t_yr[idx]))
        frame_meta["rate_label"] = _rate_label(float(time_curve["rate_yr_per_sec"][idx]))
    manifest_path = write_frame_manifest(manifest, out_path / "frame_manifest.json")
    summary["frame_manifest_path"] = str(manifest_path)
