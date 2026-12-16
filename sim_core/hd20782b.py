"""HD 20782 b bake: two full orbits of the most eccentric planet known.

Truth method: exact Keplerian propagation of HD 20782 b on its
published orbit. The semi-major axis (1.3804 AU) and eccentricity
(0.956) are the Kane et al. (2016) solution, the same elements the
Phase 3 A2 integrator acceptance case integrates for this orbit
(tests/test_integrators_a2.py). The period (597.0643 days) is the
NASA Exoplanet Archive composite value pinned in the repo catalogue
(data/exoplanets_pinned.npz). The host mass is not taken from a
table: it is the mass Kepler's third law requires for the published
semi-major axis and period to describe one orbit,
M = a^3 / P^2 = 0.9846 solar masses, so the propagated states are
exact Kepler states of one consistent orbit and their two-body
energy and angular momentum hold to solver precision. Nothing is
fitted: the period is read back from successive pericenter passages
of the propagation, the pericenter and apocenter from its radius
extremes, the speed ratio from the vis-viva speeds at the apsides,
and the starlight flux ratio from the inverse-square law between
the same two distances.

The film covers two full orbits at one constant clock rate
(39.80 days per second), opening at apocenter: the planet coasts
slowly out at 2.70 AU, falls inward for most of a year, then whips
around the star at 0.06 AU in days and climbs back out. The speed
contrast (44.5x) and the flux contrast (1,976x) read from the
trace and the HUD counters, not from a variable clock.

Display mapping (declared): the true orbit is drawn at one linear
factor (20.0 scene units per AU) with the star at the focus and the
pericenter on +x; the drawn eccentricity is the true 0.956 (an
exaggeration factor of 1.0, because the stretched ellipse is the
film's fact). Three dashed cyan circles centred on the star mark
the orbit distances of Mercury (0.39 AU), Earth (1.00 AU) and Mars
(1.52 AU). The star disc and the planet disc are enlarged so they
stay readable; at the drawn scale the planet's centre passes
1.21 units from the star's centre at pericenter, outside the drawn
star radius of 0.70 units. Every printed number (distances, speeds,
fluxes, the period, the day count) is the true value from this
bake; only the drawn sizes are scaled.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from sim_core.catalogues import HYGCatalogue
from sim_core.constants import DAYS_PER_JULIAN_YR
from sim_core.kepler_orbit import kepler_stats, propagate_kepler
from sim_core.milkyway import (
    CameraAnchorInterpolator,
    build_frame_manifest,
    load_hyg_slice,
    write_frame_manifest,
)
from sim_core.seasons import display_radius

# Published orbit (see module docstring): Kane et al. 2016 elements,
# NASA Exoplanet Archive composite period.
PUBLISHED_SEMI_MAJOR_AU = 1.3804
PUBLISHED_ECCENTRICITY = 0.956
PUBLISHED_PERIOD_DAYS = 597.0643
DENSE_STEP_DAYS = 0.25
BG_SPHERE_RADIUS_UNITS = 420.0
C_KM_S = 299792.458
TWO_PI = 2.0 * np.pi


def central_mass_msun(semi_major_au: float, period_days: float) -> float:
    """Host mass (solar masses) Kepler's third law gives for a and P.

    With G_AU_YR_MSUN = 4 pi^2 in AU-year-solar-mass units, the
    period in years obeys P^2 = a^3 / M, so M = a^3 / P^2.
    """
    period_yr = float(period_days) / DAYS_PER_JULIAN_YR
    return float(semi_major_au) ** 3 / period_yr**2


def flux_relative_earth(dist_au: np.ndarray) -> np.ndarray:
    """Starlight flux at dist_au, in units of the flux at 1 AU."""
    r = np.asarray(dist_au, dtype=np.float64)
    return 1.0 / (r * r)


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


def bake_hd20782b(
    spec: Any,
    out_path: Path,
    resolved_data: Path,
    time_curve: dict[str, Any],
    npz_payload: dict[str, Any],
    summary: dict[str, Any],
) -> None:
    """Fill npz_payload and summary for an hd20782b film."""
    cfg = spec.subjects.hd20782b
    if cfg is None:
        raise ValueError("hd20782b films must declare subjects.hd20782b")
    planet_name = str(cfg.planet)
    a = float(cfg.semi_major_au)
    ecc = float(cfg.eccentricity)
    period_days = float(cfg.period_days)
    period_yr = period_days / DAYS_PER_JULIAN_YR
    mass = central_mass_msun(a, period_days)
    units_per_phys = float(spec.scale_map.units_per_phys)
    ref_names = [str(rc.name) for rc in cfg.ref_circles]
    ref_radii = np.asarray([float(rc.radius_au) for rc in cfg.ref_circles], dtype=np.float64)

    t_yr: np.ndarray = time_curve["t_yr"]
    t_sec: np.ndarray = time_curve["t_sec"]
    n_frames = len(t_yr)
    span_days = float(t_yr[-1] - t_yr[0]) * DAYS_PER_JULIAN_YR + float(
        time_curve["rate_yr_per_sec"][-1]
    ) / float(spec.fps) * DAYS_PER_JULIAN_YR
    if abs(span_days - 2.0 * period_days) > 0.05:
        raise ValueError(
            f"clock span {span_days:.4f} days is not two full orbits "
            f"({2.0 * period_days:.4f} days); fix the spec clock rate"
        )
    days_per_sec = float(time_curve["rate_yr_per_sec"][0]) * DAYS_PER_JULIAN_YR
    elapsed_yr = t_yr - t_yr[0]
    elapsed_days_frame = elapsed_yr * DAYS_PER_JULIAN_YR

    # --- Exact Kepler propagation: frames and a dense grid. ---
    frame_prop = propagate_kepler(
        semi_major_au=a,
        eccentricity=ecc,
        period_yr=period_yr,
        central_mass_msun=mass,
        t_yr=elapsed_yr,
        start_at_apocenter=True,
    )
    n_dense = int(np.ceil(span_days / DENSE_STEP_DAYS)) + 1
    dense_days = np.arange(n_dense, dtype=np.float64) * DENSE_STEP_DAYS
    dense_days = dense_days[dense_days <= span_days + 1e-9]
    if dense_days[-1] < span_days:
        dense_days = np.append(dense_days, span_days)
    dense_prop = propagate_kepler(
        semi_major_au=a,
        eccentricity=ecc,
        period_yr=period_yr,
        central_mass_msun=mass,
        t_yr=dense_days / DAYS_PER_JULIAN_YR,
        start_at_apocenter=True,
    )
    stats = kepler_stats(
        dense_prop,
        semi_major_au=a,
        eccentricity=ecc,
        period_yr=period_yr,
        central_mass_msun=mass,
    )

    period_days_meas = float(stats["period_yr_measured"]) * DAYS_PER_JULIAN_YR
    r_peri = float(stats["pericenter_au"])
    r_ap = float(stats["apocenter_au"])
    speed_peri = float(stats["peak_speed_kms"])
    speed_ap = float(stats["apocenter_speed_kms"])
    speed_ratio = speed_peri / speed_ap
    flux_ratio = (r_ap / r_peri) ** 2
    ecc_meas = (r_ap - r_peri) / (r_ap + r_peri)
    energy_drift = float(stats["energy_drift_max"])
    angmom_drift = float(stats["angmom_drift_max"])
    passage_days = [
        float(t) * DAYS_PER_JULIAN_YR for t in stats["pericenter_passage_times_yr"]
    ]
    passage_t_sec = [float(d) / days_per_sec for d in passage_days]

    # Hard truth checks on the propagation itself (see the module
    # docstring): the measured period, apsides and eccentricity must
    # reproduce the published orbit, the speed and flux ratios must
    # match the analytic apsidal ratios, and the sampled states must
    # conserve energy and angular momentum.
    if abs(period_days_meas - period_days) > 1.0:
        raise ValueError(
            f"measured period {period_days_meas:.4f} days differs from published "
            f"{period_days} by more than 1 day"
        )
    if abs(r_peri - a * (1.0 - ecc)) > 0.002:
        raise ValueError(
            f"measured pericenter {r_peri:.5f} AU differs from a(1-e) "
            f"{a * (1.0 - ecc):.5f} by more than 0.002 AU"
        )
    if abs(r_ap - a * (1.0 + ecc)) > 0.005:
        raise ValueError(
            f"measured apocenter {r_ap:.5f} AU differs from a(1+e) "
            f"{a * (1.0 + ecc):.5f} by more than 0.005 AU"
        )
    if abs(ecc_meas - ecc) > 0.002:
        raise ValueError(
            f"measured eccentricity {ecc_meas:.5f} differs from published "
            f"{ecc} by more than 0.002"
        )
    analytic_ratio = (1.0 + ecc) / (1.0 - ecc)
    if abs(speed_ratio - analytic_ratio) > 0.5:
        raise ValueError(
            f"measured speed ratio {speed_ratio:.3f} differs from the analytic "
            f"apsidal ratio {analytic_ratio:.3f} by more than 0.5"
        )
    if abs(flux_ratio - analytic_ratio**2) > 60.0:
        raise ValueError(
            f"measured flux ratio {flux_ratio:.1f} differs from the analytic "
            f"inverse-square ratio {analytic_ratio**2:.1f} by more than 60"
        )
    if energy_drift > 1e-6 or angmom_drift > 1e-6:
        raise ValueError(
            f"Kepler state drift too large: energy {energy_drift:.3e}, "
            f"angmom {angmom_drift:.3e}"
        )

    # --- Display mapping: true geometry at one linear factor. ---
    frame_pos = np.asarray(frame_prop["pos_au"], dtype=np.float64)
    dense_pos = np.asarray(dense_prop["pos_au"], dtype=np.float64)
    frame_scene = frame_pos * units_per_phys
    dense_scene = dense_pos * units_per_phys
    frame_r = np.asarray(frame_prop["r_au"], dtype=np.float64)
    frame_speed_kms = np.asarray(frame_prop["speed_kms"], dtype=np.float64)
    frame_flux = flux_relative_earth(frame_r)

    # The drawn ellipse itself: one full turn of true anomaly on the
    # true ellipse (pericenter on +x, star at the focus).
    nu_grid = np.linspace(0.0, TWO_PI, 721)
    r_ellipse = display_radius(a, ecc, nu_grid)
    ellipse_scene = np.stack(
        [
            r_ellipse * np.cos(nu_grid),
            r_ellipse * np.sin(nu_grid),
            np.zeros_like(nu_grid),
        ],
        axis=1,
    ) * units_per_phys
    center_scene = np.array([-a * ecc, 0.0, 0.0], dtype=np.float64) * units_per_phys
    ref_radii_units = ref_radii * units_per_phys

    npz_payload.update(
        {
            "kepler_names": np.asarray([planet_name]),
            "star_pos_au": frame_pos,
            "star_scene_xyz": frame_scene,
            "focus_scene_xyz": np.zeros((n_frames, 3), dtype=np.float64),
            "center_scene_xyz": np.tile(center_scene, (n_frames, 1)),
            "dist_au_frame": frame_r,
            "speed_kms_frame": frame_speed_kms,
            "dense_t_yr": t_yr[0] + dense_days / DAYS_PER_JULIAN_YR,
            "dense_star_scene_xyz": dense_scene,
            "dense_elapsed_days": dense_days,
            "ellipse_scene_xyz": ellipse_scene,
            "period_yr_measured": np.asarray(float(stats["period_yr_measured"]), dtype=np.float64),
            "pericenter_au": np.asarray(r_peri, dtype=np.float64),
            "apocenter_au": np.asarray(r_ap, dtype=np.float64),
            "peak_speed_kms": np.asarray(speed_peri, dtype=np.float64),
            "peak_speed_pct_c": np.asarray(float(stats["peak_speed_pct_c"]), dtype=np.float64),
            "share_within_2x_pct": np.asarray(float(stats["share_within_2x_pct"]), dtype=np.float64),
            "central_mass_msun": np.asarray(mass, dtype=np.float64),
            "semi_major_au": np.asarray(a, dtype=np.float64),
            "eccentricity": np.asarray(ecc, dtype=np.float64),
            "units_per_au": np.asarray(units_per_phys, dtype=np.float64),
            "energy_drift_max": np.asarray(energy_drift, dtype=np.float64),
            "angmom_drift_max": np.asarray(angmom_drift, dtype=np.float64),
            "sun_at_focus": np.asarray(1.0, dtype=np.float64),
            "sun_radius_units": np.asarray(float(cfg.sun_radius_units), dtype=np.float64),
            "star_radius_units": np.asarray(float(cfg.planet_radius_units), dtype=np.float64),
            # HD 20782 b truth.
            "flux_earth_frame": frame_flux,
            "elapsed_days_frame": elapsed_days_frame,
            "apocenter_speed_kms": np.asarray(speed_ap, dtype=np.float64),
            "speed_ratio": np.asarray(speed_ratio, dtype=np.float64),
            "flux_ratio": np.asarray(flux_ratio, dtype=np.float64),
            "flux_at_pericenter": np.asarray(float(flux_relative_earth(np.asarray(r_peri))), dtype=np.float64),
            "flux_at_apocenter": np.asarray(float(flux_relative_earth(np.asarray(r_ap))), dtype=np.float64),
            "period_days_measured": np.asarray(period_days_meas, dtype=np.float64),
            "pericenter_passage_days": np.asarray(passage_days, dtype=np.float64),
            "pericenter_passage_t_sec": np.asarray(passage_t_sec, dtype=np.float64),
            "ref_circle_names": np.asarray(ref_names),
            "ref_circle_radii_au": ref_radii,
            "ref_circle_radii_units": ref_radii_units,
            "eccentricity_display": np.asarray(ecc, dtype=np.float64),
        }
    )

    summary["energy_drift_max"] = energy_drift
    summary["angmom_drift_max"] = angmom_drift
    summary["hd20782b"] = {
        "planet": planet_name,
        "star": str(cfg.star),
        "semi_major_au": a,
        "eccentricity": ecc,
        "period_days_published": period_days,
        "period_days_measured": round(period_days_meas, 4),
        "period_agreement_days": round(abs(period_days_meas - period_days), 4),
        "central_mass_msun_derived": round(mass, 6),
        "span_days": round(float(span_days), 4),
        "orbits_in_film": 2,
        "days_per_sec": round(float(days_per_sec), 4),
        "pericenter_au": round(r_peri, 6),
        "apocenter_au": round(r_ap, 6),
        "eccentricity_measured": round(ecc_meas, 6),
        "speed_at_pericenter_kms": round(speed_peri, 3),
        "speed_at_apocenter_kms": round(speed_ap, 3),
        "speed_ratio": round(speed_ratio, 4),
        "flux_at_pericenter_x_earth": round(float(flux_relative_earth(np.asarray(r_peri))), 2),
        "flux_at_apocenter_x_earth": round(float(flux_relative_earth(np.asarray(r_ap))), 4),
        "flux_ratio": round(flux_ratio, 2),
        "share_within_2x_pct": round(float(stats["share_within_2x_pct"]), 3),
        "pericenter_passage_days": [round(float(d), 3) for d in passage_days],
        "pericenter_passage_t_sec": [round(float(t), 3) for t in passage_t_sec],
        "energy_drift_max": energy_drift,
        "angmom_drift_max": angmom_drift,
        "dense_samples": int(len(dense_days)),
        "dense_step_days": DENSE_STEP_DAYS,
        "ref_circles": [
            {"name": name, "radius_au": float(r)}
            for name, r in zip(ref_names, ref_radii)
        ],
        "units_per_au": float(units_per_phys),
    }
    summary["credits"].append(
        "Orbit: Kane et al. 2016 (ApJ 821, 65); NASA Exoplanet Archive."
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

    # Frame manifest: the camera holds on the ellipse centre while
    # the planet runs its two orbits around the star at the focus;
    # the clock shows the elapsed day count.
    anchor_map = {
        "center": center_scene,
        "focus": np.zeros(3, dtype=np.float64),
        "sun": np.zeros((n_frames, 3), dtype=np.float64),
        "planet": frame_scene,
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
        frame_meta["clock_text"] = f"DAY {float(elapsed_days_frame[idx]):.0f}"
        frame_meta["rate_label"] = _rate_label(float(time_curve["rate_yr_per_sec"][idx]))
    manifest_path = write_frame_manifest(manifest, out_path / "frame_manifest.json")
    summary["frame_manifest_path"] = str(manifest_path)
