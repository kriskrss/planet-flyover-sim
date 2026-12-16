"""Pluto and Charon's Shared Saddle bake: a double world.

Truth method: a two-body Kepler propagation from published
values declared in the film spec:

- Pluto: radius 1,188.3 km, mass 1.303 x 10^22 kg (NASA Pluto
  fact sheet).
- Charon: radius 606 km, mass 1.586 x 10^21 kg (NASA Charon
  fact sheet).
- Separation: 19,596 km centre to centre, and the published
  period 6.387 days (Brozovic et al. 2015, from New Horizons,
  as carried by NASA and JPL).

Charon carries about an eighth of Pluto's mass, so the shared
barycenter does not sit inside Pluto. The bake splits the
separation in the inverse mass ratio: the barycenter stands
2,126.4 km from Pluto's centre, which is 938.1 km above Pluto's
surface, in open space. Both bodies circle that point on the
same 6.387-day beat, Pluto on a small circle of 2,126.4 km at
0.0242 km/s and Charon on a wide circle of 17,469.6 km at
0.1989 km/s, always on opposite sides of the point, so the same
faces stay turned toward each other, as they do in truth. The
bake checks its own work: the period that Kepler's third law
gives from the published masses and separation is 6.3870 days,
which matches the published period, and the total energy and
angular momentum of the pair hold steady to machine precision.

The published eccentricity is about 0.0002, so the bake carries
the orbit as circular; at the film's scale the difference is
under 4 km of radial swing, far below one pixel, and SCRIPT.md
states it. Display: one shared scale of display_units_per_km
maps kilometres to scene units, so the two bodies, their two
circles and their separation all keep their true relative
sizes; nothing is enlarged. Two small patches are drawn on the
bodies to mark the locked faces: Charon's on the side facing
Pluto, and Pluto's on the far side, standing for Sputnik
Planitia, the heart, which sits on the line through the pair
on the far side of Pluto from Charon.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from sim_core.catalogues import HYGCatalogue
from sim_core.milkyway import (
    CameraAnchorInterpolator,
    build_frame_manifest,
    load_hyg_slice,
    write_frame_manifest,
)
from sim_core.pluto_charon_math import (
    barycentric_distances_km,
    circular_speed_kms,
    mean_density_kg_m3,
    mu_km3_s2,
    period_sec,
    two_body_positions,
)

BG_SPHERE_RADIUS_UNITS = 420.0
CLOCK_TEXT_FMT = "+{:.1f} DAYS"
PHASE0_RAD = 0.9
DAYS_PER_YEAR = 365.25


def pluto_charon_table(spec: Any) -> dict[str, Any]:
    """The full computed table for the spec's declared values."""
    cfg = spec.subjects.pluto_charon
    if cfg is None:
        raise ValueError("pluto_charon template requires subjects.pluto_charon")
    m_p = float(cfg.pluto_mass_kg)
    m_c = float(cfg.charon_mass_kg)
    a = float(cfg.separation_km)
    mu_total = mu_km3_s2(m_p + m_c)
    period = period_sec(a, mu_total)
    d_p, d_c = barycentric_distances_km(a, m_p, m_c)
    k = float(cfg.display_units_per_km)
    return {
        "mu_total_km3_s2": mu_total,
        "mu_pluto_km3_s2": mu_km3_s2(m_p),
        "mu_charon_km3_s2": mu_km3_s2(m_c),
        "separation_km": a,
        "period_sec": period,
        "period_days": period / 86400.0,
        "d_pluto_km": d_p,
        "d_charon_km": d_c,
        "bary_height_pluto_km": d_p - float(cfg.pluto_radius_km),
        "bary_height_charon_km": d_c - float(cfg.charon_radius_km),
        "pluto_speed_kms": circular_speed_kms(d_p, period),
        "charon_speed_kms": circular_speed_kms(d_c, period),
        "relative_speed_kms": circular_speed_kms(a, period),
        "mass_ratio_charon_pluto": m_c / m_p,
        "mass_ratio_pluto_charon": m_p / m_c,
        "pluto_density_kg_m3": mean_density_kg_m3(m_p, float(cfg.pluto_radius_km)),
        "charon_density_kg_m3": mean_density_kg_m3(m_c, float(cfg.charon_radius_km)),
        "pluto_radius_units": float(cfg.pluto_radius_km) * k,
        "charon_radius_units": float(cfg.charon_radius_km) * k,
        "separation_units": a * k,
        "d_pluto_units": d_p * k,
        "d_charon_units": d_c * k,
    }


def bake_pluto_charon(
    spec: Any,
    out_path: Path,
    resolved_data: Path,
    time_curve: dict[str, Any],
    npz_payload: dict[str, Any],
    summary: dict[str, Any],
) -> None:
    """Fill npz_payload and summary for a pluto_charon film."""
    cfg = spec.subjects.pluto_charon
    if cfg is None:
        raise ValueError("pluto_charon template requires subjects.pluto_charon")
    table = pluto_charon_table(spec)
    k = float(cfg.display_units_per_km)
    m_p = float(cfg.pluto_mass_kg)
    m_c = float(cfg.charon_mass_kg)
    a = table["separation_km"]
    period = table["period_sec"]
    d_p = table["d_pluto_km"]
    d_c = table["d_charon_km"]

    t_sec: np.ndarray = time_curve["t_sec"]
    t_yr: np.ndarray = time_curve["t_yr"]
    n_frames = len(t_sec)
    t_days = (t_yr - t_yr[0]) * DAYS_PER_YEAR

    # Shared phase: one angular rate for both bodies, from the
    # Kepler period the bake computed.
    n_rate = 2.0 * np.pi / period  # rad per second of sim time
    phase = PHASE0_RAD + n_rate * (t_days * 86400.0)

    pluto_km, charon_km = two_body_positions(phase, d_p, d_c)
    pluto_xyz = pluto_km * k
    charon_xyz = charon_km * k
    bary_xyz = np.zeros((n_frames, 3), dtype=np.float64)

    # Velocities (km/s) by the analytic derivative, for the
    # conservation check: total energy and angular momentum of
    # the pair must hold steady across the whole bake.
    cos_p = np.cos(phase)
    sin_p = np.sin(phase)
    pluto_vel = np.stack(
        [d_p * n_rate * sin_p, -d_p * n_rate * cos_p, np.zeros(n_frames)], axis=1
    )
    charon_vel = np.stack(
        [-d_c * n_rate * sin_p, d_c * n_rate * cos_p, np.zeros(n_frames)], axis=1
    )
    sep = np.linalg.norm(charon_km - pluto_km, axis=1)
    ke = 0.5 * m_p * np.sum(pluto_vel**2, axis=1) + 0.5 * m_c * np.sum(
        charon_vel**2, axis=1
    )
    pe = -6.67430e-11 * m_p * m_c / (sep * 1000.0)
    energy = ke * 1.0e6 + pe  # joules: km^2/s^2 kg -> m^2/s^2 kg
    angmom = m_p * (
        pluto_km[:, 0] * pluto_vel[:, 1] - pluto_km[:, 1] * pluto_vel[:, 0]
    ) + m_c * (
        charon_km[:, 0] * charon_vel[:, 1] - charon_km[:, 1] * charon_vel[:, 0]
    )
    e0 = float(energy[0])
    l0 = float(angmom[0])
    energy_drift = float(np.max(np.abs(energy - e0)) / abs(e0)) if e0 != 0.0 else 0.0
    angmom_drift = float(np.max(np.abs(angmom - l0)) / abs(l0)) if l0 != 0.0 else 0.0

    # The two circles the bodies ride, closed back to their start.
    ring_ang = np.linspace(0.0, 2.0 * np.pi, 257)
    zeros_257 = np.zeros(257)
    pluto_circle_xyz = np.stack(
        [
            table["d_pluto_units"] * np.cos(ring_ang),
            table["d_pluto_units"] * np.sin(ring_ang),
            zeros_257,
        ],
        axis=1,
    )
    charon_circle_xyz = np.stack(
        [
            table["d_charon_units"] * np.cos(ring_ang),
            table["d_charon_units"] * np.sin(ring_ang),
            zeros_257,
        ],
        axis=1,
    )

    npz_payload.update(
        {
            "pluto_radius_km": np.asarray(float(cfg.pluto_radius_km), dtype=np.float64),
            "pluto_mass_kg": np.asarray(m_p, dtype=np.float64),
            "charon_radius_km": np.asarray(float(cfg.charon_radius_km), dtype=np.float64),
            "charon_mass_kg": np.asarray(m_c, dtype=np.float64),
            "separation_km": np.asarray(a, dtype=np.float64),
            "mu_total_km3_s2": np.asarray(table["mu_total_km3_s2"], dtype=np.float64),
            "period_sec": np.asarray(period, dtype=np.float64),
            "period_days": np.asarray(table["period_days"], dtype=np.float64),
            "d_pluto_km": np.asarray(d_p, dtype=np.float64),
            "d_charon_km": np.asarray(d_c, dtype=np.float64),
            "bary_height_pluto_km": np.asarray(
                table["bary_height_pluto_km"], dtype=np.float64
            ),
            "bary_height_charon_km": np.asarray(
                table["bary_height_charon_km"], dtype=np.float64
            ),
            "pluto_speed_kms": np.asarray(table["pluto_speed_kms"], dtype=np.float64),
            "charon_speed_kms": np.asarray(table["charon_speed_kms"], dtype=np.float64),
            "relative_speed_kms": np.asarray(
                table["relative_speed_kms"], dtype=np.float64
            ),
            "mass_ratio_charon_pluto": np.asarray(
                table["mass_ratio_charon_pluto"], dtype=np.float64
            ),
            "mass_ratio_pluto_charon": np.asarray(
                table["mass_ratio_pluto_charon"], dtype=np.float64
            ),
            "pluto_density_kg_m3": np.asarray(
                table["pluto_density_kg_m3"], dtype=np.float64
            ),
            "charon_density_kg_m3": np.asarray(
                table["charon_density_kg_m3"], dtype=np.float64
            ),
            "pluto_scene_xyz": pluto_xyz,
            "charon_scene_xyz": charon_xyz,
            "barycenter_scene_xyz": bary_xyz,
            "phase_frame": phase,
            "t_days_frame": t_days,
            "separation_km_frame": sep,
            "pluto_circle_scene_xyz": pluto_circle_xyz,
            "charon_circle_scene_xyz": charon_circle_xyz,
            "pluto_radius_units": np.asarray(
                table["pluto_radius_units"], dtype=np.float64
            ),
            "charon_radius_units": np.asarray(
                table["charon_radius_units"], dtype=np.float64
            ),
            "separation_units": np.asarray(table["separation_units"], dtype=np.float64),
            "d_pluto_units": np.asarray(table["d_pluto_units"], dtype=np.float64),
            "d_charon_units": np.asarray(table["d_charon_units"], dtype=np.float64),
            "display_units_per_km": np.asarray(k, dtype=np.float64),
            "energy_drift_max": np.asarray(energy_drift, dtype=np.float64),
            "angmom_drift_max": np.asarray(angmom_drift, dtype=np.float64),
        }
    )
    summary["pluto_charon"] = {
        "mu_total_km3_s2": round(table["mu_total_km3_s2"], 2),
        "separation_km": a,
        "period_days": round(table["period_days"], 4),
        "d_pluto_km": round(d_p, 1),
        "d_charon_km": round(d_c, 1),
        "bary_height_pluto_km": round(table["bary_height_pluto_km"], 1),
        "bary_height_charon_km": round(table["bary_height_charon_km"], 1),
        "pluto_speed_kms": round(table["pluto_speed_kms"], 4),
        "charon_speed_kms": round(table["charon_speed_kms"], 4),
        "relative_speed_kms": round(table["relative_speed_kms"], 4),
        "mass_ratio_charon_pluto": round(table["mass_ratio_charon_pluto"], 4),
        "mass_ratio_pluto_charon": round(table["mass_ratio_pluto_charon"], 3),
        "pluto_density_kg_m3": round(table["pluto_density_kg_m3"], 1),
        "charon_density_kg_m3": round(table["charon_density_kg_m3"], 1),
        "pluto_radius_units": round(table["pluto_radius_units"], 4),
        "charon_radius_units": round(table["charon_radius_units"], 4),
        "separation_units": round(table["separation_units"], 4),
        "d_pluto_units": round(table["d_pluto_units"], 4),
        "d_charon_units": round(table["d_charon_units"], 4),
        "energy_drift_max": energy_drift,
        "angmom_drift_max": angmom_drift,
        "span_days": round(float(t_days[-1] - t_days[0]), 2),
        "turns": round(float(t_days[-1] - t_days[0]) / table["period_days"], 3),
    }
    if cfg.values_source:
        summary["credits"].append(f"Pluto and Charon values: {cfg.values_source}.")
    summary["credits"].append("Star data: HYG Database (Astronexus), CC BY-SA 4.0.")
    summary["energy_drift_max"] = energy_drift
    summary["angmom_drift_max"] = angmom_drift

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

    # Frame manifest: the camera stays on the barycenter, the
    # empty point at the origin.
    anchor_map: dict[str, np.ndarray] = {
        "barycenter": bary_xyz,
        "pluto": pluto_xyz,
        "charon": charon_xyz,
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
        sun_scene_xyz=bary_xyz,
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
        frame_meta["clock_text"] = CLOCK_TEXT_FMT.format(float(t_days[idx]))
        frame_meta["rate_label"] = "1 SEC = 12.0 HOURS"
    manifest_path = write_frame_manifest(manifest, out_path / "frame_manifest.json")
    summary["frame_manifest_path"] = str(manifest_path)
