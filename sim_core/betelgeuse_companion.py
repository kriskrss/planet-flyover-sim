"""Betelgeuse companion bake: Siwarha on one 2,110 day orbit.

Truth method: Betelgeuse is a red supergiant about 650 light-years
away with a radius of about 700 Suns (NASA; NSF NOIRLab). Its long
secondary period of 2,110 days (5.78 years) is taken from MacLeod
et al. 2025, who fit a century of radial-velocity, magnitude and
astrometric measurements. Goldberg et al. 2024 give 2,170 days and
Dupree et al. round the period to about 2,100 days; the film uses
2,110 days and SCRIPT.md states the spread. The companion Siwarha
is placed on a circular orbit at 2.3 stellar radii from the centre
of Betelgeuse (Dupree et al.; MacLeod et al.), about 4 AU above the
surface, inside the extended atmosphere. Its mass is about 1.5
solar masses in Howell et al. 2025, with a range of 1.4 to 2;
MacLeod et al. suggest 0.6 solar masses. The estimates differ by
model, so the film prints the Howell figure with the word "about"
and SCRIPT.md states both.

The Gemini North detection of 9 December 2024 is probable, not
confirmed (Howell et al. 2025, ApJL, DOI 10.3847/2041-8213/adeaaf).
The film therefore says "probably" and "astronomers think" wherever
it names the companion. The dense gas wake found in nearly eight
years of Hubble and ground-based spectra (Dupree et al., announced
5 January 2026, arXiv 2601.00470) appears just after the companion
crosses in front of Betelgeuse and repeats every 2,110 days. The
wake is supporting evidence. The film draws it as a trailing arc
that starts at the front crossing, halfway through the one orbit.

Propagation: the circular orbit is propagated by solving Kepler's
equation from the published period and the separation that follows
from 2.3 stellar radii at a radius of 700 Suns. The central mass
used for speeds is the mass those two rounded inputs imply through
Kepler's third law, about 12.6 solar masses for the whole system.
That implied figure is recorded in the summary and is not printed
as the mass of Betelgeuse, because the inputs are rounded. The
companion starts behind Betelgeuse, crosses in front at half the
period, and returns to the start point at the loop point, so the
30 second film holds exactly one orbit at 70.33 days per second.

Display mapping: one scene unit is one stellar radius. Betelgeuse
is drawn with radius 1.0 units and the orbit at 2.3 units, so the
disc and the orbit keep their true relative size. The companion
marker is enlarged for visibility and its size is not to scale.
The faint atmosphere band in the orbital plane runs from the
surface to 2.6 stellar radii, past the orbit, to show that the
orbit sits inside the extended atmosphere. Every printed number
is a published value or a value measured from this bake.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import astropy.constants as const
import astropy.units as u
import numpy as np

from sim_core.catalogues import HYGCatalogue
from sim_core.constants import DAYS_PER_JULIAN_YR, G_AU_YR_MSUN
from sim_core.kepler_orbit import propagate_kepler
from sim_core.milkyway import (
    CameraAnchorInterpolator,
    build_frame_manifest,
    load_hyg_slice,
    write_frame_manifest,
)

BG_SPHERE_RADIUS_UNITS = 420.0
CLOCK_TEXT_FMT = "+{:,.0f} DAYS"
R_SUN_AU = float(const.R_sun.to(u.AU).value)
# The wake trails the companion over at most this many degrees of
# its orbit once it has formed after the front crossing.
WAKE_ARC_DEG = 75.0


def rotate_to_behind_start(
    pos_au: np.ndarray, vel_au_yr: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Rotate a Kepler orbit so frame 0 sits behind the star.

    propagate_kepler starts at apocenter on the -x axis. The viewer
    sits on the -y side, so the far side of the orbit is +y. The
    rotation (x, y) -> (y, -x) sends the start point to (0, +a),
    directly behind the star, and the half-period point to (0, -a),
    directly in front of it. Speeds and radii are unchanged.
    """
    pos = np.asarray(pos_au, dtype=np.float64)
    vel = np.asarray(vel_au_yr, dtype=np.float64)
    pos_rot = np.column_stack([pos[:, 1], -pos[:, 0], pos[:, 2]])
    vel_rot = np.column_stack([vel[:, 1], -vel[:, 0], vel[:, 2]])
    return pos_rot, vel_rot


def companion_stats(
    pos_au: np.ndarray,
    vel_au_yr: np.ndarray,
    elapsed_days: np.ndarray,
    *,
    semi_major_au: float,
    period_days: float,
    mu: float,
) -> dict[str, Any]:
    """Measure the crossing, the wake start and conservation.

    The front crossing is the frame where the companion reaches the
    near-side centre line (x = 0 with y < 0), found by interpolation
    on the x coordinate through the second quarter of the orbit.
    The wake starts at that crossing, per Dupree et al.: the dense
    wake appears just after the companion passes in front.
    """
    pos = np.asarray(pos_au, dtype=np.float64)
    vel = np.asarray(vel_au_yr, dtype=np.float64)
    days = np.asarray(elapsed_days, dtype=np.float64)
    r_au = np.linalg.norm(pos, axis=1)

    # x crosses zero twice: behind (y > 0) and in front (y < 0).
    front_day = float("nan")
    for i in range(len(pos) - 1):
        if pos[i, 1] < 0.0 and pos[i, 0] < 0.0 <= pos[i + 1, 0]:
            w = -pos[i, 0] / max(pos[i + 1, 0] - pos[i, 0], 1e-12)
            front_day = float(days[i] + w * (days[i + 1] - days[i]))
            break

    speed2 = np.einsum("ij,ij->i", vel, vel)
    energy = 0.5 * speed2 - mu / r_au
    energy_ref = -mu / (2.0 * float(semi_major_au))
    energy_drift = float(np.max(np.abs(energy - energy_ref)) / abs(energy_ref))
    angmom = pos[:, 0] * vel[:, 1] - pos[:, 1] * vel[:, 0]
    angmom_ref = float(np.sqrt(mu * float(semi_major_au)))
    angmom_drift = float(np.max(np.abs(angmom - angmom_ref)) / abs(angmom_ref))

    return {
        "front_crossing_day": front_day,
        "front_crossing_frac": front_day / float(period_days),
        "radius_min_au": float(np.min(r_au)),
        "radius_max_au": float(np.max(r_au)),
        "start_pos_au": pos[0].tolist(),
        "energy_drift_max": energy_drift,
        "angmom_drift_max": angmom_drift,
    }


def bake_betelgeuse_companion(
    spec: Any,
    out_path: Path,
    resolved_data: Path,
    time_curve: dict[str, Any],
    npz_payload: dict[str, Any],
    summary: dict[str, Any],
) -> None:
    """Fill npz_payload and summary for a betelgeuse_companion film."""
    cfg = spec.subjects.betelgeuse_companion
    if cfg is None:
        raise ValueError("betelgeuse_companion requires subjects.betelgeuse_companion")

    period_days = float(cfg.period_days)
    period_yr = period_days / DAYS_PER_JULIAN_YR
    star_radius_rsun = float(cfg.star_radius_rsun)
    star_radius_au = star_radius_rsun * R_SUN_AU
    orbit_radii = float(cfg.orbit_radii)
    semi_major_au = orbit_radii * star_radius_au
    surface_gap_au = semi_major_au - star_radius_au
    implied_mass_msun = (semi_major_au**3 / period_yr**2) * (
        4.0 * math.pi * math.pi / G_AU_YR_MSUN
    )

    t_yr: np.ndarray = time_curve["t_yr"]
    t_sec: np.ndarray = time_curve["t_sec"]
    rel_yr = t_yr - t_yr[0]
    elapsed_days = rel_yr * DAYS_PER_JULIAN_YR
    span_days = float(elapsed_days[-1]) + float(
        time_curve["rate_yr_per_sec"][-1]
    ) * DAYS_PER_JULIAN_YR / float(spec.fps)
    if abs(span_days - period_days) > 1.0:
        raise ValueError(
            f"betelgeuse_companion clock must span one period "
            f"({period_days:.0f} days), got {span_days:.1f} days"
        )

    frame = propagate_kepler(
        semi_major_au=semi_major_au,
        eccentricity=0.0,
        period_yr=period_yr,
        central_mass_msun=implied_mass_msun,
        t_yr=rel_yr,
    )
    pos_au, vel_au_yr = rotate_to_behind_start(frame["pos_au"], frame["vel_au_yr"])
    mu = float(frame["mu"])
    stats = companion_stats(
        pos_au,
        vel_au_yr,
        elapsed_days,
        semi_major_au=semi_major_au,
        period_days=period_days,
        mu=mu,
    )
    if not (0.49 < stats["front_crossing_frac"] < 0.51):
        raise ValueError(
            f"front crossing at {stats['front_crossing_frac']:.3f} of the "
            f"period, expected one half"
        )
    if abs(stats["radius_min_au"] - semi_major_au) > 1e-9 * semi_major_au:
        raise ValueError("circular orbit radius drifted from the separation")

    # One scene unit is one stellar radius.
    units_per_au = float(spec.scale_map.units_per_phys)
    star_radius_units = star_radius_au * units_per_au
    if abs(star_radius_units - 1.0) > 0.01:
        raise ValueError(
            f"scale map gives Betelgeuse radius {star_radius_units:.3f} units, "
            f"expected 1.0 (one unit per stellar radius)"
        )
    companion_scene = pos_au * units_per_au
    n_frames = len(t_yr)
    star_scene = np.zeros((n_frames, 3), dtype=np.float64)

    # Dense orbit ring for the template, one full turn.
    dense_t = np.linspace(0.0, period_yr, 720, dtype=np.float64)
    dense = propagate_kepler(
        semi_major_au=semi_major_au,
        eccentricity=0.0,
        period_yr=period_yr,
        central_mass_msun=implied_mass_msun,
        t_yr=dense_t,
    )
    dense_pos, _ = rotate_to_behind_start(dense["pos_au"], dense["vel_au_yr"])
    orbit_scene = dense_pos * units_per_au

    front_day = float(stats["front_crossing_day"])
    front_sec = front_day / period_days * float(spec.duration_sec)
    wake_active = elapsed_days + 1e-6 >= front_day
    wake_start_frame = int(np.argmax(wake_active)) if bool(np.any(wake_active)) else -1
    # Orbits completed by the end of each frame interval. The count
    # reaches 1 on the final frame, at the loop point where the one
    # orbit closes. The closing HUD card states the full count.
    frame_end_days = elapsed_days + (period_days / float(n_frames))
    orbits_frame = np.floor(frame_end_days / period_days + 1e-9).astype(np.int64)
    if int(orbits_frame[0]) != 0 or int(orbits_frame[-1]) != 1:
        raise ValueError(
            f"orbits counter endpoints {int(orbits_frame[0])} -> "
            f"{int(orbits_frame[-1])}, expected 0 -> 1"
        )
    wake_arc_frames = int(round(WAKE_ARC_DEG / 360.0 * n_frames))

    npz_payload.update(
        {
            "companion_names": np.asarray([cfg.star_name, cfg.companion_name]),
            "companion_pos_au": pos_au,
            "companion_vel_au_yr": vel_au_yr,
            "companion_scene_xyz": companion_scene,
            "planet_scene_xyz": companion_scene,
            "star_scene_xyz": star_scene,
            "orbit_scene_xyz": orbit_scene,
            "elapsed_days_frame": elapsed_days,
            "orbits_frame": orbits_frame,
            "wake_active_frame": wake_active,
            "wake_start_frame": np.asarray(wake_start_frame, dtype=np.int64),
            "wake_arc_frames": np.asarray(wake_arc_frames, dtype=np.int64),
            "front_crossing_day": np.asarray(front_day, dtype=np.float64),
            "front_crossing_sec": np.asarray(front_sec, dtype=np.float64),
            "period_days": np.asarray(period_days, dtype=np.float64),
            "orbit_radii": np.asarray(orbit_radii, dtype=np.float64),
            "semi_major_au": np.asarray(semi_major_au, dtype=np.float64),
            "surface_gap_au": np.asarray(surface_gap_au, dtype=np.float64),
            "star_radius_au": np.asarray(star_radius_au, dtype=np.float64),
            "star_radius_rsun": np.asarray(star_radius_rsun, dtype=np.float64),
            "companion_mass_msun": np.asarray(
                float(cfg.companion_mass_msun), dtype=np.float64
            ),
            "distance_ly": np.asarray(float(cfg.distance_ly), dtype=np.float64),
            "implied_mass_msun": np.asarray(implied_mass_msun, dtype=np.float64),
            "speed_kms_frame": frame["speed_kms"],
            "units_per_au": np.asarray(units_per_au, dtype=np.float64),
            "star_radius_units": np.asarray(star_radius_units, dtype=np.float64),
            "planet_radius_units": np.asarray(
                float(cfg.companion_radius_units), dtype=np.float64
            ),
            "companion_radius_units": np.asarray(
                float(cfg.companion_radius_units), dtype=np.float64
            ),
            "atmosphere_outer_units": np.asarray(
                float(cfg.atmosphere_outer_radii), dtype=np.float64
            ),
            "span_days": np.asarray(span_days, dtype=np.float64),
            "energy_drift_max": np.asarray(
                stats["energy_drift_max"], dtype=np.float64
            ),
            "angmom_drift_max": np.asarray(
                stats["angmom_drift_max"], dtype=np.float64
            ),
        }
    )
    summary["energy_drift_max"] = float(stats["energy_drift_max"])
    summary["angmom_drift_max"] = float(stats["angmom_drift_max"])
    summary["betelgeuse_companion"] = {
        "star_name": cfg.star_name,
        "companion_name": cfg.companion_name,
        "period_days": period_days,
        "period_yr": round(period_yr, 4),
        "orbit_radii": orbit_radii,
        "star_radius_rsun": star_radius_rsun,
        "star_radius_au": round(star_radius_au, 4),
        "semi_major_au": round(semi_major_au, 4),
        "surface_gap_au": round(surface_gap_au, 4),
        "companion_mass_msun": float(cfg.companion_mass_msun),
        "distance_ly": float(cfg.distance_ly),
        "implied_mass_msun": round(implied_mass_msun, 3),
        "speed_kms": round(float(np.mean(frame["speed_kms"])), 2),
        "front_crossing_day": round(front_day, 2),
        "front_crossing_sec": round(front_sec, 3),
        "wake_start_frame": wake_start_frame,
        "wake_arc_deg": WAKE_ARC_DEG,
        "span_days": round(span_days, 4),
        "clock_days_per_sec": round(period_days / float(spec.duration_sec), 4),
        "orbits_start": int(orbits_frame[0]),
        "orbits_end": int(orbits_frame[-1]),
        "star_radius_units": round(star_radius_units, 5),
        "companion_radius_units": float(cfg.companion_radius_units),
        "atmosphere_outer_radii": float(cfg.atmosphere_outer_radii),
        "energy_drift_max": float(stats["energy_drift_max"]),
        "angmom_drift_max": float(stats["angmom_drift_max"]),
    }
    summary["credits"].append(
        "Companion and period: Howell et al. 2025, ApJL, "
        "DOI 10.3847/2041-8213/adeaaf (Gemini North, 9 December 2024); "
        "MacLeod et al. 2025 (2,110 day long secondary period); "
        "Dupree et al. 2026, arXiv 2601.00470 (Hubble wake); "
        "NSF NOIRLab, 21 July 2025; NASA (650 light-years)."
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

    # Frame manifest: the camera holds Betelgeuse at the origin.
    anchor_map = {"star": star_scene, "planet": companion_scene}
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
        sun_scene_xyz=star_scene,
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
    days_per_sec = period_days / float(spec.duration_sec)
    for idx, frame_meta in enumerate(manifest["frames"]):
        frame_meta["clock_text"] = CLOCK_TEXT_FMT.format(float(elapsed_days[idx]))
        frame_meta["rate_label"] = f"1 SEC = {days_per_sec:.1f} DAYS"
    manifest_path = write_frame_manifest(manifest, out_path / "frame_manifest.json")
    summary["frame_manifest_path"] = str(manifest_path)
