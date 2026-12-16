"""One Light-Day Away bake: Voyager 1 measured against one light-day.

Truth method: this film's truth is a small table of defined constants
and cited epoch values, not an ephemeris run. The table is:

- The speed of light, 299,792.458 km/s (exact, SI definition), and
  the astronomical unit, 149,597,870.7 km (exact, IAU 2012
  definition). One light-day is therefore 25,902,068,371.2 km, which
  is 173.1446 AU.
- Voyager 1's distance from the Sun at the epoch, 1 January 2026:
  about 166 AU (NASA JPL Voyager mission status figure for the
  epoch), which is 0.96 light-days. The spacecraft launched in 1977
  and travels at about 17.0 km/s, which is 3.5861 AU per year.
- Proxima Centauri: 4.2465 light-years (Gaia-era parallax distance),
  which is 1,551.03 light-days, or 268,553 AU.

Everything on screen is computed from that table in this module:

- Voyager's distance at each frame, running the epoch value backward
  and forward at the constant cited speed along the film's clock.
  The film ends at the epoch, so the settled readout is the epoch
  state itself.
- The light pulse: emitted from the Sun at the film's first frame
  and expanding at the speed of light under the same clock, so it
  reaches the one-light-day ring exactly one simulated day in.
- The derived contrasts: Proxima's distance divided by Voyager's
  epoch distance (about 1,618), and the years Voyager would need at
  17.0 km/s to cover Proxima's distance (about 74,900).

The planets in the scene are true DE421 positions from the bake's
shared planets branch, drawn under the same declared log scale map.
They carry no readouts; they set the scene the numbers describe.

Display mapping: heliocentric AU positions are compressed with the
declared solar_system_log_v1 map (inner_scale scene units times
log1p of the AU distance). Under the film's parameters the
one-light-day ring sits at 15.48 scene units and Proxima at 37.50.
Voyager's and Proxima's azimuths in the plane are display choices;
every printed distance is the true value from the table. SCRIPT.md
discloses the compression plainly.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import astropy.constants as const
import astropy.units as u
import numpy as np
from astropy.time import Time

from sim_core.catalogues import HYGCatalogue
from sim_core.constants import AU_TO_KM, DAYS_PER_JULIAN_YR
from sim_core.milkyway import (
    CameraAnchorInterpolator,
    build_frame_manifest,
    load_hyg_slice,
    write_frame_manifest,
)
from sim_core.scale_maps import apply_scale_map

# --- The truth table -------------------------------------------------
C_KM_S = float(const.c.to(u.km / u.s).value)  # 299792.458, exact (SI)
AU_PER_LY = float((1.0 * u.lyr).to(u.AU).value)
VOYAGER_EPOCH_AU = 166.0  # NASA JPL Voyager mission status, 2026-01-01
VOYAGER_SPEED_KMS = 17.0
VOYAGER_LAUNCH_YEAR = 1977
PROXIMA_LY = 4.2465
EPOCH_JD = 2461041.5  # 1 January 2026, 00:00 UTC

# Display choices: azimuths of the two rays in the scene plane.
VOYAGER_AZIMUTH_DEG = 100.0
PROXIMA_AZIMUTH_DEG = 205.0
BG_SPHERE_RADIUS_UNITS = 420.0
PHASE2_T_SEC = 17.0

_MONTHS = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN",
           "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]


def light_day_stats() -> dict[str, float]:
    """Compute every derived number in the film from the truth table."""
    light_day_km = C_KM_S * 86400.0
    light_day_au = light_day_km / AU_TO_KM
    voyager_fraction = VOYAGER_EPOCH_AU / light_day_au
    proxima_au = PROXIMA_LY * AU_PER_LY
    proxima_light_days = proxima_au / light_day_au
    distance_ratio = proxima_au / VOYAGER_EPOCH_AU
    speed_au_yr = VOYAGER_SPEED_KMS * DAYS_PER_JULIAN_YR * 86400.0 / AU_TO_KM
    years_to_proxima = (proxima_au * AU_TO_KM) / VOYAGER_SPEED_KMS / (
        DAYS_PER_JULIAN_YR * 86400.0
    )
    return {
        "c_km_s": C_KM_S,
        "light_day_km": light_day_km,
        "light_day_au": light_day_au,
        "voyager_epoch_au": VOYAGER_EPOCH_AU,
        "voyager_fraction": voyager_fraction,
        "voyager_light_hours_epoch": voyager_fraction * 24.0,
        "voyager_speed_kms": VOYAGER_SPEED_KMS,
        "voyager_speed_au_yr": speed_au_yr,
        "proxima_ly": PROXIMA_LY,
        "proxima_au": proxima_au,
        "proxima_light_days": proxima_light_days,
        "distance_ratio": distance_ratio,
        "years_to_proxima": years_to_proxima,
    }


def voyager_distance_au(tau_yr: np.ndarray) -> np.ndarray:
    """Voyager's distance from the Sun at tau years from the epoch."""
    stats = light_day_stats()
    return VOYAGER_EPOCH_AU + stats["voyager_speed_au_yr"] * np.asarray(
        tau_yr, dtype=np.float64
    )


def _rate_label(rate_yr_per_sec: float) -> str:
    """State the live clock rate in plain words from the true rate."""
    rate = float(rate_yr_per_sec)
    if rate <= 0.0:
        return "REAL TIME"
    days = rate * DAYS_PER_JULIAN_YR
    if days >= 2.0:
        return f"1 SEC = {days:.1f} DAYS"
    return f"1 SEC = {days * 24.0:.1f} HOURS"


def _date_text(jd: float) -> str:
    dt = Time(float(jd), format="jd").to_datetime()
    return f"{dt.day} {_MONTHS[dt.month - 1]} {dt.year}"


def _azimuth_unit(deg: float) -> np.ndarray:
    rad = np.deg2rad(float(deg))
    return np.array([np.cos(rad), np.sin(rad), 0.0], dtype=np.float64)


def bake_light_day(
    spec: Any,
    out_path: Path,
    resolved_data: Path,
    time_curve: dict[str, Any],
    npz_payload: dict[str, Any],
    summary: dict[str, Any],
) -> None:
    """Fill npz_payload and summary for a light_day film."""
    stats = light_day_stats()
    light_day_au = stats["light_day_au"]

    t_yr: np.ndarray = time_curve["t_yr"]
    t_sec: np.ndarray = time_curve["t_sec"]
    n_frames = len(t_yr)
    s_yr = t_yr - t_yr[0]
    # The schedule span includes the final frame step, so the film's
    # last instant is the epoch itself (tau = 0).
    span_yr = float(s_yr[-1]) + float(time_curve["rate_yr_per_sec"][-1]) / float(
        spec.fps
    )
    tau_yr = s_yr - span_yr  # years from the epoch; <= 0, ends at ~0
    elapsed_days = s_yr * DAYS_PER_JULIAN_YR

    # Voyager: constant cited speed along its ray, ending at the epoch
    # distance of 166 AU on the final frame.
    voy_au = voyager_distance_au(tau_yr)
    voy_dir = _azimuth_unit(VOYAGER_AZIMUTH_DEG)
    voy_pos_au = voy_au[:, None] * voy_dir[None, :]
    light_hours = voy_au / light_day_au * 24.0
    light_days_frac = voy_au / light_day_au

    # The light pulse: out at c under the same clock, capped at the ring.
    pulse_au = np.minimum(elapsed_days, 1.0) * light_day_au

    # Proxima: a fixed point at its true distance along its own ray.
    prox_dir = _azimuth_unit(PROXIMA_AZIMUTH_DEG)
    proxima_pos_au = stats["proxima_au"] * prox_dir

    scale_params = spec.scale_map.model_dump()
    scheme = scale_params.pop("scheme")

    def to_scene(pos_au: np.ndarray) -> np.ndarray:
        return apply_scale_map(scheme, pos_au=pos_au, **scale_params)["scene_xyz"]

    voy_scene = to_scene(voy_pos_au)
    pulse_scene_r = to_scene(
        np.stack([pulse_au, np.zeros_like(pulse_au), np.zeros_like(pulse_au)], axis=1)
    )[:, 0]
    proxima_scene = to_scene(proxima_pos_au[None, :])[0]
    ring_units = float(to_scene(np.array([[light_day_au, 0.0, 0.0]]))[0, 0])

    # Planet orbit radii in scene units, measured from the shared
    # DE421 planets branch (planet_scene_xyz includes the Sun at 0).
    planet_scene = npz_payload.get("planet_scene_xyz")
    if planet_scene is not None and planet_scene.shape[1] >= 9:
        orbit_radii = np.linalg.norm(planet_scene[:, 1:, :], axis=-1).mean(axis=0)
    else:
        orbit_radii = np.zeros(8, dtype=np.float64)

    npz_payload.update(
        {
            "voyager_dist_au_frame": voy_au,
            "voyager_light_hours_frame": light_hours,
            "voyager_light_days_frame": light_days_frac,
            "voyager_scene_xyz": voy_scene,
            "pulse_radius_au_frame": pulse_au,
            "pulse_radius_units_frame": pulse_scene_r,
            "elapsed_days_frame": elapsed_days,
            "proxima_scene_xyz": np.tile(proxima_scene, (n_frames, 1)),
            "proxima_pos_scene": proxima_scene,
            "midpoint_scene_xyz": np.tile(proxima_scene * 0.5, (n_frames, 1)),
            "ring_radius_au": np.asarray(light_day_au, dtype=np.float64),
            "ring_radius_units": np.asarray(ring_units, dtype=np.float64),
            "planet_orbit_radii_units": orbit_radii,
            "light_day_km": np.asarray(stats["light_day_km"], dtype=np.float64),
            "light_day_au": np.asarray(light_day_au, dtype=np.float64),
            "voyager_epoch_au": np.asarray(VOYAGER_EPOCH_AU, dtype=np.float64),
            "voyager_fraction": np.asarray(stats["voyager_fraction"], dtype=np.float64),
            "voyager_speed_kms": np.asarray(VOYAGER_SPEED_KMS, dtype=np.float64),
            "proxima_au": np.asarray(stats["proxima_au"], dtype=np.float64),
            "proxima_light_days": np.asarray(
                stats["proxima_light_days"], dtype=np.float64
            ),
            "distance_ratio": np.asarray(stats["distance_ratio"], dtype=np.float64),
            "years_to_proxima": np.asarray(
                stats["years_to_proxima"], dtype=np.float64
            ),
            "phase2_t_sec": np.asarray(PHASE2_T_SEC, dtype=np.float64),
        }
    )
    summary["light_day"] = {
        "light_day_km": round(stats["light_day_km"], 1),
        "light_day_au": round(light_day_au, 4),
        "voyager_epoch_au": VOYAGER_EPOCH_AU,
        "voyager_fraction": round(stats["voyager_fraction"], 4),
        "voyager_light_hours_epoch": round(stats["voyager_light_hours_epoch"], 3),
        "voyager_speed_kms": VOYAGER_SPEED_KMS,
        "voyager_speed_au_yr": round(stats["voyager_speed_au_yr"], 4),
        "proxima_ly": PROXIMA_LY,
        "proxima_au": round(stats["proxima_au"], 1),
        "proxima_light_days": round(stats["proxima_light_days"], 2),
        "distance_ratio": round(stats["distance_ratio"], 1),
        "years_to_proxima": round(stats["years_to_proxima"], 0),
        "span_years": round(span_yr, 5),
        "voyager_start_au": round(float(voy_au[0]), 3),
        "ring_radius_units": round(ring_units, 3),
        "proxima_radius_units": round(float(np.linalg.norm(proxima_scene)), 3),
    }
    summary["credits"].append(
        "Voyager 1 distance and speed: NASA JPL Voyager mission status (epoch 2026)."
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

    # Frame manifest: the camera holds on the Sun through phase one
    # and pulls back to the Sun-Proxima midpoint through phase two.
    anchor_map = {
        "sun": np.zeros((n_frames, 3), dtype=np.float64),
        "voyager": voy_scene,
        "proxima": np.tile(proxima_scene, (n_frames, 1)),
        "midpoint": np.tile(proxima_scene * 0.5, (n_frames, 1)),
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
    # The bottom clock states the calendar date plainly: the film
    # opens 315 days before the epoch and ends on 1 January 2026.
    for idx, frame_meta in enumerate(manifest["frames"]):
        jd = EPOCH_JD + float(tau_yr[idx]) * DAYS_PER_JULIAN_YR
        frame_meta["clock_text"] = _date_text(jd)
        frame_meta["rate_label"] = _rate_label(float(time_curve["rate_yr_per_sec"][idx]))
    manifest_path = write_frame_manifest(manifest, out_path / "frame_manifest.json")
    summary["frame_manifest_path"] = str(manifest_path)
