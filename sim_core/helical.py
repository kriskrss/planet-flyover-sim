"""Helical system bake: the Sun's display path with the planets winding around it.

Physics truth comes from JPL DE421 states integrated with the repo N-body
integrator. Display mapping is declared, not hidden: planet orbit radii are
log-compressed, the Sun's galactic travel is stretched so the helices can be
seen, and the whole system is rotated about the galactic pole for the camera.
Tilts stay true: planet directions are rotated from ICRS into the galactic
frame with the astropy rotation, so the ecliptic keeps its real 60 degree
tilt to the galactic plane.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import astropy.units as u
import numpy as np
from astropy.coordinates import Galactocentric, SkyCoord

from sim_core.catalogues import HYGCatalogue, JPLEphemeris, sun_galactocentric_state
from sim_core.constants import PLANET_MASSES_MSUN, default_data_dir
from sim_core.integrators import integrate_nbody_at_times
from sim_core.milkyway import (
    CameraAnchorInterpolator,
    LocalGalacticFrame,
    build_frame_manifest,
    load_hyg_slice,
    write_frame_manifest,
)
from sim_core.scale_maps import apply_scale_map

# Display constants for the helical scene (scene units, not physical units).
PATH_RADIUS_UNITS = 200.0
PATH_UNITS_PER_YEAR = 46.0 / 400.0
PATH_Z_AMP_UNITS = 1.8
PATH_Z_WAVELENGTH_UNITS = 230.0
HISTORY_YEARS = 90.0
TRAIL_STEP_DAYS = 5.0
INNER_SCALE = 2.9
LOG_BASE = 1.0
DISPLAY_ROTATION_DEG = -30.0

PLANET_ORDER = [
    "Mercury",
    "Venus",
    "Earth",
    "Mars",
    "Jupiter",
    "Saturn",
    "Uranus",
    "Neptune",
]


def sun_path_scene(t_yr: np.ndarray) -> np.ndarray:
    """Return the Sun's display path in scene units for times in years."""
    t = np.asarray(t_yr, dtype=np.float64)
    s = PATH_UNITS_PER_YEAR * t
    theta = s / PATH_RADIUS_UNITS
    x = PATH_RADIUS_UNITS * (np.cos(theta) - 1.0)
    y = PATH_RADIUS_UNITS * np.sin(theta)
    z = PATH_Z_AMP_UNITS * np.sin(2.0 * math.pi * s / PATH_Z_WAVELENGTH_UNITS)
    return np.column_stack([x, y, z])


def icrs_to_galactic_matrix() -> np.ndarray:
    """Return the 3x3 rotation taking ICRS cartesian vectors into galactic ones."""
    basis = np.eye(3, dtype=np.float64)
    sc = SkyCoord(
        x=basis[0] * u.dimensionless_unscaled,
        y=basis[1] * u.dimensionless_unscaled,
        z=basis[2] * u.dimensionless_unscaled,
        representation_type="cartesian",
        frame="icrs",
    )
    gal = sc.transform_to("galactic").cartesian.xyz.value
    # gal has shape (3, N): columns are the images of the basis vectors.
    rot = np.asarray(gal, dtype=np.float64)
    ang = math.radians(DISPLAY_ROTATION_DEG)
    rz = np.array(
        [
            [math.cos(ang), -math.sin(ang), 0.0],
            [math.sin(ang), math.cos(ang), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return rz @ rot


def scale_helio_offsets(
    helio_au: np.ndarray,
    rot: np.ndarray,
    inner_scale: float = INNER_SCALE,
    log_base: float = LOG_BASE,
) -> np.ndarray:
    """Rotate heliocentric AU vectors into the galactic frame and log-compress radii."""
    pos = np.asarray(helio_au, dtype=np.float64)
    r = np.linalg.norm(pos, axis=-1, keepdims=True)
    safe_r = np.where(r > 0.0, r, 1.0)
    unit = np.where(r > 0.0, pos / safe_r, 0.0)
    unit_gal = unit @ rot.T
    r_scene = float(inner_scale) * np.log1p(r / float(log_base))
    return unit_gal * r_scene


def bake_helical(
    spec: Any,
    out_path: Path,
    resolved_data: Path,
    time_curve: dict[str, Any],
    npz_payload: dict[str, Any],
    summary: dict[str, Any],
) -> None:
    """Fill npz_payload and summary for a helical_system film and write side files."""
    t_yr: np.ndarray = time_curve["t_yr"]
    n_frames = len(t_yr)
    planets = [p for p in PLANET_ORDER if p in spec.subjects.planets]
    if len(planets) != len(spec.subjects.planets):
        raise ValueError("helical_system supports the eight planets only")

    step_yr = TRAIL_STEP_DAYS / 365.25
    dense_t = np.arange(-HISTORY_YEARS, float(t_yr[-1]) + 0.5 * step_yr, step_yr)
    all_t = np.unique(np.concatenate([dense_t, t_yr]))
    frame_idx = np.searchsorted(all_t, t_yr)
    dense_idx = np.searchsorted(all_t, dense_t)

    jd_start = float(spec.subjects.epoch_jd) + float(all_t[0]) * 365.25
    jpl = JPLEphemeris(resolved_data / "de421.bsp")
    try:
        body_names = ["Sun"] + planets
        pos0_list, vel0_list, masses = [], [], []
        for body in body_names:
            p_au, v_au_yr = jpl.state_ssb(body, jd=jd_start)
            pos0_list.append(p_au)
            vel0_list.append(v_au_yr)
            canonical = next(k for k in PLANET_MASSES_MSUN if k.lower() == body.lower())
            masses.append(PLANET_MASSES_MSUN[canonical])
    finally:
        jpl.close()

    sim = integrate_nbody_at_times(
        np.stack(pos0_list),
        np.stack(vel0_list),
        np.asarray(masses, dtype=np.float64),
        all_t - all_t[0],
        max_dt_yr=1.0 / 365.25,
        method="yoshida4",
    )
    pos_au = sim["pos"]
    helio_all = pos_au - pos_au[:, 0:1, :]

    rot = icrs_to_galactic_matrix()
    world_all = sun_path_scene(all_t)[:, None, :] + scale_helio_offsets(helio_all[:, 1:, :], rot)

    helio_frames = helio_all[frame_idx][:, 1:, :]
    npz_payload.update(
        {
            "planet_names": np.asarray(planets),
            "planet_helio_au": helio_frames,
            "planet_dist_au": np.linalg.norm(helio_frames, axis=-1),
            "planet_world_scene_xyz": world_all[frame_idx],
            "sun_scene_xyz": sun_path_scene(t_yr),
            "sun_past_scene_xyz": sun_path_scene(dense_t[dense_t < 0.0]),
            "planet_trail_t_yr": dense_t,
            "planet_trail_world_scene_xyz": world_all[dense_idx],
            "energy_drift_max": np.asarray(sim["max_energy_drift"], dtype=np.float64),
            "angmom_drift_max": np.asarray(sim["max_angmom_drift"], dtype=np.float64),
        }
    )
    summary["energy_drift_max"] = float(sim["max_energy_drift"])
    summary["angmom_drift_max"] = float(sim["max_angmom_drift"])
    summary["planets"] = body_names
    summary["credits"].append("Ephemerides: NASA JPL.")
    summary["credits"].append("Star data: HYG Database (Astronexus), CC BY-SA 4.0.")

    # Background starfield: HYG slice in galactic scene units, Sun start at origin.
    r0_kpc = spec.subjects.sun_galactic.r0_kpc
    sun_p0, _sun_v0, _ = sun_galactocentric_state(r0_kpc=r0_kpc)
    hyg = HYGCatalogue(resolved_data / "hyg_v44.csv.gz")
    tracked_ids = np.asarray([], dtype=np.int64)
    hyg_slice = load_hyg_slice(hyg, max_dist_ly=2000.0, max_absmag=1.5, max_stars=900)
    keep_bg = ~np.isin(hyg_slice["hyg_id"], tracked_ids)
    bg_pos_pc = hyg_slice["pos_pc"][keep_bg]
    scale_params = spec.scale_map.model_dump()
    scheme = scale_params.pop("scheme")
    if len(bg_pos_pc) > 0:
        bg_icrs = SkyCoord(
            x=bg_pos_pc[:, 0] * u.pc,
            y=bg_pos_pc[:, 1] * u.pc,
            z=bg_pos_pc[:, 2] * u.pc,
            representation_type="cartesian",
            frame="icrs",
        )
        bg_gc_kpc = (
            bg_icrs.transform_to(Galactocentric(galcen_distance=r0_kpc * u.kpc))
            .cartesian.xyz.to(u.kpc)
            .value.T.astype(np.float64)
        )
        mapped_bg = apply_scale_map(
            scheme,
            sun_gc_kpc=sun_p0[None, :],
            bodies_gc_kpc=bg_gc_kpc[None, :, :],
            **scale_params,
        )
        bg_scene_xyz = mapped_bg["bodies_scene_xyz"][0] - mapped_bg["sun_scene_xyz"][0]
    else:
        bg_scene_xyz = np.zeros((0, 3), dtype=np.float64)
    np.savez_compressed(
        out_path / "bg_stars_hyg.npz",
        hyg_id=hyg_slice["hyg_id"][keep_bg],
        scene_xyz=bg_scene_xyz.astype(np.float32),
        dist_ly=hyg_slice["dist_ly"][keep_bg].astype(np.float32),
        mag=hyg_slice["mag"][keep_bg].astype(np.float32),
        absmag=hyg_slice["absmag"][keep_bg].astype(np.float32),
        ci=hyg_slice["ci"][keep_bg].astype(np.float32),
    )
    summary["bg_stars_count"] = int(len(bg_scene_xyz))

    # Frame manifest with the camera anchored on the Sun's path.
    anchor_map = {
        "sun": npz_payload["sun_scene_xyz"],
        "galactic_center": np.zeros_like(npz_payload["sun_scene_xyz"]),
    }
    cam_interp = CameraAnchorInterpolator(spec.camera.keyframes)
    camera_poses = cam_interp.evaluate_sequence(time_curve["t_sec"], anchor_map)
    local_frame = LocalGalacticFrame(
        r0_pc=r0_kpc * 1000.0,
        v_circ_kms=spec.subjects.sun_galactic.v_circ_kms,
        z_amp_pc=spec.subjects.sun_galactic.z_amp_pc,
        z_period_myr=spec.subjects.sun_galactic.z_period_myr,
    )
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
        t_sec=time_curve["t_sec"],
        t_yr=t_yr,
        rate_yr_per_sec=time_curve["rate_yr_per_sec"],
        schedule_labels=time_curve["clock_labels"],
        sun_scene_xyz=npz_payload["sun_scene_xyz"],
        camera_poses=camera_poses,
        galaxy_rotation_sign=1.0,
        omega_gal_rad_per_myr=local_frame.angular_rate_rad_per_myr(),
    )
    manifest_path = write_frame_manifest(manifest, out_path / "frame_manifest.json")
    summary["frame_manifest_path"] = str(manifest_path)
    _ = n_frames
