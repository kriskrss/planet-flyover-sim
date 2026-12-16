"""Hypervelocity star bake: one star integrated out of the Galaxy.

Truth method: the star's published present-day observables (Gaia
position and proper motions, survey radial velocity, and the
discovery paper's published heliocentric distance, all declared in
the spec) are converted to a galactocentric state with astropy's
Galactocentric frame at the spec's r0_kpc. That state is integrated
in the repo's three-component Milky Way potential (Hernquist bulge,
Miyamoto-Nagai disk, NFW halo; sim_core.integrators.MilkyWayPotential)
backward past the film's open and forward past its close on a dense
grid. Every number the film states is measured from that grid: the
closest approach to the galactic centre and when it happened, the
speeds then and now, the escape speed at the star's present position
in the same potential, and where the path ends.

The film opens at the kick, so the spec's start_yr sits at the
measured closest approach; the bake integrates a margin beyond both
ends of the film clock and interpolates the dense grid onto the
frames, so frame truth and the reported closest approach come from
the same integration.

Scene frame: galactocentric Cartesian kiloparsecs, mapped to scene
units by the spec's declared linear scale (units_per_phys scene
units per kpc). The Sun is drawn at its present-day galactocentric
position from the same frame conversion; its own motion over the
film's span is not tracked, and SCRIPT.md says so.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from sim_core.catalogues import HYGCatalogue, sun_galactocentric_state
from sim_core.constants import KMS_TO_KPC_PER_MYR
from sim_core.integrators import MilkyWayPotential, integrate_galactic_orbits
from sim_core.milkyway import (
    CameraAnchorInterpolator,
    build_frame_manifest,
    load_hyg_slice,
    write_frame_manifest,
)
from sim_core.precession import closest_approach

BACK_STEP_MYR = 0.001
BACK_MAX_DT_MYR = 0.0005
FWD_STEP_MYR = 0.002
FWD_MAX_DT_MYR = 0.001
MARGIN_MYR = 0.3
BG_SPHERE_RADIUS_UNITS = 600.0
DISC_RADIUS_KPC = 15.0


def hvs_present_state(spec: Any) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Convert the spec's published observables to a galactocentric state.

    Returns (pos_kpc, vel_kms, info) at the present day. The
    conversion is astropy's Galactocentric frame with
    galcen_distance set to the spec's r0_kpc; the frame's other
    parameters (the Sun's height and velocity) are the astropy
    defaults, the same conversion the repo's catalogue loader uses.
    """
    import astropy.units as u
    from astropy.coordinates import Galactocentric, SkyCoord

    star = spec.subjects.hvs_star
    r0_kpc = float(spec.subjects.sun_galactic.r0_kpc)
    coord = SkyCoord(
        ra=float(star.ra_deg) * u.deg,
        dec=float(star.dec_deg) * u.deg,
        distance=float(star.distance_kpc) * u.kpc,
        pm_ra_cosdec=float(star.pm_ra_cosdec_mas_yr) * u.mas / u.yr,
        pm_dec=float(star.pm_dec_mas_yr) * u.mas / u.yr,
        radial_velocity=float(star.radial_velocity_kms) * u.km / u.s,
        frame="icrs",
    )
    gc = coord.transform_to(Galactocentric(galcen_distance=r0_kpc * u.kpc))
    pos_kpc = gc.cartesian.xyz.to(u.kpc).value.astype(np.float64)
    vel_kms = gc.velocity.d_xyz.to(u.km / u.s).value.astype(np.float64)
    info = {
        "r0_kpc": r0_kpc,
        "pos_kpc": [float(v) for v in pos_kpc],
        "vel_kms": [float(v) for v in vel_kms],
        "dist_kpc": float(np.linalg.norm(pos_kpc)),
        "speed_kms": float(np.linalg.norm(vel_kms)),
    }
    return pos_kpc, vel_kms, info


def integrate_hvs_path(
    pos0_kpc: np.ndarray,
    vel0_kms: np.ndarray,
    back_myr: float,
    fwd_myr: float,
    potential: MilkyWayPotential | None = None,
) -> dict[str, Any]:
    """Integrate the star backward and forward from its present state.

    Times are years relative to today (negative is the past). The
    dense grid runs from -back_myr to +fwd_myr with a fine step
    through the backward leg, where the close pass by the centre
    sits, and a coarser step forward. Returns the grid, the states
    on it, and the two legs' conservation drifts.
    """
    pot = potential if potential is not None else MilkyWayPotential()
    vel0 = np.asarray(vel0_kms, dtype=np.float64) * KMS_TO_KPC_PER_MYR
    pos0 = np.asarray(pos0_kpc, dtype=np.float64)

    n_back = int(round(float(back_myr) / BACK_STEP_MYR))
    t_back = -np.arange(n_back + 1, dtype=np.float64) * BACK_STEP_MYR
    back = integrate_galactic_orbits(
        pos0, vel0, t_back, potential=pot, max_dt_myr=BACK_MAX_DT_MYR, method="yoshida4"
    )
    n_fwd = int(round(float(fwd_myr) / FWD_STEP_MYR))
    t_fwd = np.arange(1, n_fwd + 1, dtype=np.float64) * FWD_STEP_MYR
    fwd = integrate_galactic_orbits(
        pos0, vel0, np.concatenate([[0.0], t_fwd]),
        potential=pot, max_dt_myr=FWD_MAX_DT_MYR, method="yoshida4",
    )

    t_myr = np.concatenate([t_back[::-1], t_fwd])
    pos = np.concatenate([back["pos_kpc"][::-1, 0, :], fwd["pos_kpc"][1:, 0, :]])
    vel = np.concatenate([back["vel_kpc_myr"][::-1, 0, :], fwd["vel_kpc_myr"][1:, 0, :]])
    return {
        "t_yr": t_myr * 1e6,
        "pos_kpc": pos,
        "vel_kpc_myr": vel,
        "energy_drift_max": max(
            float(back["max_energy_drift"]), float(fwd["max_energy_drift"])
        ),
        "angmom_drift_max": max(
            float(back["max_lz_drift"]), float(fwd["max_lz_drift"])
        ),
    }


def hvs_measures(
    path: dict[str, Any],
    pos0_kpc: np.ndarray,
    vel0_kms: np.ndarray,
    potential: MilkyWayPotential | None = None,
) -> dict[str, Any]:
    """Measure the film's stated numbers from an integrated path."""
    pot = potential if potential is not None else MilkyWayPotential()
    t_yr = np.asarray(path["t_yr"], dtype=np.float64)
    pos = np.asarray(path["pos_kpc"], dtype=np.float64)
    vel = np.asarray(path["vel_kpc_myr"], dtype=np.float64)
    dist = np.linalg.norm(pos, axis=1)
    speed = np.linalg.norm(vel, axis=1) / KMS_TO_KPC_PER_MYR

    past = t_yr <= 0.0
    kick_t, kick_r = closest_approach(t_yr[past], dist[past])
    kick_idx = int(np.argmin(np.abs(t_yr - kick_t)))
    kick_speed = float(speed[kick_idx])

    phi0 = float(pot.potential(np.asarray(pos0_kpc, dtype=np.float64)))
    escape_now = float(np.sqrt(-2.0 * phi0) / KMS_TO_KPC_PER_MYR)
    speed_now = float(np.linalg.norm(np.asarray(vel0_kms, dtype=np.float64)))
    energy = float(
        pot.specific_energy(
            np.asarray(pos0_kpc, dtype=np.float64)[None, :],
            (np.asarray(vel0_kms, dtype=np.float64) * KMS_TO_KPC_PER_MYR)[None, :],
        )[0]
    )
    return {
        "kick_t_yr": float(kick_t),
        "kick_dist_pc": float(kick_r * 1000.0),
        "kick_speed_kms": kick_speed,
        "speed_now_kms": speed_now,
        "escape_speed_now_kms": escape_now,
        "margin_kms": speed_now - escape_now,
        "specific_energy_kpc2_myr2": energy,
        "asymptotic_speed_kms": float(
            np.sqrt(2.0 * energy) / KMS_TO_KPC_PER_MYR if energy > 0.0 else 0.0
        ),
        "end_dist_kpc": float(dist[-1]),
        "end_speed_kms": float(speed[-1]),
    }


def format_myr_clock(t_yr: float) -> str:
    """State a film-clock year (relative to today) in plain words."""
    t = float(t_yr)
    if abs(t) < 10000.0:
        return "TODAY"
    if t < 0.0:
        return f"{abs(t) / 1e6:.2f} MILLION YEARS AGO"
    return f"{t / 1e6:.2f} MILLION YEARS FROM NOW"


def _rate_label(rate_yr_per_sec: float) -> str:
    """State the live clock rate in plain words from the true rate."""
    rate = float(rate_yr_per_sec)
    if rate <= 0.0:
        return "REAL TIME"
    return f"1 SEC = {rate:,.0f} YEARS"


def bake_hypervelocity(
    spec: Any,
    out_path: Path,
    resolved_data: Path,
    time_curve: dict[str, Any],
    npz_payload: dict[str, Any],
    summary: dict[str, Any],
) -> None:
    """Fill npz_payload and summary for a hypervelocity film."""
    t_yr: np.ndarray = time_curve["t_yr"]
    t_sec: np.ndarray = time_curve["t_sec"]
    n_frames = len(t_yr)
    units_per_kpc = float(getattr(spec.scale_map, "units_per_phys", 2.0))
    star = spec.subjects.hvs_star

    pos0, vel0_kms, state_info = hvs_present_state(spec)
    pot = MilkyWayPotential()
    back_myr = (0.0 - float(t_yr[0])) / 1e6 + MARGIN_MYR
    fwd_myr = float(t_yr[-1]) / 1e6 + MARGIN_MYR
    path = integrate_hvs_path(pos0, vel0_kms, back_myr, fwd_myr, potential=pot)
    measures = hvs_measures(path, pos0, vel0_kms, potential=pot)

    dense_t = path["t_yr"]
    dense_pos = path["pos_kpc"]
    dense_vel = path["vel_kpc_myr"]
    frame_pos = np.stack(
        [np.interp(t_yr, dense_t, dense_pos[:, i]) for i in range(3)], axis=1
    )
    frame_vel = np.stack(
        [np.interp(t_yr, dense_t, dense_vel[:, i]) for i in range(3)], axis=1
    )
    frame_dist = np.linalg.norm(frame_pos, axis=1)
    frame_speed = np.linalg.norm(frame_vel, axis=1) / KMS_TO_KPC_PER_MYR
    frame_scene = frame_pos * units_per_kpc
    dense_scene = dense_pos * units_per_kpc

    sun_gc, _, _ = sun_galactocentric_state(float(spec.subjects.sun_galactic.r0_kpc))
    sun_scene = sun_gc * units_per_kpc
    solar_radius_units = float(np.linalg.norm(sun_gc[:2])) * units_per_kpc

    npz_payload.update(
        {
            "hvs_name": np.asarray(star.name),
            "star_gc_kpc": frame_pos,
            "star_scene_xyz": frame_scene,
            "star_speed_kms": frame_speed,
            "star_dist_kpc": frame_dist,
            "sun_gc_kpc": sun_gc,
            "sun_scene_xyz": np.repeat(sun_scene[None, :], n_frames, axis=0),
            "dense_t_yr": dense_t,
            "dense_star_gc_kpc": dense_pos,
            "dense_star_scene_xyz": dense_scene,
            "kick_t_yr": np.asarray(measures["kick_t_yr"], dtype=np.float64),
            "kick_dist_pc": np.asarray(measures["kick_dist_pc"], dtype=np.float64),
            "kick_speed_kms": np.asarray(measures["kick_speed_kms"], dtype=np.float64),
            "speed_now_kms": np.asarray(measures["speed_now_kms"], dtype=np.float64),
            "escape_speed_now_kms": np.asarray(
                measures["escape_speed_now_kms"], dtype=np.float64
            ),
            "margin_kms": np.asarray(measures["margin_kms"], dtype=np.float64),
            "end_dist_kpc": np.asarray(measures["end_dist_kpc"], dtype=np.float64),
            "end_speed_kms": np.asarray(measures["end_speed_kms"], dtype=np.float64),
            "units_per_kpc": np.asarray(units_per_kpc, dtype=np.float64),
            "disc_radius_units": np.asarray(
                DISC_RADIUS_KPC * units_per_kpc, dtype=np.float64
            ),
            "solar_radius_units": np.asarray(solar_radius_units, dtype=np.float64),
            "energy_drift_max": np.asarray(
                path["energy_drift_max"], dtype=np.float64
            ),
            "angmom_drift_max": np.asarray(
                path["angmom_drift_max"], dtype=np.float64
            ),
        }
    )
    summary["energy_drift_max"] = path["energy_drift_max"]
    summary["angmom_drift_max"] = path["angmom_drift_max"]
    summary["hvs_stats"] = {
        "star": star.name,
        "inputs": {
            "ra_deg": float(star.ra_deg),
            "dec_deg": float(star.dec_deg),
            "pm_ra_cosdec_mas_yr": float(star.pm_ra_cosdec_mas_yr),
            "pm_dec_mas_yr": float(star.pm_dec_mas_yr),
            "radial_velocity_kms": float(star.radial_velocity_kms),
            "distance_kpc": float(star.distance_kpc),
            "distance_note": str(star.distance_note),
        },
        "present_state": state_info,
        "potential": {
            "model": "three-component axisymmetric: Hernquist bulge, Miyamoto-Nagai disk, NFW halo (sim_core.integrators.MilkyWayPotential)",
            "bulge_mass_msun": pot.bulge_mass_msun,
            "bulge_scale_kpc": pot.bulge_scale_kpc,
            "disk_mass_msun": pot.disk_mass_msun,
            "disk_a_kpc": pot.disk_a_kpc,
            "disk_b_kpc": pot.disk_b_kpc,
            "halo_mass_msun": pot.halo_mass_msun,
            "halo_scale_kpc": pot.halo_scale_kpc,
        },
        "measures": {
            k: (round(float(v), 4) if isinstance(v, float) else v)
            for k, v in measures.items()
        },
        "units_per_kpc": units_per_kpc,
        "disc_radius_kpc": DISC_RADIUS_KPC,
        "dense_samples": int(len(dense_t)),
        "dense_span_yr": [round(float(dense_t[0]), 1), round(float(dense_t[-1]), 1)],
    }
    summary["credits"].append("Star data: HYG Database (Astronexus), CC BY-SA 4.0.")

    # Background starfield: HYG slice directions on a far sphere,
    # the precession bake's construction.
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

    # Frame manifest: the camera opens on the galactic centre at
    # the kick and follows the star out, per the spec keyframes.
    anchor_map = {
        "galactic_center": np.zeros((n_frames, 3), dtype=np.float64),
        "sun": np.repeat(sun_scene[None, :], n_frames, axis=0),
        "star": frame_scene,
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
        sun_scene_xyz=np.repeat(sun_scene[None, :], n_frames, axis=0),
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
    # Plain-words clock: years relative to today, and the live
    # rate stated in years per second from the true schedule.
    for idx, frame in enumerate(manifest["frames"]):
        frame["clock_text"] = format_myr_clock(float(t_yr[idx]))
        frame["rate_label"] = _rate_label(float(time_curve["rate_yr_per_sec"][idx]))
    manifest_path = write_frame_manifest(manifest, out_path / "frame_manifest.json")
    summary["frame_manifest_path"] = str(manifest_path)
