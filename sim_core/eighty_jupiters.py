"""Eighty Jupiters bake: one planet and the smallest star.

Truth method: a constants computation from published values, in
the manner of the light-day, size-weight, belt roll-up, Hill
sphere and horizon crossing bakes. The declared table:

- Jupiter: radius 69,911 km, mass 1.8982 x 10^27 kg (NASA
  Planetary Fact Sheet).
- The Sun: mass 1.9885 x 10^30 kg (NASA Sun Fact Sheet), used
  only to state masses and the burning limit in solar units.
- EBLM J0555-57Ab: mass 85.2 Jupiter masses, radius 0.84 Jupiter
  radii (von Boetticher et al. 2017, A&A 604, L6, the discovery
  paper: 85.2 (+4.0, -3.0) Jupiter masses and 0.84 (+0.14, -0.04)
  Jupiter radii, 0.081 Suns and 0.084 solar radii in the paper's
  rounded forms).
- The hydrogen-burning limit: 0.075 solar masses at solar
  metallicity (Chabrier et al. 2023), which the declared Sun and
  Jupiter masses convert to 78.5 Jupiter masses.

From those values the bake computes the star's mass in
kilograms and in Suns, its radius in kilometres, both bodies' 
mean densities, surface gravities and escape speeds, the radius
share (0.84), the size difference in kilometres, the density
contrast (about 144 to 1) and the burning limit in Jupiter
masses. The star holds about 85 Jupiter masses inside a ball
smaller than Jupiter: past Jupiter's mass, added gas squeezes
about as fast as it piles on, so the radius stays near Jupiter's
all the way up to the edge of stardom, and this star, just past
the limit, sits below it.

Display mapping: both bodies are drawn at their true relative
sizes under one shared declared factor (display_units_per_km
from Jupiter's drawn radius), so the drawn radius ratio is the
true 0.84. The star is drawn lit, with an emissive surface and
its own point light: it is a star. That lighting is a drawing
choice; every size and mass figure is the computed truth.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from sim_core.catalogues import HYGCatalogue
from sim_core.eighty_jupiters_math import (
    body_stats,
    burning_limit_mjup,
    mass_in_jupiters,
    mass_in_suns,
    star_mass_kg,
    star_radius_km,
)
from sim_core.milkyway import (
    CameraAnchorInterpolator,
    build_frame_manifest,
    load_hyg_slice,
    write_frame_manifest,
)

BG_SPHERE_RADIUS_UNITS = 420.0
CLOCK_TEXT = "ONE FIXED COMPARISON"
RATE_TEXT = "NO TIME PASSES"


def eighty_jupiters_table(spec: Any) -> dict[str, Any]:
    """The full computed table for the spec's declared values."""
    cfg = spec.subjects.eighty_jupiters
    if cfg is None:
        raise ValueError("eighty_jupiters template requires subjects.eighty_jupiters")
    jup_radius_km = float(cfg.jupiter_radius_km)
    jup_mass_kg = float(cfg.jupiter_mass_kg)
    sun_mass_kg = float(cfg.sun_mass_kg)

    s_mass_kg = star_mass_kg(float(cfg.star_mass_mjup), jup_mass_kg)
    s_radius_km = star_radius_km(float(cfg.star_radius_rjup), jup_radius_km)
    jup_stats = body_stats(jup_radius_km, jup_mass_kg)
    star_stats = body_stats(s_radius_km, s_mass_kg)
    limit_mjup = burning_limit_mjup(
        float(cfg.burning_limit_msun), sun_mass_kg, jup_mass_kg
    )
    units_per_km = float(cfg.jupiter_display_radius_units) / jup_radius_km

    jupiter = {
        "name": "Jupiter",
        "x_units": float(cfg.jupiter_x_units),
        "radius_km": jup_radius_km,
        "mass_kg": jup_mass_kg,
        "mass_mjup": 1.0,
        "mass_msun": mass_in_suns(jup_mass_kg, sun_mass_kg),
        "density_kg_m3": jup_stats["density_kg_m3"],
        "g_ms2": jup_stats["g_ms2"],
        "v_esc_kms": jup_stats["v_esc_kms"],
        "radius_units": jup_radius_km * units_per_km,
    }
    star = {
        "name": str(cfg.star_name),
        "x_units": float(cfg.star_x_units),
        "radius_km": s_radius_km,
        "mass_kg": s_mass_kg,
        "mass_mjup": mass_in_jupiters(s_mass_kg, jup_mass_kg),
        "mass_msun": mass_in_suns(s_mass_kg, sun_mass_kg),
        "density_kg_m3": star_stats["density_kg_m3"],
        "g_ms2": star_stats["g_ms2"],
        "v_esc_kms": star_stats["v_esc_kms"],
        "radius_units": s_radius_km * units_per_km,
    }
    return {
        "jupiter": jupiter,
        "star": star,
        "bodies": [jupiter, star],
        "display_units_per_km": units_per_km,
        "radius_share": s_radius_km / jup_radius_km,
        "radius_diff_km": jup_radius_km - s_radius_km,
        "diameter_diff_km": 2.0 * (jup_radius_km - s_radius_km),
        "density_ratio": star_stats["density_kg_m3"] / jup_stats["density_kg_m3"],
        "burning_limit_msun": float(cfg.burning_limit_msun),
        "burning_limit_mjup": limit_mjup,
        "star_above_limit_mjup": float(cfg.star_mass_mjup) - limit_mjup,
    }


def bake_eighty_jupiters(
    spec: Any,
    out_path: Path,
    resolved_data: Path,
    time_curve: dict[str, Any],
    npz_payload: dict[str, Any],
    summary: dict[str, Any],
) -> None:
    """Fill npz_payload and summary for an eighty_jupiters film."""
    cfg = spec.subjects.eighty_jupiters
    if cfg is None:
        raise ValueError("eighty_jupiters template requires subjects.eighty_jupiters")
    table = eighty_jupiters_table(spec)
    bodies = table["bodies"]
    names = [b["name"] for b in bodies]

    t_sec: np.ndarray = time_curve["t_sec"]
    t_yr: np.ndarray = time_curve["t_yr"]
    n_frames = len(t_sec)

    # One fixed comparison: both bodies hold their places for the
    # whole film while the camera moves.
    centre_xyz = np.zeros((len(bodies), n_frames, 3), dtype=np.float64)
    for i, body in enumerate(bodies):
        centre_xyz[i, :, 0] = body["x_units"]

    npz_payload.update(
        {
            "body_names": np.asarray(names),
            "body_texture": np.asarray(
                [str(cfg.jupiter_texture or ""), ""]
            ),
            "body_hex": np.asarray(["", str(cfg.star_hex or "")]),
            "body_x_units": np.asarray([b["x_units"] for b in bodies]),
            "body_radius_km": np.asarray([b["radius_km"] for b in bodies]),
            "body_mass_kg": np.asarray([b["mass_kg"] for b in bodies]),
            "body_mass_mjup": np.asarray([b["mass_mjup"] for b in bodies]),
            "body_mass_msun": np.asarray([b["mass_msun"] for b in bodies]),
            "body_density_kg_m3": np.asarray(
                [b["density_kg_m3"] for b in bodies]
            ),
            "body_g_ms2": np.asarray([b["g_ms2"] for b in bodies]),
            "body_v_esc_kms": np.asarray([b["v_esc_kms"] for b in bodies]),
            "body_radius_units": np.asarray(
                [b["radius_units"] for b in bodies]
            ),
            "body_centre_xyz": centre_xyz,
            "display_units_per_km": np.asarray(
                table["display_units_per_km"], dtype=np.float64
            ),
            "radius_share": np.asarray(table["radius_share"], dtype=np.float64),
            "radius_diff_km": np.asarray(table["radius_diff_km"], dtype=np.float64),
            "diameter_diff_km": np.asarray(
                table["diameter_diff_km"], dtype=np.float64
            ),
            "density_ratio": np.asarray(table["density_ratio"], dtype=np.float64),
            "burning_limit_msun": np.asarray(
                table["burning_limit_msun"], dtype=np.float64
            ),
            "burning_limit_mjup": np.asarray(
                table["burning_limit_mjup"], dtype=np.float64
            ),
            "star_above_limit_mjup": np.asarray(
                table["star_above_limit_mjup"], dtype=np.float64
            ),
            "star_name": np.asarray(str(cfg.star_name)),
        }
    )
    summary["eighty_jupiters"] = {
        "display_units_per_km": table["display_units_per_km"],
        "radius_share": round(table["radius_share"], 4),
        "radius_diff_km": round(table["radius_diff_km"], 1),
        "diameter_diff_km": round(table["diameter_diff_km"], 1),
        "density_ratio": round(table["density_ratio"], 2),
        "burning_limit_msun": table["burning_limit_msun"],
        "burning_limit_mjup": round(table["burning_limit_mjup"], 2),
        "star_above_limit_mjup": round(table["star_above_limit_mjup"], 2),
        "bodies": [
            {
                "name": b["name"],
                "radius_km": b["radius_km"],
                "mass_kg": b["mass_kg"],
                "mass_mjup": round(b["mass_mjup"], 3),
                "mass_msun": round(b["mass_msun"], 5),
                "density_kg_m3": round(b["density_kg_m3"], 1),
                "density_g_cm3": round(b["density_kg_m3"] / 1000.0, 3),
                "g_ms2": round(b["g_ms2"], 3),
                "v_esc_kms": round(b["v_esc_kms"], 2),
                "radius_units": round(b["radius_units"], 4),
                "x_units": b["x_units"],
            }
            for b in bodies
        ],
    }
    if cfg.values_source:
        summary["credits"].append(f"Body values: {cfg.values_source}.")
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

    # Frame manifest: camera targets are the two body centres and
    # the pair anchors. The clock states plainly that no time
    # passes: the film is one fixed comparison with a moving
    # camera.
    anchor_map: dict[str, np.ndarray] = {
        bodies[i]["name"]: centre_xyz[i] for i in range(len(bodies))
    }
    anchor_map["pair"] = np.zeros((n_frames, 3), dtype=np.float64)
    anchor_map["pair_low"] = np.tile(
        np.array([0.0, 0.0, -1.2], dtype=np.float64), (n_frames, 1)
    )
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
    for frame_meta in manifest["frames"]:
        frame_meta["clock_text"] = CLOCK_TEXT
        frame_meta["rate_label"] = RATE_TEXT
    manifest_path = write_frame_manifest(manifest, out_path / "frame_manifest.json")
    summary["frame_manifest_path"] = str(manifest_path)
