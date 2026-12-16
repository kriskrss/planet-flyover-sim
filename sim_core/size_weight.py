"""Bigger Than a Planet bake: size, mass and gravity wells.

Truth method: a constants computation from published values, in the
manner of the light-day bake. The table is the published radii and
masses of Mercury, Ganymede and Titan, declared in the film spec
from the NASA planetary fact sheet (Mercury) and the NASA/JPL
satellite fact sheets (Ganymede and Titan):

- Mercury: radius 2,439.7 km, mass 3.301 x 10^23 kg.
- Ganymede: radius 2,634.1 km, mass 1.4819 x 10^23 kg.
- Titan: radius 2,574.7 km, mass 1.3452 x 10^23 kg.

Everything on screen is computed from that table in this module,
with the SI gravitational constant: each body's mean density,
surface gravity and escape speed, its width and mass ratios
against Mercury, and the depth of its gravity well.

Well depth follows surface gravity under one stated mapping: one
scene unit of depth for each 1 m/s^2 of surface gravity. Mercury's
surface gravity is 3.70 m/s^2, so its well is drawn 3.70 units
deep; Ganymede (1.43 m/s^2) and Titan (1.35 m/s^2) get wells of
1.43 and 1.35 units. The wider moons sit in wells less than half
as deep as the smaller planet's. That contrast is the film.

Display mapping: every body's drawn radius is its true radius
times one shared declared factor (display_units_per_km), so the
three bodies keep their true relative sizes: Ganymede drawn 1.080
times Mercury's radius, Titan 1.055 times. Each well is a funnel
of Plummer profile, z = -depth x eps / sqrt(r^2 + eps^2), with eps
set to 1.5 times the body's drawn radius, tapered to the flat
sheet at the rim. The body rests with its lower pole at the
funnel's lowest point, so the funnel curves under the body and
ends at it. The wells grow from flat over the film's declared
ramp while the bodies settle into them; the per-frame ramp,
depths and body centre heights all come from this bake.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from sim_core.catalogues import HYGCatalogue
from sim_core.size_weight_math import body_stats, funnel_z, well_ramp
from sim_core.milkyway import (
    CameraAnchorInterpolator,
    build_frame_manifest,
    load_hyg_slice,
    write_frame_manifest,
)

BG_SPHERE_RADIUS_UNITS = 420.0
CLOCK_TEXT = "ONE FIXED COMPARISON"
RATE_TEXT = "NO TIME PASSES"


def size_weight_table(spec: Any) -> list[dict[str, Any]]:
    """The full computed table for the spec's declared bodies."""
    cfg = spec.subjects.size_weight
    if cfg is None:
        raise ValueError("size_weight template requires subjects.size_weight")
    ref = next(b for b in cfg.bodies if b.reference)
    rows: list[dict[str, Any]] = []
    for body in cfg.bodies:
        stats = body_stats(float(body.radius_km), float(body.mass_kg))
        radius_units = float(body.radius_km) * float(cfg.display_units_per_km)
        rows.append(
            {
                "name": body.name,
                "x_units": float(body.x_units),
                "radius_km": float(body.radius_km),
                "mass_kg": float(body.mass_kg),
                "density_kg_m3": stats["density_kg_m3"],
                "g_ms2": stats["g_ms2"],
                "v_esc_kms": stats["v_esc_kms"],
                "width_ratio": float(body.radius_km) / float(ref.radius_km),
                "mass_ratio": float(body.mass_kg) / float(ref.mass_kg),
                "radius_units": radius_units,
                "depth_units": float(cfg.depth_units_per_ms2) * stats["g_ms2"],
                "eps_units": float(cfg.funnel_eps_factor) * radius_units,
                "reference": bool(body.reference),
            }
        )
    return rows


def bake_size_weight(
    spec: Any,
    out_path: Path,
    resolved_data: Path,
    time_curve: dict[str, Any],
    npz_payload: dict[str, Any],
    summary: dict[str, Any],
) -> None:
    """Fill npz_payload and summary for a size_weight film."""
    cfg = spec.subjects.size_weight
    if cfg is None:
        raise ValueError("size_weight template requires subjects.size_weight")
    rows = size_weight_table(spec)
    names = [row["name"] for row in rows]

    t_sec: np.ndarray = time_curve["t_sec"]
    t_yr: np.ndarray = time_curve["t_yr"]
    n_frames = len(t_sec)
    ramp = well_ramp(t_sec, float(cfg.ramp_start_sec), float(cfg.ramp_end_sec))

    n_bodies = len(rows)
    centre_z = np.zeros((n_bodies, n_frames), dtype=np.float64)
    centre_xyz = np.zeros((n_bodies, n_frames, 3), dtype=np.float64)
    depth_frame = np.zeros((n_bodies, n_frames), dtype=np.float64)
    for i, row in enumerate(rows):
        depth_frame[i] = ramp * row["depth_units"]
        # The body rests with its lower pole at the funnel's lowest
        # point: centre height = drawn radius - current depth.
        centre_z[i] = row["radius_units"] - depth_frame[i]
        centre_xyz[i, :, 0] = row["x_units"]
        centre_xyz[i, :, 2] = centre_z[i]

    npz_payload.update(
        {
            "body_names": np.asarray(names),
            "body_texture": np.asarray(
                [b.texture or "" for b in cfg.bodies]
            ),
            "body_hex": np.asarray([b.body_hex or "" for b in cfg.bodies]),
            "body_x_units": np.asarray([r["x_units"] for r in rows]),
            "body_radius_km": np.asarray([r["radius_km"] for r in rows]),
            "body_mass_kg": np.asarray([r["mass_kg"] for r in rows]),
            "body_density_kg_m3": np.asarray([r["density_kg_m3"] for r in rows]),
            "body_g_ms2": np.asarray([r["g_ms2"] for r in rows]),
            "body_v_esc_kms": np.asarray([r["v_esc_kms"] for r in rows]),
            "body_width_ratio": np.asarray([r["width_ratio"] for r in rows]),
            "body_mass_ratio": np.asarray([r["mass_ratio"] for r in rows]),
            "body_radius_units": np.asarray([r["radius_units"] for r in rows]),
            "body_depth_units": np.asarray([r["depth_units"] for r in rows]),
            "body_eps_units": np.asarray([r["eps_units"] for r in rows]),
            "body_centre_z_frame": centre_z,
            "body_centre_xyz": centre_xyz,
            "well_depth_frame": depth_frame,
            "well_ramp_frame": ramp,
            "funnel_rim_units": np.asarray(float(cfg.funnel_rim_units), dtype=np.float64),
            "depth_units_per_ms2": np.asarray(
                float(cfg.depth_units_per_ms2), dtype=np.float64
            ),
            "display_units_per_km": np.asarray(
                float(cfg.display_units_per_km), dtype=np.float64
            ),
            "reference_name": np.asarray(
                next(r["name"] for r in rows if r["reference"])
            ),
        }
    )
    summary["size_weight"] = {
        "well_measure": cfg.well_measure,
        "depth_units_per_ms2": float(cfg.depth_units_per_ms2),
        "display_units_per_km": float(cfg.display_units_per_km),
        "funnel_rim_units": float(cfg.funnel_rim_units),
        "ramp_start_sec": float(cfg.ramp_start_sec),
        "ramp_end_sec": float(cfg.ramp_end_sec),
        "bodies": [
            {
                "name": r["name"],
                "radius_km": r["radius_km"],
                "mass_kg": r["mass_kg"],
                "density_kg_m3": round(r["density_kg_m3"], 1),
                "density_g_cm3": round(r["density_kg_m3"] / 1000.0, 3),
                "g_ms2": round(r["g_ms2"], 4),
                "v_esc_kms": round(r["v_esc_kms"], 3),
                "width_ratio_vs_reference": round(r["width_ratio"], 4),
                "mass_ratio_vs_reference": round(r["mass_ratio"], 4),
                "radius_units": round(r["radius_units"], 4),
                "depth_units": round(r["depth_units"], 4),
                "eps_units": round(r["eps_units"], 4),
                "reference": r["reference"],
            }
            for r in rows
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

    # Frame manifest: camera targets are the body centres and the
    # row anchors. The clock states plainly that no time passes:
    # the film is one fixed comparison with a moving camera.
    anchor_map: dict[str, np.ndarray] = {
        row["name"]: centre_xyz[i] for i, row in enumerate(rows)
    }
    anchor_map["row"] = np.zeros((n_frames, 3), dtype=np.float64)
    anchor_map["row_low"] = np.tile(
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
