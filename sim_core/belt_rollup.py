"""Every Asteroid Rolled Into One bake: the belt gathered into one ball.

Truth method: a constants computation from published values, in the
manner of the light-day and size-and-weight bakes. The table is the
published total mass of the main asteroid belt, the published
masses and radii of its four largest members and of the Moon,
declared in the film spec:

- Belt total: 3.0 x 10^21 kg (Krasinsky et al. 2002).
- Moon: radius 1,737.4 km, mass 7.342 x 10^22 kg (NASA Planetary
  Fact Sheet).
- Ceres: radius 469.7 km, mass 9.38 x 10^20 kg (Dawn).
- Vesta: radius 262.7 km, mass 2.5908 x 10^20 kg (Dawn).
- Pallas: radius 256 km, mass 2.04 x 10^20 kg.
- Hygiea: radius 217 km, mass 8.32 x 10^19 kg.

Everything on screen is computed from that table in this module,
with the SI gravitational constant: the belt as a share of the
Moon's mass, each member's share of the belt, Ceres's mean density,
and the radius of the whole belt rolled into one ball at that
density, with the ball's width against the Moon's and its surface
gravity and escape speed.

No simulated time passes and no orbit is integrated. The gather is
a staged drawing: each member travels in a straight line to the
centre over its own declared window and shrinks away as it
arrives, the crowd of small rocks (positions drawn from the spec's
seed; they stand for the countless smaller members) does the same,
and the ball's radius grows as the cube root of the gathered
share, so its volume grows in step with the mass gathered. The
per-frame positions, scales and radii all come from this bake.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from sim_core.belt_rollup_math import (
    ball_radius_km,
    body_stats,
    shrink_after,
    window_u,
)
from sim_core.catalogues import HYGCatalogue
from sim_core.milkyway import (
    CameraAnchorInterpolator,
    build_frame_manifest,
    load_hyg_slice,
    write_frame_manifest,
)

BG_SPHERE_RADIUS_UNITS = 420.0
CLOCK_TEXT = "ONE FIXED COMPARISON"
RATE_TEXT = "NO TIME PASSES"


def belt_rollup_table(spec: Any) -> dict[str, Any]:
    """The full computed table for the spec's declared belt values."""
    cfg = spec.subjects.belt_rollup
    if cfg is None:
        raise ValueError("belt_rollup template requires subjects.belt_rollup")
    belt = float(cfg.belt_mass_kg)
    ref = next(m for m in cfg.members if m.density_reference)
    ref_stats = body_stats(float(ref.radius_km), float(ref.mass_kg))
    density = ref_stats["density_kg_m3"]
    ball_r = ball_radius_km(belt, density)
    ball_stats = body_stats(ball_r, belt)
    members: list[dict[str, Any]] = []
    for m in cfg.members:
        stats = body_stats(float(m.radius_km), float(m.mass_kg))
        members.append(
            {
                "name": m.name,
                "x_units": float(m.x_units),
                "y_units": float(m.y_units),
                "z_units": float(m.z_units),
                "radius_km": float(m.radius_km),
                "mass_kg": float(m.mass_kg),
                "density_kg_m3": stats["density_kg_m3"],
                "g_ms2": stats["g_ms2"],
                "v_esc_kms": stats["v_esc_kms"],
                "belt_share": float(m.mass_kg) / belt,
                "radius_units": float(m.radius_km) * float(cfg.display_units_per_km),
                "density_reference": bool(m.density_reference),
            }
        )
    top4 = sum(m["mass_kg"] for m in members)
    return {
        "belt_mass_kg": belt,
        "moon_radius_km": float(cfg.moon_radius_km),
        "moon_mass_kg": float(cfg.moon_mass_kg),
        "belt_share_of_moon": belt / float(cfg.moon_mass_kg),
        "members": members,
        "top_members_mass_kg": top4,
        "top_members_share": top4 / belt,
        "remainder_share": 1.0 - top4 / belt,
        "density_reference_name": ref.name,
        "ball_density_kg_m3": density,
        "ball_radius_km": ball_r,
        "ball_diameter_km": 2.0 * ball_r,
        "ball_g_ms2": ball_stats["g_ms2"],
        "ball_v_esc_kms": ball_stats["v_esc_kms"],
        "ball_width_vs_moon": (2.0 * ball_r) / (2.0 * float(cfg.moon_radius_km)),
        "ball_radius_units": ball_r * float(cfg.display_units_per_km),
        "moon_radius_units": float(cfg.moon_radius_km) * float(cfg.display_units_per_km),
    }


def member_windows(cfg: Any, index: int) -> tuple[float, float]:
    """The gather window for member index (staggered inside the span)."""
    start = float(cfg.gather_start_sec) + 0.8 * index
    end = float(cfg.gather_end_sec) - 1.5 + 0.5 * index
    return start, end


def bake_belt_rollup(
    spec: Any,
    out_path: Path,
    resolved_data: Path,
    time_curve: dict[str, Any],
    npz_payload: dict[str, Any],
    summary: dict[str, Any],
) -> None:
    """Fill npz_payload and summary for a belt_rollup film."""
    cfg = spec.subjects.belt_rollup
    if cfg is None:
        raise ValueError("belt_rollup template requires subjects.belt_rollup")
    table = belt_rollup_table(spec)
    members = table["members"]
    names = [m["name"] for m in members]

    t_sec: np.ndarray = time_curve["t_sec"]
    t_yr: np.ndarray = time_curve["t_yr"]
    n_frames = len(t_sec)

    ball_centre = np.array([float(cfg.ball_centre_x), 0.0, 0.0], dtype=np.float64)

    # Members: straight-line gather to the ball centre over each
    # member's own window, shrinking away in the last quarter of
    # the travel.
    n_members = len(members)
    member_xyz = np.zeros((n_members, n_frames, 3), dtype=np.float64)
    member_scale = np.zeros((n_members, n_frames), dtype=np.float64)
    member_u = np.zeros((n_members, n_frames), dtype=np.float64)
    for i, m in enumerate(members):
        start_xyz = np.array(
            [m["x_units"], m["y_units"], m["z_units"]], dtype=np.float64
        )
        w0, w1 = member_windows(cfg, i)
        u = window_u(t_sec, w0, w1)
        member_u[i] = u
        member_xyz[i] = start_xyz[None, :] + u[:, None] * (ball_centre - start_xyz)[None, :]
        member_scale[i] = shrink_after(u, 0.75)

    # The ball: radius grows as the cube root of the gathered share.
    gathered = window_u(t_sec, float(cfg.growth_start_sec), float(cfg.growth_end_sec))
    ball_radius_frame = table["ball_radius_units"] * np.cbrt(gathered)

    # The Moon: slides in from the right after the ball is whole.
    moon_u = window_u(t_sec, float(cfg.moon_start_sec), float(cfg.moon_end_sec))
    moon_xyz = np.zeros((n_frames, 3), dtype=np.float64)
    moon_xyz[:, 0] = float(cfg.moon_start_x) + moon_u * (
        float(cfg.moon_final_x) - float(cfg.moon_start_x)
    )

    # The crowd: seeded stand-ins for the countless smaller members.
    # Each rock has its own delay inside the gather span and shrinks
    # away as it reaches the centre.
    rng = np.random.default_rng(int(cfg.rock_seed))
    n_rocks = int(cfg.rock_count)
    # Seeded field positions, kept clear of the named members so no
    # rock sits on a member's face: a candidate is redrawn while it
    # falls within a member's drawn radius plus a margin.
    member_starts = np.array(
        [[m["x_units"], m["y_units"], m["z_units"]] for m in members],
        dtype=np.float64,
    )
    member_clear = np.array(
        [m["radius_units"] + 0.5 for m in members], dtype=np.float64
    )
    rock_start = np.zeros((n_rocks, 3), dtype=np.float64)
    for j in range(n_rocks):
        for _attempt in range(200):
            cand = np.array(
                [
                    rng.uniform(-8.5, 8.5),
                    rng.uniform(-4.2, 4.2),
                    rng.uniform(-1.4, 1.4),
                ]
            )
            dists = np.linalg.norm(member_starts - cand[None, :], axis=1)
            if np.all(dists > member_clear):
                break
        rock_start[j] = cand
    rock_radius_units = rng.uniform(0.05, 0.17, n_rocks)
    rock_shape = rng.uniform(0.65, 1.35, (n_rocks, 3))
    rock_delay = rng.uniform(0.0, 1.0, n_rocks)
    rock_u = np.zeros((n_rocks, n_frames), dtype=np.float64)
    rock_scale = np.zeros((n_rocks, n_frames), dtype=np.float64)
    for j in range(n_rocks):
        w0 = float(cfg.gather_start_sec) + 2.5 * float(rock_delay[j])
        u = window_u(t_sec, w0, w0 + 8.0)
        rock_u[j] = u
        rock_scale[j] = shrink_after(u, 0.8)

    npz_payload.update(
        {
            "member_names": np.asarray(names),
            "member_hex": np.asarray([m.body_hex or "" for m in cfg.members]),
            "member_radius_km": np.asarray([m["radius_km"] for m in members]),
            "member_mass_kg": np.asarray([m["mass_kg"] for m in members]),
            "member_density_kg_m3": np.asarray([m["density_kg_m3"] for m in members]),
            "member_g_ms2": np.asarray([m["g_ms2"] for m in members]),
            "member_v_esc_kms": np.asarray([m["v_esc_kms"] for m in members]),
            "member_belt_share": np.asarray([m["belt_share"] for m in members]),
            "member_radius_units": np.asarray([m["radius_units"] for m in members]),
            "member_centre_xyz": member_xyz,
            "member_scale_frame": member_scale,
            "member_u_frame": member_u,
            "belt_mass_kg": np.asarray(table["belt_mass_kg"], dtype=np.float64),
            "belt_share_of_moon": np.asarray(table["belt_share_of_moon"], dtype=np.float64),
            "top_members_share": np.asarray(table["top_members_share"], dtype=np.float64),
            "remainder_share": np.asarray(table["remainder_share"], dtype=np.float64),
            "ball_centre_xyz": np.tile(ball_centre, (n_frames, 1)),
            "ball_radius_km": np.asarray(table["ball_radius_km"], dtype=np.float64),
            "ball_diameter_km": np.asarray(table["ball_diameter_km"], dtype=np.float64),
            "ball_density_kg_m3": np.asarray(table["ball_density_kg_m3"], dtype=np.float64),
            "ball_g_ms2": np.asarray(table["ball_g_ms2"], dtype=np.float64),
            "ball_v_esc_kms": np.asarray(table["ball_v_esc_kms"], dtype=np.float64),
            "ball_width_vs_moon": np.asarray(table["ball_width_vs_moon"], dtype=np.float64),
            "ball_radius_units": np.asarray(table["ball_radius_units"], dtype=np.float64),
            "ball_radius_frame": ball_radius_frame,
            "gathered_frame": gathered,
            "moon_radius_km": np.asarray(table["moon_radius_km"], dtype=np.float64),
            "moon_mass_kg": np.asarray(table["moon_mass_kg"], dtype=np.float64),
            "moon_diameter_km": np.asarray(2.0 * table["moon_radius_km"], dtype=np.float64),
            "moon_radius_units": np.asarray(table["moon_radius_units"], dtype=np.float64),
            "moon_centre_xyz": moon_xyz,
            "moon_u_frame": moon_u,
            "rock_start_xyz": rock_start,
            "rock_radius_units": rock_radius_units,
            "rock_shape": rock_shape,
            "rock_u_frame": rock_u.astype(np.float32),
            "rock_scale_frame": rock_scale.astype(np.float32),
            "display_units_per_km": np.asarray(
                float(cfg.display_units_per_km), dtype=np.float64
            ),
        }
    )
    summary["belt_rollup"] = {
        "belt_mass_kg": table["belt_mass_kg"],
        "moon_radius_km": table["moon_radius_km"],
        "moon_mass_kg": table["moon_mass_kg"],
        "belt_pct_of_moon": round(100.0 * table["belt_share_of_moon"], 3),
        "top_members_pct": round(100.0 * table["top_members_share"], 2),
        "remainder_pct": round(100.0 * table["remainder_share"], 2),
        "density_reference": table["density_reference_name"],
        "ball_density_kg_m3": round(table["ball_density_kg_m3"], 1),
        "ball_radius_km": round(table["ball_radius_km"], 1),
        "ball_diameter_km": round(table["ball_diameter_km"], 1),
        "ball_g_ms2": round(table["ball_g_ms2"], 4),
        "ball_v_esc_kms": round(table["ball_v_esc_kms"], 3),
        "ball_width_vs_moon": round(table["ball_width_vs_moon"], 4),
        "ball_radius_units": round(table["ball_radius_units"], 4),
        "moon_radius_units": round(table["moon_radius_units"], 4),
        "members": [
            {
                "name": m["name"],
                "radius_km": m["radius_km"],
                "mass_kg": m["mass_kg"],
                "density_kg_m3": round(m["density_kg_m3"], 1),
                "g_ms2": round(m["g_ms2"], 4),
                "v_esc_kms": round(m["v_esc_kms"], 3),
                "belt_pct": round(100.0 * m["belt_share"], 2),
                "radius_units": round(m["radius_units"], 4),
            }
            for m in members
        ],
    }
    if cfg.values_source:
        summary["credits"].append(f"Belt values: {cfg.values_source}.")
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

    # Frame manifest: camera targets are the field centre and the
    # settled pair. The clock states plainly that no time passes:
    # the film is one staged comparison with a moving camera.
    pair_anchor = np.tile(
        np.array(
            [(float(cfg.ball_centre_x) + float(cfg.moon_final_x)) / 2.0, 0.0, 0.0],
            dtype=np.float64,
        ),
        (n_frames, 1),
    )
    anchor_map: dict[str, np.ndarray] = {
        "field": np.zeros((n_frames, 3), dtype=np.float64),
        "pair": pair_anchor,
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
    for frame_meta in manifest["frames"]:
        frame_meta["clock_text"] = CLOCK_TEXT
        frame_meta["rate_label"] = RATE_TEXT
    manifest_path = write_frame_manifest(manifest, out_path / "frame_manifest.json")
    summary["frame_manifest_path"] = str(manifest_path)
