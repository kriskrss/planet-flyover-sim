"""Archetype 1 (galactic_orbit / solar_orbit): Sun and stars orbiting the Milky Way."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from blender_kit.camera_rigs import (
    apply_camera_pose,
    camera_settings_from_manifest,
    create_camera,
)
from blender_kit.compat_53 import (
    PALETTE_HEX,
    configure_eevee_render,
    reset_scene,
    setup_fog_glow_compositor,
    setup_observatory_world,
    update_scene_frame,
    update_motion_blur_for_frame,
)
from blender_kit.galaxy_builder import (
    build_point_cloud_starfield,
    build_procedural_galaxy,
    starfield_attributes_from_hyg,
)
from blender_kit.materials import (
    build_tapered_trail_ribbon,
    bv_to_linear_rgb,
    make_hero_planet,
    update_trail_ribbon,
)
from blender_kit.preview_plan import select_preview_frames
from blender_kit.project_2d import project_world_points, write_screen_anchors
from blender_kit.shard_cli import add_shard_args, resolve_frame_range


def _subsample_trail_points(
    past_xyz: np.ndarray,
    fwd_xyz: np.ndarray,
    max_points: int = 140,
) -> np.ndarray:
    """Concatenate past and current solar arc points and subsample cleanly."""
    if len(past_xyz) >= 2:
        combined = np.vstack([past_xyz[:-1], fwd_xyz])
    else:
        combined = fwd_xyz
    if len(combined) <= max_points:
        return combined
    indices = np.unique(np.round(np.linspace(0, len(combined) - 1, max_points)).astype(int))
    return combined[indices]


def render_galactic_orbit_scene(
    truth_path: Path,
    out_dir: Path,
    manifest_path: Path | None = None,
    preview: bool = False,
    force: bool = False,
    samples: int = 16,
    lens_mm: float = 30.0,
    spec_path: Path | None = None,
    frame_start: int | None = None,
    frame_end: int | None = None,
    anchors_out: Path | None = None,
) -> Path:
    """Build the Blender 5.3 scene from baked truth and render preview or full PNG frames."""
    import bpy

    out_dir.mkdir(parents=True, exist_ok=True)
    m_path = manifest_path if manifest_path is not None else (out_dir / "frame_manifest.json")
    if not m_path.exists():
        m_path = truth_path.parent / "frame_manifest.json"
    if not m_path.exists():
        raise FileNotFoundError(f"Missing frame_manifest.json at {m_path}")

    manifest = json.loads(m_path.read_text(encoding="utf-8"))
    width = int(manifest["width"])
    height = int(manifest["height"])
    fps = int(manifest["fps"])
    frames_meta: list[dict[str, Any]] = manifest["frames"]
    n_frames = len(frames_meta)

    with np.load(truth_path, allow_pickle=False) as truth:
        t_yr = truth["t_yr"].astype(np.float64)
        sun_scene_xyz = truth["sun_scene_xyz"].astype(np.float64)
        tracked_scene_xyz = truth["tracked_scene_xyz"].astype(np.float64)
        tracked_names = [str(n) for n in truth["tracked_names"]]
        tracked_mags = truth["tracked_mags"].astype(np.float64)
        tracked_cis = truth["tracked_cis"].astype(np.float64)
        tracked_dist_ly = truth["tracked_dist_ly"].astype(np.float64)
        sun_past_scene_xyz = (
            truth["sun_past_scene_xyz"].astype(np.float64)
            if "sun_past_scene_xyz" in truth.files
            else np.zeros((0, 3), dtype=np.float64)
        )

    bg_path = truth_path.parent / "bg_stars_hyg.npz"
    if not bg_path.exists():
        bg_path = out_dir / "bg_stars_hyg.npz"

    scene = reset_scene()
    configure_eevee_render(scene, width=width, height=height, samples=int(samples), fps=fps)
    setup_observatory_world(scene, bg_hex=PALETTE_HEX["space_bg"])
    setup_fog_glow_compositor(scene, threshold=0.90, strength=0.65, size=0.68)

    scale_cfg = manifest.get("scale_map", {})
    sun_cfg = manifest.get("sun_galactic", {})
    galaxy_radius_units = float(scale_cfg.get("galaxy_radius_units", 42.0))
    galaxy_radius_kpc = float(scale_cfg.get("galaxy_radius_kpc", 15.0))
    r0_kpc = float(sun_cfg.get("r0_kpc", 8.2))
    solar_r_units = r0_kpc * (galaxy_radius_units / max(galaxy_radius_kpc, 1e-6))
    trail_radius = float(scale_cfg.get("trail_thickness_units", 0.18))

    milkyway_root = build_procedural_galaxy(
        name="MilkyWay",
        radius_units=galaxy_radius_units,
        n_stars=7500,
        solar_radius_units=solar_r_units,
        include_sgr_a=True,
        include_cyan_waves=True,
        seed=42,
        star_subdivisions=2,
        star_radius_scale=0.58,
    )

    hyg_starfield_obj = None
    if bg_path.exists():
        with np.load(bg_path, allow_pickle=False) as bg:
            bg_xyz = bg["scene_xyz"].astype(np.float32)
            bg_mag = bg["mag"].astype(np.float64)
            bg_ci = bg["ci"].astype(np.float64)
        if len(bg_xyz) > 0:
            bg_attrs = starfield_attributes_from_hyg(
                bg_xyz,
                bg_mag,
                bg_ci,
                mag_limit=9.5,
                min_radius=0.012,
                max_radius=0.042,
                min_strength=0.25,
                max_strength=2.2,
            )
            hyg_starfield_obj = build_point_cloud_starfield(
                name="HYG_Starfield",
                positions=bg_attrs["positions"],
                radii=bg_attrs["radii"],
                colors_linear=bg_attrs["colors"],
                strengths=bg_attrs["strengths"],
                subdivisions=3,
            )

    sun0 = sun_scene_xyz[0]
    sun_obj = make_hero_planet("Sun", radius=0.20, location=tuple(sun0), segments=48, rings=24)

    n_tracked = len(tracked_names)
    t_col = np.ones((n_tracked, 4), dtype=np.float32)
    mag_norm = np.clip((2.5 - tracked_mags) / 4.0, 0.0, 1.0)
    t_rad = (0.06 + 0.05 * mag_norm).astype(np.float32)
    t_str = (2.8 + 1.4 * mag_norm).astype(np.float32)
    for idx in range(n_tracked):
        r, g, b = bv_to_linear_rgb(float(tracked_cis[idx]))
        t_col[idx, :3] = [r, g, b]

    tracked_mesh_obj = build_point_cloud_starfield(
        name="TrackedStars",
        positions=tracked_scene_xyz[0].astype(np.float32),
        radii=t_rad,
        colors_linear=t_col,
        strengths=t_str,
        subdivisions=3,
    )

    init_trail_pts = _subsample_trail_points(sun_past_scene_xyz, sun_scene_xyz[:1])
    trail_obj = build_tapered_trail_ribbon(
        name="SunTrail",
        points_xyz=init_trail_pts,
        radius=trail_radius,
        color_hex=PALETTE_HEX["trail_coral"],
        head_strength=5.2,
        tail_strength=0.12,
        tail_alpha=0.04,
        radial_segments=10,
        taper_tail_ratio=0.14,
        smooth_subdivisions=2,
    )

    cam = create_camera(scene, clip_start=0.05, clip_end=2500.0, **camera_settings_from_manifest(manifest, lens_mm))

    if preview:
        render_set = set(select_preview_frames(manifest, spec_path=spec_path))
        png_dir = out_dir / "preview_3d"
        loop_start, loop_end = 0, n_frames
    else:
        loop_start, loop_end = resolve_frame_range(n_frames, frame_start, frame_end)
        render_set = set(range(loop_start, loop_end))
        png_dir = out_dir / "frames_3d"
    png_dir.mkdir(parents=True, exist_ok=True)

    rot_sign = float(manifest.get("galaxy_rotation_sign", -1.0))
    omega_gal = float(manifest.get("omega_gal_rad_per_myr", 0.0287))

    anchors_frames: list[dict[str, Any]] = []
    tracked_mesh = tracked_mesh_obj.data

    for f_idx in range(loop_start, loop_end):
        m_frame = frames_meta[f_idx]
        sun_xyz = sun_scene_xyz[f_idx]
        sun_obj.location = tuple(sun_xyz)

        if hyg_starfield_obj is not None:
            delta_sun = sun_xyz - sun0
            hyg_starfield_obj.location = tuple(delta_sun)

        t_myr = float(t_yr[f_idx]) / 1e6
        milkyway_root.rotation_euler = (0.0, 0.0, rot_sign * omega_gal * t_myr)

        cur_stars_xyz = tracked_scene_xyz[f_idx]
        for v_idx in range(n_tracked):
            tracked_mesh.vertices[v_idx].co = tuple(cur_stars_xyz[v_idx])
        tracked_mesh.update()

        apply_camera_pose(cam, m_frame["cam_pos"], m_frame["cam_target"], up_vec=m_frame.get("cam_up"))
        update_motion_blur_for_frame(scene, manifest.get("camera"), frames_meta, f_idx, int(manifest["fps"]))
        update_scene_frame(scene, f_idx)

        pts_map = {s_name: cur_stars_xyz[i] for i, s_name in enumerate(tracked_names)}
        meta_map = {
            s_name: {
                "dist_ly": float(tracked_dist_ly[f_idx, i]),
                "priority": float(n_tracked - i),
            }
            for i, s_name in enumerate(tracked_names)
        }
        proj = project_world_points(scene, cam, pts_map, extra_meta=meta_map)
        anchors_frames.append(
            {
                "frame": f_idx,
                "t_sec": float(m_frame["t_sec"]),
                "t_yr": float(m_frame["t_yr"]),
                "rate_label": str(m_frame["rate_label"]),
                "anchors": proj,
            }
        )

        if f_idx in render_set:
            out_png = png_dir / f"frame_{f_idx:04d}.png"
            if not force and out_png.exists() and out_png.stat().st_size > 0:
                continue
            trail_pts = _subsample_trail_points(sun_past_scene_xyz, sun_scene_xyz[: f_idx + 1])
            update_trail_ribbon(
                trail_obj,
                points_xyz=trail_pts,
                radius=trail_radius,
                radial_segments=10,
                taper_tail_ratio=0.14,
                smooth_subdivisions=2,
            )
            scene.render.filepath = str(out_png)
            bpy.ops.render.render(write_still=True)

    out_anchors = Path(anchors_out) if anchors_out is not None else (out_dir / "screen_anchors.json")
    return write_screen_anchors(out_anchors, width, height, fps, anchors_frames)


def main() -> int:
    parser = argparse.ArgumentParser(description="Render galactic_orbit / solar_orbit scene in Blender.")
    parser.add_argument("--spec", type=Path, default=None, help="Film spec.yaml")
    parser.add_argument("--truth", type=Path, required=True, help="Path to truth_frames.npz")
    parser.add_argument("--out", type=Path, required=True, help="Film output directory")
    parser.add_argument("--manifest", type=Path, default=None, help="Optional path to frame_manifest.json")
    parser.add_argument("--preview", action="store_true", help="Render keyframe-smart preview look stills")
    parser.add_argument("--force", action="store_true", help="Re-render frames that already exist on disk")
    parser.add_argument("--samples", type=int, default=16, help="EEVEE TAA render samples")
    parser.add_argument("--lens", type=float, default=30.0, help="Camera focal length in mm")
    add_shard_args(parser)
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
    args = parser.parse_args(argv)

    anchors_path = render_galactic_orbit_scene(
        truth_path=args.truth,
        out_dir=args.out,
        manifest_path=args.manifest,
        preview=bool(args.preview),
        force=bool(args.force),
        samples=int(args.samples),
        lens_mm=float(args.lens),
        spec_path=args.spec,
        frame_start=args.frame_start,
        frame_end=args.frame_end,
        anchors_out=Path(args.anchors_out) if args.anchors_out else None,
    )
    print(f"Wrote screen anchors: {anchors_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
