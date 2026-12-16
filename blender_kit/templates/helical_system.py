"""Archetype helical_system: the Sun's galactic road with the planets winding around it."""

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
    make_hero_planet,
    update_trail_ribbon,
)
from blender_kit.preview_plan import select_preview_frames
from blender_kit.project_2d import project_world_points, write_screen_anchors
from blender_kit.shard_cli import add_shard_args, resolve_frame_range

PLANET_RADII: dict[str, float] = {
    "Mercury": 0.13,
    "Venus": 0.20,
    "Earth": 0.21,
    "Mars": 0.16,
    "Jupiter": 0.50,
    "Saturn": 0.44,
    "Uranus": 0.28,
    "Neptune": 0.27,
}

PLANET_TRAIL_COLORS: dict[str, str] = {
    "Mercury": "#B8A89A",
    "Venus": "#E8C88A",
    "Earth": "#7FB2E5",
    "Mars": "#E08A5A",
    "Jupiter": "#D8B28A",
    "Saturn": "#E5D29A",
    "Uranus": "#9AD8D8",
    "Neptune": "#7F9AE5",
}

PLANET_PERIODS_YR: dict[str, float] = {
    "Mercury": 0.241,
    "Venus": 0.615,
    "Earth": 1.000,
    "Mars": 1.881,
    "Jupiter": 11.86,
    "Saturn": 29.45,
    "Uranus": 84.02,
    "Neptune": 164.8,
}

# name -> (span_years or None for full history, grid decimation, point cap).
# Inner planets: short spans sampled at full grid density, so their coils stay smooth.
# Outer planets: full history, decimated; their angular steps stay small.
TRAIL_PLAN: dict[str, tuple[float | None, int, int]] = {
    "Mercury": (2.5, 1, 200),
    "Venus": (5.0, 1, 380),
    "Earth": (7.0, 1, 540),
    "Mars": (10.0, 1, 760),
    "Jupiter": (None, 13, 1500),
    "Saturn": (None, 26, 800),
    "Uranus": (None, 52, 420),
    "Neptune": (None, 104, 220),
}


def _subsample(points: np.ndarray, max_points: int) -> np.ndarray:
    if len(points) <= max_points:
        return points
    indices = np.unique(np.round(np.linspace(0, len(points) - 1, max_points)).astype(int))
    return points[indices]


def _trail_points(
    trail_t: np.ndarray,
    trail_world: np.ndarray,
    planet_idx: int,
    planet_name: str,
    t_now: float,
) -> np.ndarray:
    """Path history up to t_now, sampled per TRAIL_PLAN so coils stay smooth."""
    span, decimation, cap = TRAIL_PLAN[planet_name]
    mask = trail_t <= t_now + 1e-9
    if span is not None:
        mask &= trail_t >= t_now - span
    pts = trail_world[mask, planet_idx, :][::decimation]
    return _subsample(pts, cap)


def render_helical_system_scene(
    truth_path: Path,
    out_dir: Path,
    manifest_path: Path | None = None,
    preview: bool = False,
    force: bool = False,
    samples: int = 16,
    lens_mm: float = 30.0,
    frame_start: int | None = None,
    frame_end: int | None = None,
    anchors_out: Path | None = None,
    spec_path: Path | None = None,
) -> Path:
    """Build the helical system scene from baked truth and render PNG frames."""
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
        sun_past_scene_xyz = truth["sun_past_scene_xyz"].astype(np.float64)
        planet_names = [str(n) for n in truth["planet_names"]]
        planet_world = truth["planet_world_scene_xyz"].astype(np.float64)
        planet_dist_au = truth["planet_dist_au"].astype(np.float64)
        trail_t = truth["planet_trail_t_yr"].astype(np.float64)
        trail_world = truth["planet_trail_world_scene_xyz"].astype(np.float64)

    bg_path = truth_path.parent / "bg_stars_hyg.npz"
    if not bg_path.exists():
        bg_path = out_dir / "bg_stars_hyg.npz"

    scene = reset_scene()
    configure_eevee_render(scene, width=width, height=height, samples=int(samples), fps=fps)
    setup_observatory_world(scene, bg_hex=PALETTE_HEX["space_bg"])
    setup_fog_glow_compositor(scene, threshold=0.90, strength=0.65, size=0.68)

    scale_cfg = manifest.get("scale_map", {})
    trail_radius_sun = float(scale_cfg.get("trail_thickness_units", 0.09))

    galaxy_root = build_procedural_galaxy(
        name="MilkyWayBackdrop",
        radius_units=42.0,
        n_stars=4500,
        solar_radius_units=23.0,
        include_sgr_a=True,
        include_cyan_waves=False,
        seed=42,
        star_subdivisions=2,
        star_radius_scale=0.15,
    )
    galaxy_root.location = (0.0, 0.0, 0.0)
    galaxy_root.scale = (1.0, 1.0, 1.0)
    galaxy_root.rotation_euler = (0.0, 0.0, 0.0)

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
                min_radius=0.010,
                max_radius=0.016,
                min_strength=0.25,
                max_strength=1.0,
            )
            build_point_cloud_starfield(
                name="HYG_Starfield",
                positions=bg_attrs["positions"],
                radii=bg_attrs["radii"],
                colors_linear=bg_attrs["colors"],
                strengths=bg_attrs["strengths"],
                subdivisions=3,
            )

    sun_obj = make_hero_sun(sun_scene_xyz[0])
    light_data = bpy.data.lights.new(name="SunLight", type="POINT")
    light_data.energy = 2500.0
    light_obj = bpy.data.objects.new(name="SunLight", object_data=light_data)
    scene.collection.objects.link(light_obj)
    light_obj.parent = sun_obj
    light_obj.location = (0.0, 0.0, 0.0)

    planet_objs: dict[str, Any] = {}
    for name in planet_names:
        planet_objs[name] = make_hero_planet(
            name,
            radius=PLANET_RADII[name],
            location=tuple(planet_world[0, planet_names.index(name)]),
            segments=40,
            rings=24,
        )

    sun_trail_pts = _subsample(
        np.vstack([sun_past_scene_xyz, sun_scene_xyz[:1]]), 140
    )
    sun_trail = build_tapered_trail_ribbon(
        name="SunTrail",
        points_xyz=sun_trail_pts,
        radius=trail_radius_sun,
        color_hex=PALETTE_HEX["trail_coral"],
        head_strength=3.0,
        tail_strength=0.12,
        tail_alpha=0.04,
        radial_segments=10,
        taper_tail_ratio=0.14,
        smooth_subdivisions=2,
    )

    planet_trails: dict[str, Any] = {}
    for idx, name in enumerate(planet_names):
        pts0 = _trail_points(trail_t, trail_world, idx, name, float(t_yr[0]))
        if len(pts0) >= 2:
            planet_trails[name] = build_tapered_trail_ribbon(
                name=f"{name}Trail",
                points_xyz=pts0,
                radius=0.022,
                color_hex=PLANET_TRAIL_COLORS[name],
                head_strength=1.9,
                tail_strength=0.10,
                tail_alpha=0.08,
                radial_segments=8,
                taper_tail_ratio=0.14,
                smooth_subdivisions=2,
            )

    sun_marker = make_hero_planet(
        "Sun", radius=1.15, location=tuple(sun_scene_xyz[0]), segments=32, rings=16
    )
    sun_marker.name = "SunMarker"

    cam = create_camera(scene, clip_start=0.05, clip_end=2500.0, **camera_settings_from_manifest(manifest, lens_mm))

    if preview:
        render_set = set(select_preview_frames(manifest, spec_path=spec_path))
        loop_start, loop_end = 0, n_frames
        png_dir = out_dir / "preview_3d"
    else:
        loop_start, loop_end = resolve_frame_range(n_frames, frame_start, frame_end)
        render_set = set(range(loop_start, loop_end))
        png_dir = out_dir / "frames_3d"
    png_dir.mkdir(parents=True, exist_ok=True)

    anchors_frames: list[dict[str, Any]] = []
    n_planets = len(planet_names)
    act1_last_idx = 0
    for _i, _m in enumerate(frames_meta):
        if float(_m["t_sec"]) <= 24.0:
            act1_last_idx = _i
    sun_ref = sun_scene_xyz[act1_last_idx]

    for f_idx in range(loop_start, loop_end):
        m_frame = frames_meta[f_idx]
        sun_obj.location = tuple(sun_scene_xyz[f_idx])
        for idx, name in enumerate(planet_names):
            planet_objs[name].location = tuple(planet_world[f_idx, idx])

        apply_camera_pose(cam, m_frame["cam_pos"], m_frame["cam_target"], up_vec=m_frame.get("cam_up"))
        update_motion_blur_for_frame(scene, manifest.get("camera"), frames_meta, f_idx, int(manifest["fps"]))
        update_scene_frame(scene, f_idx)

        sun_marker.location = tuple(sun_scene_xyz[f_idx])
        sun_marker.hide_render = float(m_frame["t_sec"]) < 23.5
        if f_idx > act1_last_idx:
            carry = tuple(sun_scene_xyz[f_idx] - sun_ref)
            for _trail in planet_trails.values():
                _trail.location = carry
        if float(m_frame["t_sec"]) <= 24.5:
            pts_map = {name: planet_world[f_idx, idx] for idx, name in enumerate(planet_names)}
            meta_map = {
                name: {
                    "dist_ly": float(planet_dist_au[f_idx, idx]),
                    "priority": float(n_planets - idx),
                }
                for idx, name in enumerate(planet_names)
            }
        else:
            pts_map = {}
            meta_map = {}
        proj = project_world_points(scene, cam, pts_map, extra_meta=meta_map, radii_world={name: float(PLANET_RADII[name]) for name in planet_names})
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
            sun_pts = _subsample(
                np.vstack([sun_past_scene_xyz, sun_scene_xyz[: f_idx + 1]]), 140
            )
            update_trail_ribbon(
                sun_trail,
                points_xyz=sun_pts,
                radius=trail_radius_sun,
                radial_segments=10,
                taper_tail_ratio=0.14,
                smooth_subdivisions=2,
            )
            for idx, name in enumerate(planet_names):
                if name not in planet_trails:
                    continue
                pts = _trail_points(
                    trail_t, trail_world, idx, name, float(t_yr[f_idx])
                )
                if len(pts) >= 2:
                    update_trail_ribbon(
                        planet_trails[name],
                        points_xyz=pts,
                        radius=0.022,
                        radial_segments=8,
                        taper_tail_ratio=0.14,
                        smooth_subdivisions=2,
                    )
            scene.render.filepath = str(out_png)
            bpy.ops.render.render(write_still=True)

    out_anchors = Path(anchors_out) if anchors_out is not None else (out_dir / "screen_anchors.json")
    return write_screen_anchors(out_anchors, width, height, fps, anchors_frames)


def make_hero_sun(location: np.ndarray) -> Any:
    """Build the textured Sun hero sphere."""
    return make_hero_planet(
        "Sun", radius=0.50, location=tuple(location), segments=48, rings=24
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Render helical_system scene in Blender.")
    parser.add_argument("--spec", type=Path, default=None, help="Accepted for Makefile compatibility")
    parser.add_argument("--truth", type=Path, required=True, help="Path to truth_frames.npz")
    parser.add_argument("--out", type=Path, required=True, help="Film output directory")
    parser.add_argument("--manifest", type=Path, default=None, help="Optional path to frame_manifest.json")
    parser.add_argument("--preview", action="store_true", help="Render 4 preview look stills")
    parser.add_argument("--force", action="store_true", help="Re-render existing frames")
    parser.add_argument("--samples", type=int, default=16, help="EEVEE TAA render samples")
    parser.add_argument("--lens", type=float, default=30.0, help="Camera focal length in mm")
    add_shard_args(parser)
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
    args = parser.parse_args(argv)

    anchors_path = render_helical_system_scene(
        truth_path=args.truth,
        out_dir=args.out,
        manifest_path=args.manifest,
        preview=bool(args.preview),
        force=bool(args.force),
        samples=int(args.samples),
        lens_mm=float(args.lens),
        frame_start=args.frame_start,
        frame_end=args.frame_end,
        anchors_out=Path(args.anchors_out) if args.anchors_out else None,
        spec_path=args.spec,
    )
    print(f"Wrote screen anchors: {anchors_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
