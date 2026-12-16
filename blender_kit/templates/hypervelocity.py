"""Render the hypervelocity star scene in Blender (EEVEE).

One continuous shot from above the Milky Way's disc. The camera
opens close on the galactic centre at the moment of the kick, then
pulls back and follows S5-HVS1 as its trail runs out past the Sun's
circle and beyond the disc's edge, diving below the plane. The disc
is the kit's procedural galaxy with the Sgr A* marker and the cyan
ring at the Sun's radius; the Sun itself is a fixed gold marker at
its present-day position. The star's path is drawn from the dense
bake grid up to each frame, never past it. Every position comes
from truth_frames.npz (the hypervelocity bake); the template only
draws.
"""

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
    make_emissive_material,
    update_trail_ribbon,
)
from blender_kit.project_2d import project_world_points, write_screen_anchors

# Disc and marker sizes are set for visibility and disclosed in
# SCRIPT.md; the geometry itself comes from the bake's declared
# linear scale.
STAR_RADIUS = 0.42
STAR_COLOR = "#EAF2FF"
SUN_RADIUS = 0.34
SUN_COLOR = "#FFD27D"
TRAIL_RADIUS = 0.09
TRAIL_POINT_CAP = 1600


def _subsample(points: np.ndarray, max_points: int) -> np.ndarray:
    """Evenly subsample a polyline to at most max_points, keeping both ends."""
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) <= max_points:
        return pts
    stride = int(np.ceil(len(pts) / float(max_points)))
    out = pts[::stride]
    if not np.array_equal(out[-1], pts[-1]):
        out = np.vstack([out, pts[-1]])
    return out


def _sphere(name: str, radius: float, color_hex: str, strength: float, location):
    import bpy

    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=24, ring_count=16, radius=radius, location=tuple(location)
    )
    obj = bpy.context.active_object
    obj.name = name
    for poly in obj.data.polygons:
        poly.use_smooth = True
    obj.data.materials.append(
        make_emissive_material(f"{name}_Mat", color_hex, strength=strength)
    )
    return obj


def render_hypervelocity_scene(
    truth_path: Path,
    out_dir: Path,
    manifest_path: Path | None = None,
    preview: bool = False,
    force: bool = False,
    samples: int = 16,
    lens_mm: float = 30.0,
) -> Path:
    """Build the hypervelocity scene from baked truth and render PNG frames."""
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
        star_name = str(truth["hvs_name"])
        star_scene = truth["star_scene_xyz"].astype(np.float64)
        star_dist = truth["star_dist_kpc"].astype(np.float64)
        sun_scene = truth["sun_scene_xyz"].astype(np.float64)
        sun_gc = truth["sun_gc_kpc"].astype(np.float64)
        dense_t = truth["dense_t_yr"].astype(np.float64)
        dense_scene = truth["dense_star_scene_xyz"].astype(np.float64)
        t_yr = truth["t_yr"].astype(np.float64)
        disc_radius_units = float(truth["disc_radius_units"])
        solar_radius_units = float(truth["solar_radius_units"])

    bg_path = truth_path.parent / "bg_stars_hyg.npz"
    if not bg_path.exists():
        bg_path = out_dir / "bg_stars_hyg.npz"

    scene = reset_scene()
    configure_eevee_render(scene, width=width, height=height, samples=int(samples), fps=fps)
    setup_observatory_world(scene, bg_hex=PALETTE_HEX["space_bg"])
    setup_fog_glow_compositor(scene, threshold=0.90, strength=0.65, size=0.68)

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
                min_radius=1.1,
                max_radius=2.3,
                min_strength=0.25,
                max_strength=1.6,
            )
            build_point_cloud_starfield(
                name="HYG_Starfield",
                positions=bg_attrs["positions"],
                radii=bg_attrs["radii"],
                colors_linear=bg_attrs["colors"],
                strengths=bg_attrs["strengths"],
                subdivisions=2,
            )

    # The Milky Way disc, drawn once, fixed in the galactocentric
    # frame: its own rotation over the film's span is not tracked.
    build_procedural_galaxy(
        name="MilkyWay",
        radius_units=disc_radius_units,
        n_stars=7500,
        solar_radius_units=solar_radius_units,
        include_sgr_a=True,
        include_cyan_waves=True,
        seed=42,
        star_subdivisions=2,
        star_radius_scale=0.58,
    )

    sun_obj = _sphere("Sun", SUN_RADIUS, SUN_COLOR, 5.0, sun_scene[0])
    star_obj = _sphere("HVS", STAR_RADIUS, STAR_COLOR, 6.0, star_scene[0])

    # The star's travelled path, drawn from the dense truth grid up
    # to each rendered frame.
    k0 = int(np.searchsorted(dense_t, float(t_yr[0]), side="right"))
    k0 = max(2, min(k0, len(dense_scene)))
    trail_obj = build_tapered_trail_ribbon(
        name="HVSTrail",
        points_xyz=_subsample(dense_scene[:k0], TRAIL_POINT_CAP),
        radius=TRAIL_RADIUS,
        color_hex=PALETTE_HEX["trail_coral"],
        head_strength=2.4,
        tail_strength=0.95,
        tail_alpha=0.6,
        radial_segments=8,
        taper_tail_ratio=0.35,
        smooth_subdivisions=1,
    )

    cam = create_camera(scene, clip_start=0.05, clip_end=2500.0, **camera_settings_from_manifest(manifest, lens_mm))

    if preview:
        last_idx = max(0, n_frames - 1)
        render_set = {
            0,
            int(round(0.25 * last_idx)),
            int(round(0.60 * last_idx)),
            int(round(0.90 * last_idx)),
        }
        png_dir = out_dir / "preview_3d"
    else:
        render_set = set(range(n_frames))
        png_dir = out_dir / "frames_3d"
    png_dir.mkdir(parents=True, exist_ok=True)

    sun_dist_kpc = float(np.linalg.norm(sun_gc))
    origin = np.zeros(3, dtype=np.float64)
    anchors_frames: list[dict[str, Any]] = []

    for f_idx in range(n_frames):
        m_frame = frames_meta[f_idx]
        star_obj.location = tuple(star_scene[f_idx])
        sun_obj.location = tuple(sun_scene[f_idx])

        apply_camera_pose(cam, m_frame["cam_pos"], m_frame["cam_target"], up_vec=m_frame.get("cam_up"))
        update_motion_blur_for_frame(scene, manifest.get("camera"), frames_meta, f_idx, int(manifest["fps"]))
        update_scene_frame(scene, f_idx)

        pts_map: dict[str, np.ndarray] = {
            star_name: star_scene[f_idx],
            "SUN": sun_scene[f_idx],
            "CENTRE": origin,
        }
        meta_map: dict[str, dict[str, Any]] = {
            star_name: {
                "value_text": f"{float(star_dist[f_idx]):.1f} KPC FROM CENTRE",
                "priority": 1.5,
            },
            "SUN": {
                "value_text": f"{sun_dist_kpc:.1f} KPC",
                "priority": 1.0,
            },
            "CENTRE": {"value_text": "SGR A*", "priority": 1.0},
        }
        proj = project_world_points(scene, cam, pts_map, extra_meta=meta_map, radii_world={"SUN": float(solar_radius_units), "CENTRE": float(disc_radius_units)})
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
            k = int(np.searchsorted(dense_t, float(t_yr[f_idx]), side="right"))
            k = max(2, min(k, len(dense_scene)))
            update_trail_ribbon(
                trail_obj,
                points_xyz=_subsample(dense_scene[:k], TRAIL_POINT_CAP),
                radius=TRAIL_RADIUS,
                radial_segments=8,
                taper_tail_ratio=0.35,
                smooth_subdivisions=1,
            )
            scene.render.filepath = str(out_png)
            bpy.ops.render.render(write_still=True)

    return write_screen_anchors(out_dir / "screen_anchors.json", width, height, fps, anchors_frames)


def main() -> int:
    parser = argparse.ArgumentParser(description="Render hypervelocity scene in Blender.")
    parser.add_argument("--spec", type=Path, default=None, help="Accepted for Makefile compatibility")
    parser.add_argument("--truth", type=Path, required=True, help="Path to truth_frames.npz")
    parser.add_argument("--out", type=Path, required=True, help="Film output directory")
    parser.add_argument("--manifest", type=Path, default=None, help="Optional path to frame_manifest.json")
    parser.add_argument("--preview", action="store_true", help="Render 4 preview look stills")
    parser.add_argument("--force", action="store_true", help="Re-render existing frames")
    parser.add_argument("--samples", type=int, default=16, help="EEVEE TAA render samples")
    parser.add_argument("--lens", type=float, default=30.0, help="Camera focal length in mm")
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
    args = parser.parse_args(argv)

    anchors_path = render_hypervelocity_scene(
        truth_path=args.truth,
        out_dir=args.out,
        manifest_path=args.manifest,
        preview=bool(args.preview),
        force=bool(args.force),
        samples=int(args.samples),
        lens_mm=float(args.lens),
    )
    print(f"Wrote screen anchors: {anchors_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
