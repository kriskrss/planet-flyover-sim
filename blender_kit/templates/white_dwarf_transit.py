"""Archetype white_dwarf_transit: a giant planet crossing a white dwarf.

Scene truth comes from sim_core.white_dwarf_transit: the planet's
orbit propagated from the published period and semi-major axis of
WD 1856+534 b, drawn edge-on so the planet crosses the star's disc
on screen. The white dwarf sits at the origin as a small white-blue
emissive sphere with a point light; the planet is a Jupiter-textured
sphere many times wider. The two discs are drawn at the bake's
declared display radii, which keep their true size ratio (the
planet 7.27 times wider than the star) under one shared
enlargement. At each front crossing the planet's disc covers the
star whole and the star goes out behind it; the faint ring under
the planet traces its full orbit. Every position comes from
truth_frames.npz; the template only draws.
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
    starfield_attributes_from_hyg,
)
from blender_kit.materials import (
    build_tapered_trail_ribbon,
    make_emissive_material,
    make_hero_planet,
)
from blender_kit.project_2d import project_world_points, write_screen_anchors

STAR_EMISSION = "#EAF2FF"
STAR_EMISSION_STRENGTH = 14.0
STAR_LIGHT_ENERGY = 1500.0
RING_RADIUS = 0.02
RING_COLOR = "#F4F7FA"


def _subsample(points: np.ndarray, max_points: int) -> np.ndarray:
    """Evenly subsample a polyline to at most max_points, keeping both ends."""
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) <= max_points:
        return pts
    indices = np.unique(np.round(np.linspace(0, len(pts) - 1, max_points)).astype(int))
    return pts[indices]


def render_white_dwarf_transit_scene(
    truth_path: Path,
    out_dir: Path,
    manifest_path: Path | None = None,
    preview: bool = False,
    force: bool = False,
    samples: int = 16,
    lens_mm: float = 30.0,
) -> Path:
    """Build the white dwarf transit scene from baked truth and render PNG frames."""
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
        names = [str(n) for n in truth["transit_names"]]
        star_name, planet_name = names[0], names[1]
        planet_scene = truth["planet_scene_xyz"].astype(np.float64)
        orbit_scene = truth["orbit_scene_xyz"].astype(np.float64)
        planet_radius_units = float(truth["planet_radius_units"])
        star_radius_units = float(truth["star_radius_units"])
        star_radius_rearth = float(truth["star_radius_rearth"])
        planet_radius_rearth = float(truth["planet_radius_rearth"])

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
                min_radius=0.55,
                max_radius=1.15,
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

    # The white dwarf: a small white-blue emissive sphere at the
    # origin, with the point light that lights the planet.
    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=48,
        ring_count=24,
        radius=star_radius_units,
        location=(0.0, 0.0, 0.0),
    )
    star_obj = bpy.context.active_object
    star_obj.name = "WhiteDwarf"
    for poly in star_obj.data.polygons:
        poly.use_smooth = True
    star_obj.data.materials.append(
        make_emissive_material("Mat_WhiteDwarf", STAR_EMISSION, strength=STAR_EMISSION_STRENGTH)
    )
    light_data = bpy.data.lights.new(name="StarLight", type="POINT")
    light_data.energy = STAR_LIGHT_ENERGY
    light_obj = bpy.data.objects.new(name="StarLight", object_data=light_data)
    scene.collection.objects.link(light_obj)
    light_obj.parent = star_obj
    light_obj.location = (0.0, 0.0, 0.0)

    # The planet: a Jupiter-textured sphere at the bake's display
    # radius, renamed for the scene; the texture is a stand-in for a
    # cold Jupiter-size world and is credited in SCRIPT.md.
    planet_obj = make_hero_planet(
        "Jupiter",
        radius=planet_radius_units,
        location=tuple(planet_scene[0]),
        segments=64,
        rings=32,
    )
    planet_obj.name = "TransitPlanet"

    # Faint full orbit ring under the planet: one full orbit of
    # dense samples, closed back to its start point.
    if len(orbit_scene) >= 8:
        ring_pts = np.vstack([orbit_scene, orbit_scene[0]])
        build_tapered_trail_ribbon(
            name="OrbitRing",
            points_xyz=_subsample(ring_pts, 3000),
            radius=RING_RADIUS,
            color_hex=RING_COLOR,
            head_strength=0.55,
            tail_strength=0.55,
            tail_alpha=0.30,
            radial_segments=6,
            taper_tail_ratio=1.0,
            smooth_subdivisions=0,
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

    anchors_frames: list[dict[str, Any]] = []
    origin = np.zeros(3, dtype=np.float64)

    for f_idx in range(n_frames):
        m_frame = frames_meta[f_idx]
        planet_obj.location = tuple(planet_scene[f_idx])

        apply_camera_pose(cam, m_frame["cam_pos"], m_frame["cam_target"], up_vec=m_frame.get("cam_up"))
        update_motion_blur_for_frame(scene, manifest.get("camera"), frames_meta, f_idx, int(manifest["fps"]))
        update_scene_frame(scene, f_idx)

        pts_map = {star_name: origin, planet_name: planet_scene[f_idx]}
        meta_map = {
            star_name: {
                "value_text": f"{star_radius_rearth:.2f} EARTH RADII",
                "priority": 1.0,
            },
            planet_name: {
                "value_text": f"{planet_radius_rearth:.1f} EARTH RADII",
                "priority": 2.0,
            },
        }
        proj = project_world_points(scene, cam, pts_map, extra_meta=meta_map, radii_world={star_name: float(star_radius_units), planet_name: float(planet_radius_units)})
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
            scene.render.filepath = str(out_png)
            bpy.ops.render.render(write_still=True)

    return write_screen_anchors(out_dir / "screen_anchors.json", width, height, fps, anchors_frames)


def main() -> int:
    parser = argparse.ArgumentParser(description="Render white_dwarf_transit scene in Blender.")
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

    anchors_path = render_white_dwarf_transit_scene(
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
